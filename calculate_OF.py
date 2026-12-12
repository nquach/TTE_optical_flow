"""Segment an echo DICOM with the WASE150 TinyViT SAM and save DeepFlow.

The HDF5 layout matches the files read by OF_analysis_v5.py. Runtime
dependencies are numpy, torch, h5py, pydicom, scipy, and deepflow-pytorch
(https://github.com/nquach/deepflow_pytorch). A local deepflow_pytorch/src
checkout, if present, is used instead of the installed package.
"""

import argparse
import gc
import importlib.util
import json
import os
import sys
import traceback
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pydicom as dcm
import torch
import torch.nn.functional as F
from scipy import ndimage

_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEEPFLOW_SRC = os.path.join(_ROOT, 'deepflow_pytorch', 'src')
if os.path.isdir(_DEEPFLOW_SRC) and _DEEPFLOW_SRC not in sys.path:
	sys.path.insert(0, _DEEPFLOW_SRC)
import deepflow

from models.sam.build_sam import sam_model_registry

_LUMA = np.array([0.2125, 0.7154, 0.0721], dtype=np.float64)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_LABELS = {
	'A4C': {
		'lv_inner': 1,
		'lv': 2,
		'la_inner': 3,
		'la': 4,
		'rv_inner': 5,
		'ra_inner': 6,
		'rv': 7,
		'ra': 8,
	},
	'RVIO_2class': {
		'rv': 1,
		'av': 2,
	},
	'MouseRV_A4C': {
		'rv': 1,
		'rv_inner': 2,
	},
}
# 4-connected, matching skimage.remove_small_objects(connectivity=1).
_CROSS = np.array([[0, 1, 0],
				   [1, 1, 1],
				   [0, 1, 0]], dtype=int)
# The same cross in the middle plane only, so a (N, H, W) clip is processed
# frame by frame in one call: nothing connects across frames.
_PLANE_CROSS = np.zeros((3, 3, 3), dtype=int)
_PLANE_CROSS[1] = _CROSS
_GRAY_CHUNK = 16
# Each class in flight holds an int32 label array the size of the clip.
_MASK_WORKERS = 4


def _tpu_device():
	"""The local TPU, or None when torch_xla is absent or not attached to a TPU.

	An XLA CPU device is not used: that would replace ordinary PyTorch CPU.
	The compile cache is opened before the device is created so the first clip
	does not retrace on the next run.
	"""
	if importlib.util.find_spec('torch_xla') is None:
		return None
	try:
		import torch_xla.runtime as xr
		if str(xr.device_type()).upper() != 'TPU':
			return None
		cache = os.environ.get('XLA_CACHE_DIR', os.path.join(_ROOT, '.xla_cache'))
		os.makedirs(cache, exist_ok=True)
		xr.initialize_cache(cache)
		from deepflow._xla import xla_device
		return xla_device()
	except Exception:
		return None


def select_device():
	if torch.cuda.is_available():
		return torch.device('cuda')
	if torch.backends.mps.is_available():
		return torch.device('mps')
	tpu = _tpu_device()
	if tpu is not None:
		return tpu
	return torch.device('cpu')


def _sync_xla():
	from deepflow._xla import sync
	sync()


def _empty_cache(device):
	if device.type == 'cuda':
		torch.cuda.empty_cache()
	elif device.type == 'mps' and hasattr(torch, 'mps'):
		torch.mps.empty_cache()
	elif device.type == 'xla':
		_sync_xla()
		gc.collect()


def _is_oom(exc):
	message = str(exc).lower()
	return 'out of memory' in message or 'resource exhausted' in message


def rgb_to_gray(frames, chunk=_GRAY_CHUNK):
	"""skimage luma. uint8 input is scaled to [0, 1]. Returns (N, H, W) float64.

	Frames are converted a chunk at a time so a float64 copy of the whole RGB
	clip is never held.
	"""
	scale = frames.dtype == np.uint8 or np.max(frames) > 1.0
	gray = np.empty(frames.shape[:-1], dtype=np.float64)
	for start in range(0, frames.shape[0], chunk):
		rgb = frames[start:start + chunk].astype(np.float64)
		if scale:
			rgb /= 255.0
		gray[start:start + chunk] = rgb @ _LUMA
	return gray


def stretch_uint8(gray):
	"""Per-frame min-max stretch to uint8, matching img_as_ubyte after rescaling."""
	lo = np.min(gray, axis=(1, 2), keepdims=True)
	hi = np.max(gray, axis=(1, 2), keepdims=True)
	span = hi - lo
	flat = span <= 0
	scaled = np.where(flat, 0.0, (gray - lo) / np.where(flat, 1.0, span))
	return np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)


def remove_small_objects(mask, min_size=500):
	"""Drop 4-connected components smaller than min_size.

	A (N, H, W) mask is treated as N separate frames.
	"""
	structure = _PLANE_CROSS if mask.ndim == 3 else _CROSS
	labeled, n = ndimage.label(mask, structure=structure)
	if n == 0:
		return np.asarray(mask, dtype=bool)
	counts = np.bincount(labeled.ravel())
	keep = counts >= min_size
	keep[0] = False
	return keep[labeled]


def fill_holes(mask):
	"""binary_fill_holes with the 2D cross. A (N, H, W) mask is filled frame by frame.

	Background components that reach the frame edge stay background; every
	other background component is a hole. One labeling pass gives the same
	result as the iterative dilation in binary_fill_holes.
	"""
	mask = np.asarray(mask, dtype=bool)
	structure = _PLANE_CROSS if mask.ndim == 3 else _CROSS
	background, n = ndimage.label(~mask, structure=structure)
	if n == 0:
		return mask.copy()
	touches_edge = np.zeros(n + 1, dtype=bool)
	touches_edge[background[..., 0, :]] = True
	touches_edge[background[..., -1, :]] = True
	touches_edge[background[..., :, 0]] = True
	touches_edge[background[..., :, -1]] = True
	# Label 0 is the foreground, which always stays set.
	touches_edge[0] = False
	return ~touches_edge[background]


def moving_avg_mask(arr, n=4, threshold=0.49):
	"""Causal-looking window used by the original cleaner.

	The clip is padded with the first frame once and the last frame twice,
	then a length-n moving average is thresholded. For n=4 the result has
	the same number of frames as arr.
	"""
	arr2 = np.concatenate((
		arr[:1],
		arr,
		arr[-1:],
		arr[-1:],
	), axis=0).astype(np.uint8)
	length = arr2.shape[0] - n + 1
	total = arr2[:length].copy()
	for offset in range(1, n):
		total += arr2[offset:offset + length]
	# Smallest window count k with k / n > threshold, evaluated in float64 as
	# the average was, so the comparison is exact.
	cutoff = next((k for k in range(n + 1) if k / n > threshold), n + 1)
	return total >= cutoff


def _clean_class(smoothed, min_size=500):
	"""fill_holes then remove_small_objects, computed on the clip's bounding box.

	The one-pixel background margin keeps every pixel outside the box connected
	to the frame edge, so the result matches running on the full frame.
	"""
	rows = np.flatnonzero(smoothed.any(axis=(0, 2)))
	cleaned = np.zeros(smoothed.shape, dtype=bool)
	if rows.size == 0:
		return cleaned
	cols = np.flatnonzero(smoothed.any(axis=(0, 1)))
	r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, smoothed.shape[1])
	c0, c1 = max(cols[0] - 1, 0), min(cols[-1] + 2, smoothed.shape[2])
	cleaned[:, r0:r1, c0:c1] = remove_small_objects(
		fill_holes(smoothed[:, r0:r1, c0:c1]), min_size=min_size)
	return cleaned


def clean_mask(label_arr, mode='A4C', verbose=False):
	"""label_arr is (N, H, W) integer class ids. Returns (N, H, W) bool masks.

	The HDF5 writer stores each mask as (N, H, W, 2) with both channels equal.
	"""
	if mode not in _LABELS:
		print(f'ERROR mode={mode} not supported, must be {list(_LABELS)}')
		return None
	if verbose:
		print('Cleaning masks...')
	classes = _LABELS[mode]

	def clean_one(class_id):
		return _clean_class(moving_avg_mask(label_arr == class_id), min_size=500)

	# scipy.ndimage releases the GIL, so classes run concurrently in threads.
	workers = max(1, min(_MASK_WORKERS, len(classes), os.cpu_count() or 1))
	with ThreadPoolExecutor(max_workers=workers) as pool:
		results = list(pool.map(clean_one, classes.values()))
	mask_dict = {}
	aggregate = np.zeros(label_arr.shape, dtype=bool)
	for name, cleaned in zip(classes, results):
		aggregate |= cleaned
		mask_dict[name] = cleaned
		if verbose:
			print(f'  {name}: {cleaned.shape}')
	mask_dict['bkgd'] = np.logical_not(aggregate)
	if verbose:
		print(f'  bkgd: {mask_dict["bkgd"].shape}')
	return mask_dict


def _segment_batch(frames, model, sparse_emb, dense_emb, image_pe, device):
	"""frames: uint8 (B, H, W, 3). Returns uint8 class ids (B, H, W)."""
	height, width = frames.shape[1], frames.shape[2]
	x = torch.from_numpy(np.ascontiguousarray(frames)).to(device=device)
	x = x.to(dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
	x = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
	x = x / 255.0
	mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
	std = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
	x = (x - mean) / std
	batch = x.shape[0]
	with torch.inference_mode():
		image_embeddings = model.image_encoder(x)
		sparse = sparse_emb.expand(batch, -1, -1)
		dense = dense_emb.expand(batch, -1, -1, -1)
		pred, _ = model.mask_decoder(
			image_embeddings=image_embeddings,
			image_pe=image_pe,
			sparse_prompt_embeddings=sparse,
			dense_prompt_embeddings=dense,
			multimask_output=True,
		)
		labels = pred.argmax(dim=1, keepdim=True).to(dtype=torch.float32)
		labels = F.interpolate(labels, size=(height, width), mode='nearest')
	if device.type == 'xla':
		_sync_xla()
	return labels[:, 0].to(dtype=torch.uint8).cpu().numpy()


def _no_prompt_inputs(model):
	"""Prompt-free embeddings depend only on the weights, so build them once per model."""
	cached = getattr(model, '_no_prompt_inputs', None)
	if cached is None:
		with torch.inference_mode():
			sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=None, masks=None)
			image_pe = model.prompt_encoder.get_dense_pe()
		cached = (sparse_emb, dense_emb, image_pe)
		model._no_prompt_inputs = cached
	return cached


def predict_movie(frames, model, device, mode='A4C', seg_batch=4, verbose=False):
	"""frames: uint8 RGB (N, H, W, 3). Returns the cleaned mask dict."""
	nframes = frames.shape[0]
	labels = np.empty(frames.shape[:3], dtype=np.uint8)
	sparse_emb, dense_emb, image_pe = _no_prompt_inputs(model)
	# XLA compiles one executable per batch shape. Padding the tail keeps that
	# shape; the repeated frames are discarded.
	pad_last = device.type == 'xla'
	start = 0
	batch = max(1, int(seg_batch))
	while start < nframes:
		this = min(batch, nframes - start)
		chunk = frames[start:start + this]
		if pad_last and this < batch:
			chunk = np.concatenate([chunk, np.repeat(chunk[-1:], batch - this, axis=0)], axis=0)
		try:
			labels[start:start + this] = _segment_batch(
				chunk, model, sparse_emb, dense_emb, image_pe, device)[:this]
		except RuntimeError as exc:
			if _is_oom(exc) and this > 1:
				batch = max(1, this // 2)
				_empty_cache(device)
				if verbose:
					print(f'Segmentation batch reduced to {batch} after running out of memory')
				continue
			raise
		if verbose:
			print(f'Segmented frames {start + 1}-{start + this} / {nframes}')
		start += this
	return clean_mask(labels, mode, verbose)


def _subtract_background(flow, mask):
	"""flow (H, W, 2), mask (H, W) bool. Subtract the mean nonzero vector component."""
	masked = flow * mask[..., None]
	nonzero = masked[masked != 0]
	if nonzero.size == 0:
		return flow
	return flow - float(np.mean(nonzero))


def make_flow_solver(device, compile=True):
	"""One DeepFlow per process keeps compiled kernels and CUDA graphs across videos.

	cuda_graph stays at DeepFlow's default: on for CUDA, ignored elsewhere.
	"""
	return deepflow.DeepFlow(device=str(device), compile=bool(compile))


def _evict_flow_cache(solver, height, width):
	"""Drop DeepFlow's per-shape CUDA graphs and plans for other image sizes.

	DeepFlow keeps one CUDA graph, with its own memory pool, per input shape and
	never frees it, so a solver shared across clips of different sizes grows
	without bound. Returns True when a graph was dropped.
	"""
	graphs = getattr(solver, '_graphs', None)
	plans = getattr(solver, '_plans', None)
	evicted = False
	if graphs:
		for key in [k for k in graphs if tuple(k[0][-2:]) != (height, width)]:
			del graphs[key]
			evicted = True
	if plans:
		for key in [k for k in plans if tuple(k[:2]) != (height, width)]:
			del plans[key]
	return evicted


def _opencv_deepflow():
	"""One cv2.optflow DeepFlow object, reused across frames."""
	try:
		import cv2
	except ImportError as exc:
		raise ImportError(
			"flow_backend='opencv' needs opencv-contrib-python. "
			"Install it in place of opencv-python; the two wheels conflict."
		) from exc
	create = getattr(getattr(cv2, 'optflow', None), 'createOptFlow_DeepFlow', None)
	if create is None:
		raise ImportError(
			"flow_backend='opencv' needs cv2.optflow.createOptFlow_DeepFlow "
			"from opencv-contrib-python, not opencv-python. "
			"Install opencv-contrib-python in place of opencv-python; the two wheels conflict."
		)
	return create()


def optical_flow(frames, device, mask_dict=None, bkgd_comp='none', flow_batch=2, verbose=False,
				 solver=None, gray=None, flow_backend='pytorch'):
	"""Pixel displacements (N, H, W, 2). The last frame repeats the previous pair.

	gray is rgb_to_gray(frames) when the caller already has it. Batches are
	torch tensors of shape (N, 1, H, W) so a batch of one is not mistaken for a
	single channel. flow_backend 'pytorch' is deepflow-pytorch; 'opencv' is
	cv2.optflow.createOptFlow_DeepFlow.
	"""
	if bkgd_comp not in ('none', 'avg'):
		print("ERROR: bkgd_comp value must be ['avg', 'none']")
		return None
	if flow_backend not in ('pytorch', 'opencv'):
		print("ERROR: flow_backend value must be ['pytorch', 'opencv']")
		return None
	if gray is None:
		gray = rgb_to_gray(frames)
	gray = stretch_uint8(gray)
	nframes, height, width = gray.shape
	flow = np.zeros((nframes, height, width, 2), dtype=np.float32)
	if nframes < 2:
		return flow
	if flow_backend == 'opencv':
		return _optical_flow_opencv(gray, flow, mask_dict, bkgd_comp, verbose, solver)
	if solver is None:
		solver = make_flow_solver(device)
	if _evict_flow_cache(solver, height, width):
		gc.collect()
		_empty_cache(device)
	clip = torch.from_numpy(gray).unsqueeze(1).to(device=device)
	# CUDA graphs and XLA executables are recorded per input shape. Padding the
	# last batch to the full size reuses that recording; pairs are solved independently.
	pad_last = device.type in ('cuda', 'xla')
	n_pairs = nframes - 1
	start = 0
	batch = max(1, int(flow_batch))
	while start < n_pairs:
		this = min(batch, n_pairs - start)
		left = clip[start:start + this]
		right = clip[start + 1:start + 1 + this]
		if pad_last and this < batch:
			extra = batch - this
			left = torch.cat([left, left[-1:].expand(extra, -1, -1, -1)])
			right = torch.cat([right, right[-1:].expand(extra, -1, -1, -1)])
		try:
			pred = solver.calc(left, right)[:this]
		except Exception as exc:
			if _is_oom(exc) and this > 1:
				batch = max(1, this // 2)
				_empty_cache(device)
				if verbose:
					print(f'Optical-flow batch reduced to {batch} after running out of memory')
				continue
			if solver.compile and not _is_oom(exc):
				print(f'WARNING compiled DeepFlow failed ({type(exc).__name__}: {exc}); using eager mode')
				solver.compile = False
				continue
			raise
		pred_np = pred.detach().to(dtype=torch.float32).cpu().permute(0, 2, 3, 1).numpy()
		if bkgd_comp == 'avg':
			background = mask_dict['bkgd']
			for i in range(this):
				frame_index = min(start + 1 + i, background.shape[0] - 1)
				pred_np[i] = _subtract_background(pred_np[i], background[frame_index])
		flow[start:start + this] = pred_np
		if verbose:
			print(f'Optical flow pairs {start + 1}-{start + this} / {n_pairs}')
		start += this
	flow[-1] = flow[-2]
	return flow


def _optical_flow_opencv(gray, flow, mask_dict, bkgd_comp, verbose, solver):
	"""Pairwise OpenCV DeepFlow. gray is uint8 (N, H, W); flow is float32 (N, H, W, 2)."""
	if solver is None:
		solver = _opencv_deepflow()
	n_pairs = gray.shape[0] - 1
	background = mask_dict['bkgd'] if bkgd_comp == 'avg' else None
	for i in range(n_pairs):
		pred = solver.calc(np.ascontiguousarray(gray[i]), np.ascontiguousarray(gray[i + 1]), None)
		pred = np.asarray(pred, dtype=np.float32)
		if background is not None:
			frame_index = min(i + 1, background.shape[0] - 1)
			pred = _subtract_background(pred, background[frame_index])
		flow[i] = pred
		if verbose:
			print(f'Optical flow pair {i + 1} / {n_pairs}')
	flow[-1] = flow[-2]
	return flow


def _as_downsample(factor):
	"""A downsample factor of 1 or more, or None when the value is not usable."""
	try:
		factor = float(factor)
	except (TypeError, ValueError):
		return None
	if not np.isfinite(factor) or factor < 1:
		return None
	return factor


def _downsampled_shape(height, width, factor):
	"""Output size for a factor. Factor 1 returns the original size."""
	if factor == 1:
		return height, width
	return max(1, int(round(height / factor))), max(1, int(round(width / factor)))


def _downsample_echo(gray, new_h, new_w, chunk=_GRAY_CHUNK):
	"""Area-average (N, H, W) float64. The same array is returned when the size matches."""
	if gray.shape[1] == new_h and gray.shape[2] == new_w:
		return gray
	out = np.empty((gray.shape[0], new_h, new_w), dtype=np.float64)
	for start in range(0, gray.shape[0], chunk):
		block = torch.from_numpy(np.ascontiguousarray(gray[start:start + chunk])).unsqueeze(1)
		resized = F.interpolate(block, size=(new_h, new_w), mode='area')
		out[start:start + block.shape[0]] = resized[:, 0].numpy()
	return out


def _downsample_masks(mask_dict, new_h, new_w):
	"""Nearest pixel-center sample. Every mask uses the same source pixels."""
	sample = next(iter(mask_dict.values()))
	height, width = sample.shape[1], sample.shape[2]
	if height == new_h and width == new_w:
		return mask_dict
	rows = np.floor((np.arange(new_h) + 0.5) * height / new_h).astype(np.intp)
	cols = np.floor((np.arange(new_w) + 0.5) * width / new_w).astype(np.intp)
	return {name: mask[:, rows][:, :, cols] for name, mask in mask_dict.items()}


def _read_pixel_spacing(ds):
	"""Return cm/pixel from PhysicalDeltaX, or from Pixel Spacing in mm."""
	try:
		spacing = abs(float(ds[0x0018, 0x6011][0]['PhysicalDeltaX'].value))
		if spacing > 0:
			return spacing
	except Exception:
		pass
	try:
		raw = ds[0x0028, 0x0030].value
		try:
			numbers = [float(value) for value in raw]
		except TypeError:
			numbers = [float(raw)]
	except Exception:
		return None
	if len(numbers) >= 2:
		chosen = numbers[1]
	elif len(numbers) == 1:
		chosen = numbers[0]
	else:
		return None
	spacing = abs(chosen) / 10.0
	return spacing if spacing > 0 else None


def _read_frame_rate(ds):
	try:
		return float(ds.CineRate)
	except Exception:
		pass
	try:
		return float(np.round(1000.0 / float(ds.FrameTime)))
	except Exception:
		pass
	try:
		return float(np.round(1000.0 / float(ds.FrameTimeVector[1])))
	except Exception:
		return None


def _read_rwave(ds):
	try:
		raw = ds.RWaveTimeVector
	except Exception:
		return None
	if isinstance(raw, float) or raw is None:
		return None
	try:
		times = np.array([float(v) for v in raw], dtype=np.float64)
	except (TypeError, ValueError):
		return None
	if times.size == 0 or np.isnan(times).any():
		return None
	return times


def _ensure_rgb_movie(pixels, verbose=False):
	if pixels.ndim == 2:
		pixels = pixels[None]
	if pixels.ndim == 3 and pixels.shape[0] > 1:
		if verbose:
			print(f'Pixel data is {pixels.shape}, treating it as a grayscale movie')
		pixels = np.repeat(pixels[..., None], 3, axis=-1)
	elif pixels.ndim == 3:
		pixels = pixels[None]
	return np.ascontiguousarray(pixels)


def _maybe_rgb(ds, pixels):
	try:
		handler = dcm.pixel_data_handlers.numpy_handler
		if handler.should_change_PhotometricInterpretation_to_RGB(ds):
			return dcm.pixel_data_handlers.convert_color_space(
				pixels, ds.PhotometricInterpretation, 'RGB')
	except Exception:
		return pixels
	return pixels


def _load_waveforms(dcm_path, waveform_folder, verbose=False):
	"""Return a dict of name -> (array, sampling_rate), or None if ECG is missing."""
	stem = os.path.basename(dcm_path)[:-4]
	paths = {name: os.path.join(waveform_folder, f'{stem}_{name}.npy')
			 for name in ('II', 'ART', 'ABP', 'PAP', 'CVP')}
	found = {}

	if os.path.exists(paths['PAP']):
		pap = np.load(paths['PAP'])
		if np.max(np.gradient(pap)) < 0.05:
			print('ERROR PAP waveform is flat')
		elif np.mean(pap) > 100:
			print('ERROR PAP waveform is too high, mean > 100 mmHg')
		elif np.mean(pap) < 0:
			print('ERROR PAP waveform is negative, mean < 0 mmHg')
		else:
			found['pap'] = (pap, 125)

	if os.path.exists(paths['CVP']):
		cvp = np.load(paths['CVP'])
		if np.mean(cvp) > 50:
			print('ERROR CVP waveform is too high, mean > 50 mmHg')
		elif np.mean(cvp) < -10:
			print('ERROR CVP waveform is too negative, mean < -10 mmHg')
		else:
			found['cvp'] = (cvp, 125)

	if not os.path.exists(paths['II']):
		print(f'ERROR {paths["II"]} does not exist. No ECG waveform detected')
		return None
	found['ecg'] = (np.load(paths['II']), 500)
	if verbose:
		print('Loaded ECG')

	art = None
	if os.path.exists(paths['ART']):
		art = np.load(paths['ART'])
		if np.max(np.gradient(art)) < 0.05:
			art = None
			if verbose:
				print('ART waveform is flat')
	if art is None and os.path.exists(paths['ABP']):
		abp = np.load(paths['ABP'])
		if np.max(np.gradient(abp)) < 0.05:
			print('ERROR ART and ABP waveforms are flat')
		else:
			art = abp
	elif art is None:
		print('ERROR ART and ABP path does not exist')
	if art is not None:
		found['art'] = (art, 125)
		if verbose:
			print('Loaded ART')
	return found


def _write_hdf5(save_path, echo, flow, mask_dict, meta, waveforms, rwave, save_mask_subset, compression):
	tmp_path = save_path + '.tmp'
	if os.path.exists(tmp_path):
		os.remove(tmp_path)

	def create(handle, name, data):
		if compression and compression > 0:
			return handle.create_dataset(
				name, data=data, compression='gzip', compression_opts=int(compression))
		return handle.create_dataset(name, data=data)

	def create_mask(handle, name, mask):
		"""Store a (N, H, W) mask as (N, H, W, 2) with both channels equal.

		Blocks follow the chunk rows so each compressed chunk is written once
		and the two-channel copy of the whole clip is never held in memory.
		"""
		shape = mask.shape + (2,)
		if compression and compression > 0:
			dset = handle.create_dataset(
				name, shape=shape, dtype=bool, compression='gzip',
				compression_opts=int(compression))
		else:
			dset = handle.create_dataset(name, shape=shape, dtype=bool)
		step = dset.chunks[0] if dset.chunks else mask.shape[0]
		step = max(1, step * max(1, 64 // step))
		for start in range(0, mask.shape[0], step):
			block = mask[start:start + step]
			dset[start:start + block.shape[0]] = np.repeat(block[..., None], 2, axis=3)
		return dset

	try:
		with h5py.File(tmp_path, 'w') as handle:
			create(handle, 'echo', echo.astype(np.float16))
			flow_dset = create(handle, 'flow', flow.astype(np.float16))
			for key, value in meta.items():
				if value is None:
					continue
				flow_dset.attrs[key] = value
			if rwave is not None:
				create(handle, 'RWaveTime', rwave)
			saved = []
			for name, mask in mask_dict.items():
				if save_mask_subset is not None and name not in save_mask_subset:
					continue
				create_mask(handle, name, mask)
				saved.append(name)
			flow_dset.attrs['labels'] = saved
			for name, (array, rate) in waveforms.items():
				dset = create(handle, name, array.astype(np.float16))
				dset.attrs['sampling_rate'] = rate
		os.replace(tmp_path, save_path)
	finally:
		if os.path.exists(tmp_path):
			os.remove(tmp_path)


def process_video(dcm_path, save_path, segmentor, device, verbose=True,
				   mode='A4C', bkgd_comp='none', flipLR=False,
				   save_mask_subset=None, include_waveforms=False, waveform_folder=None,
				   seg_batch=4, flow_batch=2, compression=4, flow_solver=None,
				   deepflow_compile=True, flow_backend='pytorch', downsample=1):
	downsample = _as_downsample(downsample)
	if downsample is None:
		print('ERROR: downsample value must be >= 1')
		return
	if verbose:
		print('Opening file ' + dcm_path)
	try:
		ds = dcm.dcmread(dcm_path)
		pixels = ds.pixel_array
	except Exception as error:
		print('ERROR UNABLE TO READ DICOM:\n', error)
		return
	pixels = _maybe_rgb(ds, pixels)

	pixel_spacing = _read_pixel_spacing(ds)
	if pixel_spacing is None:
		print('ERROR no pixel spacing metadata. Flagging as no conversion factor')
	frame_rate = _read_frame_rate(ds)
	if frame_rate is None:
		print('ERROR: No frame rate information. Flagging as no conversion factor')
	rwave = _read_rwave(ds)
	if verbose:
		print('RWaveTimeVector tag present. Saving data' if rwave is not None else 'No RWaveTimeVector tag present')

	frames = _ensure_rgb_movie(pixels, verbose=verbose)
	if flipLR:
		frames = np.ascontiguousarray(np.flip(frames, axis=2))
		if verbose:
			print(f'Flipped pixel array left-right, shape is now {frames.shape}')
	if verbose:
		print(f'Pixel data obtained, of shape {frames.shape}')

	mask_dict = predict_movie(frames, segmentor, device, mode=mode, seg_batch=seg_batch, verbose=verbose)
	if mask_dict is None:
		return
	if verbose:
		print(f'Calculating optical flow (flow_backend={flow_backend}, bkgd_comp={bkgd_comp})')
	echo = rgb_to_gray(frames)
	full_w = echo.shape[2]
	new_h, new_w = _downsampled_shape(echo.shape[1], full_w, downsample)
	if (new_h, new_w) != (echo.shape[1], full_w):
		if verbose:
			print(f'Downsampling {echo.shape[1]}x{full_w} to {new_h}x{new_w} (factor {downsample})')
		echo = _downsample_echo(echo, new_h, new_w)
		mask_dict = _downsample_masks(mask_dict, new_h, new_w)
		if pixel_spacing is not None:
			pixel_spacing *= full_w / new_w
	if flow_solver is None and flow_backend == 'pytorch':
		flow_solver = make_flow_solver(device, compile=deepflow_compile)
	flow = optical_flow(
		frames, device, mask_dict=mask_dict, bkgd_comp=bkgd_comp,
		flow_batch=flow_batch, verbose=verbose, solver=flow_solver, gray=echo,
		flow_backend=flow_backend)
	if flow is None:
		return
	units_converted = pixel_spacing is not None and frame_rate is not None
	if units_converted:
		flow *= pixel_spacing * frame_rate

	waveforms = {}
	if include_waveforms:
		if waveform_folder is None:
			print('ERROR if include_waveforms is selected, must define waveform_folder')
			return
		if verbose:
			print('Loading waveform data')
		loaded = _load_waveforms(dcm_path, waveform_folder, verbose=verbose)
		if loaded is None:
			include_waveforms = False
		else:
			waveforms = loaded

	try:
		patient_id = str(ds.PatientID)
	except Exception:
		patient_id = os.path.basename(dcm_path).split('_')[0]
	try:
		heart_rate = float(ds.HeartRate)
	except Exception:
		heart_rate = 0.0

	meta = {
		'frame_rate': frame_rate,
		'nframes': int(frames.shape[0]),
		'pixel_spacing': pixel_spacing,
		'ID': patient_id,
		'HR': heart_rate,
		'mode': mode,
		'units_converted': bool(units_converted),
		'waveforms_present': bool(include_waveforms and len(waveforms) > 0),
		'downsample_factor': downsample,
	}
	if verbose:
		print('Saving hdf5 file...')
	_write_hdf5(
		save_path, echo, flow, mask_dict, meta,
		waveforms if include_waveforms else {}, rwave, save_mask_subset, compression)
	if verbose:
		print(f'Saved optical flow array of shape {flow.shape} to {save_path}')


def process_folder(dcm_folder, save_folder, segmentor, device=None, nchunks=10, chunk_index=0,
				   mode='A4C', bkgd_comp='none', flipLR=False, verbose=True,
				   recalculate=False, save_mask_subset=None, include_waveforms=False,
				   waveform_folder=None, process_subset=False, file_subset_list=None,
				   seg_batch=4, flow_batch=2, compression=4, deepflow_compile=True,
				   flow_backend='pytorch', downsample=1):
	if flow_backend not in ('pytorch', 'opencv'):
		print("ERROR: flow_backend value must be ['pytorch', 'opencv']")
		return
	if _as_downsample(downsample) is None:
		print('ERROR: downsample value must be >= 1')
		return
	if device is None:
		device = select_device()
	os.makedirs(save_folder, exist_ok=True)
	if flow_backend == 'pytorch':
		flow_solver = make_flow_solver(device, compile=deepflow_compile)
	else:
		flow_solver = _opencv_deepflow()
	file_list = os.listdir(dcm_folder)
	if process_subset:
		if not file_subset_list:
			print('ERROR: file subset list is empty')
			return
		if verbose:
			print(f'Processing subset. Found {len(file_subset_list)} files in the subset list')
		file_list = [name for name in file_list if name in file_subset_list]
	if include_waveforms and waveform_folder is None:
		print('ERROR if include_waveforms is selected, must define waveform_folder')
		return

	chunks = np.array_split(np.arange(len(file_list)), nchunks)
	if chunk_index < 0 or chunk_index >= len(chunks):
		print(f'ERROR chunk_index {chunk_index} is outside 0..{len(chunks) - 1}')
		return
	for index in chunks[chunk_index]:
		filename = file_list[int(index)]
		if filename[-3:].lower() != 'dcm':
			print(f'ERROR: file extension must be dcm, found {filename[-3:]}')
			continue
		save_path = os.path.join(save_folder, filename[:-3] + 'hdf5')
		if os.path.exists(save_path) and not recalculate:
			if verbose:
				print(f'File {save_path} exists. Skipping {filename}')
			continue
		if verbose:
			print(f'Processing file: {filename}')
		try:
			process_video(
				os.path.join(dcm_folder, filename), save_path, segmentor, device,
				verbose=verbose, mode=mode, bkgd_comp=bkgd_comp, flipLR=flipLR,
				save_mask_subset=save_mask_subset, include_waveforms=include_waveforms,
				waveform_folder=waveform_folder, seg_batch=seg_batch,
				flow_batch=flow_batch, compression=compression, flow_solver=flow_solver,
				flow_backend=flow_backend, downsample=downsample)
		except Exception:
			if verbose:
				traceback.print_exc()
			print(f'An error occurred. Skipping {filename}')
		finally:
			gc.collect()
			_empty_cache(device)
			if verbose and device.type == 'cuda':
				print(f'GPU memory after {filename}: '
					  f'allocated {torch.cuda.memory_allocated(device) / 2**20:.0f} MiB, '
					  f'reserved {torch.cuda.memory_reserved(device) / 2**20:.0f} MiB, '
					  f'cached flow graphs {len(getattr(flow_solver, "_graphs", {}))}')


def load_segmentor(checkpoint_dir=None, device=None):
	"""Build vit_t from args.json and checkpoint_best.pth and move it to device."""
	if checkpoint_dir is None:
		checkpoint_dir = os.path.join(
			_ROOT, '2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass')
	if device is None:
		device = select_device()
	with open(os.path.join(checkpoint_dir, 'args.json'), 'r') as handle:
		args = Namespace(**json.load(handle))
	args.dir_checkpoint = checkpoint_dir
	checkpoint = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
	model = sam_model_registry[args.arch](args, checkpoint=checkpoint, num_classes=args.num_cls)
	return model.to(device).eval(), device


_REQUIRED_CONFIG_KEYS = ('dcm_folder', 'save_folder')
_PROCESS_DEFAULTS = {
	'nchunks': 10,
	'chunk_index': 0,
	'mode': 'A4C',
	'bkgd_comp': 'none',
	'flipLR': False,
	'verbose': True,
	'recalculate': False,
	'save_mask_subset': None,
	'include_waveforms': False,
	'waveform_folder': None,
	'process_subset': False,
	'file_subset_list': None,
	'seg_batch': 4,
	'flow_batch': 2,
	'compression': 4,
	'deepflow_compile': True,
	'flow_backend': 'pytorch',
	'downsample': 1,
}
_INT_CONFIG_KEYS = ('nchunks', 'chunk_index', 'seg_batch', 'flow_batch', 'compression')
_BOOL_CONFIG_KEYS = ('flipLR', 'verbose', 'recalculate', 'include_waveforms', 'process_subset', 'deepflow_compile')
_STR_CONFIG_KEYS = ('mode', 'bkgd_comp', 'flow_backend')

def _config_error(message):
	raise SystemExit(f'ERROR {message}')

def _is_str_list(value):
	return isinstance(value, list) and all(isinstance(item, str) for item in value)

def _is_int(value):
	return isinstance(value, int) and not isinstance(value, bool)

def _is_number(value):
	return isinstance(value, (int, float)) and not isinstance(value, bool)

def load_of_config(path):
	with open(path, 'r') as f:
		cfg = json.load(f)
	if not isinstance(cfg, dict):
		_config_error(f'config must be a JSON object, got {type(cfg).__name__}')
	allowed = set(_REQUIRED_CONFIG_KEYS) | set(_PROCESS_DEFAULTS)
	unknown = sorted(set(cfg) - allowed)
	if unknown:
		_config_error(f'unknown config keys: {unknown}')
	missing = [key for key in _REQUIRED_CONFIG_KEYS if key not in cfg]
	if missing:
		_config_error(f'missing required config keys: {missing}')
	merged = dict(_PROCESS_DEFAULTS)
	merged.update(cfg)
	if not isinstance(merged['dcm_folder'], str):
		_config_error('dcm_folder must be a string')
	if not isinstance(merged['save_folder'], str):
		_config_error('save_folder must be a string')
	for key in _INT_CONFIG_KEYS:
		if not _is_int(merged[key]):
			_config_error(f'{key} must be an integer')
	for key in _BOOL_CONFIG_KEYS:
		if not isinstance(merged[key], bool):
			_config_error(f'{key} must be a boolean')
	for key in _STR_CONFIG_KEYS:
		if not isinstance(merged[key], str):
			_config_error(f'{key} must be a string')
	if not _is_number(merged['downsample']):
		_config_error('downsample must be a number')
	if merged['save_mask_subset'] is not None and not _is_str_list(merged['save_mask_subset']):
		_config_error('save_mask_subset must be null or a list of strings')
	if merged['file_subset_list'] is not None and not _is_str_list(merged['file_subset_list']):
		_config_error('file_subset_list must be null or a list of strings')
	if merged['waveform_folder'] is not None and not isinstance(merged['waveform_folder'], str):
		_config_error('waveform_folder must be null or a string')
	if merged['nchunks'] < 1:
		_config_error(f'nchunks must be >= 1, got {merged["nchunks"]}')
	if merged['chunk_index'] < 0 or merged['chunk_index'] >= merged['nchunks']:
		_config_error(f'chunk_index {merged["chunk_index"]} is outside 0..{merged["nchunks"] - 1}')
	if merged['mode'] not in _LABELS:
		_config_error(f'mode={merged["mode"]} not supported, must be {list(_LABELS)}')
	if merged['bkgd_comp'] not in ('none', 'avg'):
		_config_error("bkgd_comp value must be ['avg', 'none']")
	if merged['flow_backend'] not in ('pytorch', 'opencv'):
		_config_error("flow_backend value must be ['pytorch', 'opencv']")
	if merged['downsample'] < 1:
		_config_error('downsample value must be >= 1')
	if merged['include_waveforms'] and merged['waveform_folder'] is None:
		_config_error('if include_waveforms is selected, must define waveform_folder')
	return merged

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Segment echo DICOMs and save DeepFlow HDF5 files.')
	parser.add_argument('--config', required=True, help='JSON file of process_folder settings')
	args = parser.parse_args()
	cfg = load_of_config(args.config)
	segmentor, device = load_segmentor()
	print(f'Segmentor on {device}')
	process_folder(segmentor=segmentor, device=device, **cfg)
