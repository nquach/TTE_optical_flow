"""Segment echo DICOMs, extract dense tracks and raw DeepFlow, and write HDF5.

A clip is skipped unless pixel spacing, frame rate, and RWaveTimeVector are
all present. Optional 3D CLAHE is applied to the whole grayscale stack.
Raw DeepFlow is stored in cm/s.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pydicom as dcm
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.exposure import equalize_adapthist

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
	sys.path.insert(0, _ROOT)

from models.sam.build_sam import sam_model_registry

try:
	from idt_echo.config import IDTConfig
	from idt_echo.dicom import EchoCine
	from idt_echo.extract import extract_trajectories
except ImportError as exc:
	raise SystemExit(
		'ERROR idt_echo is required. It is the local package in this folder.'
	) from exc

_LUMA = np.array([0.2125, 0.7154, 0.0721], dtype=np.float64)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_LABELS = {
	'lv_inner': 1,
	'lv': 2,
	'la_inner': 3,
	'la': 4,
	'rv_inner': 5,
	'ra_inner': 6,
	'rv': 7,
	'ra': 8,
}
_CROSS = np.array([[0, 1, 0],
				   [1, 1, 1],
				   [0, 1, 0]], dtype=int)
_PLANE_CROSS = np.zeros((3, 3, 3), dtype=int)
_PLANE_CROSS[1] = _CROSS
_GRAY_CHUNK = 16
_MASK_WORKERS = 4
_DEFAULT_CHECKPOINT = os.path.join(
	_ROOT,
	'2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass',
)


def select_device():
	if torch.cuda.is_available():
		return torch.device('cuda')
	if torch.backends.mps.is_available():
		return torch.device('mps')
	return torch.device('cpu')


def _empty_cache(device):
	if device.type == 'cuda':
		torch.cuda.empty_cache()
	elif device.type == 'mps' and hasattr(torch, 'mps'):
		torch.mps.empty_cache()


def _synchronize(device):
	if device.type == 'cuda':
		torch.cuda.synchronize()
	elif device.type == 'mps' and hasattr(torch, 'mps'):
		torch.mps.synchronize()


def _seconds_per_frame(seconds, nframes):
	return float(seconds) / float(max(int(nframes), 1))


def _is_oom(exc):
	message = str(exc).lower()
	return 'out of memory' in message or 'resource exhausted' in message


def rgb_to_gray(frames, chunk=_GRAY_CHUNK):
	scale = frames.dtype == np.uint8 or np.max(frames) > 1.0
	gray = np.empty(frames.shape[:-1], dtype=np.float64)
	for start in range(0, frames.shape[0], chunk):
		rgb = frames[start:start + chunk].astype(np.float64)
		if scale:
			rgb /= 255.0
		gray[start:start + chunk] = rgb @ _LUMA
	return gray


def clahe_video(gray):
	"""CLAHE on the whole (N, H, W) clip. Returns uint8 of the same shape."""
	gray = np.asarray(gray, dtype=np.float64)
	if gray.ndim != 3:
		raise ValueError(f'CLAHE expects a (N, H, W) clip, got shape {gray.shape}')
	if gray.size and np.nanmax(gray) > 1.0:
		gray = gray / 255.0
	enhanced = equalize_adapthist(gray, clip_limit=0.01)
	return np.clip(np.rint(enhanced * 255.0), 0, 255).astype(np.uint8)


def gray_to_uint8(gray):
	gray = np.asarray(gray)
	if gray.dtype == np.uint8:
		return gray
	if gray.size and np.nanmax(gray) <= 1.0:
		return np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
	return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def gray_to_rgb(gray):
	return np.repeat(np.asarray(gray, dtype=np.uint8)[..., None], 3, axis=3)


def remove_small_objects(mask, min_size=500):
	structure = _PLANE_CROSS if mask.ndim == 3 else _CROSS
	labeled, n = ndimage.label(mask, structure=structure)
	if n == 0:
		return np.asarray(mask, dtype=bool)
	counts = np.bincount(labeled.ravel())
	keep = counts >= min_size
	keep[0] = False
	return keep[labeled]


def fill_holes(mask):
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
	touches_edge[0] = False
	return ~touches_edge[background]


def moving_avg_mask(arr, n=4, threshold=0.49):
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
	cutoff = next((k for k in range(n + 1) if k / n > threshold), n + 1)
	return total >= cutoff


def _clean_class(smoothed, min_size=500):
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


def clean_mask(label_arr, verbose=False):
	if verbose:
		print('Cleaning masks...')
	classes = _LABELS

	def clean_one(class_id):
		return _clean_class(moving_avg_mask(label_arr == class_id), min_size=500)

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
	return labels[:, 0].to(dtype=torch.uint8).cpu().numpy()


def _no_prompt_inputs(model):
	cached = getattr(model, '_no_prompt_inputs', None)
	if cached is None:
		with torch.inference_mode():
			sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=None, masks=None)
			image_pe = model.prompt_encoder.get_dense_pe()
		cached = (sparse_emb, dense_emb, image_pe)
		model._no_prompt_inputs = cached
	return cached


def predict_movie(frames, model, device, seg_batch=4, verbose=False):
	nframes = frames.shape[0]
	labels = np.empty(frames.shape[:3], dtype=np.uint8)
	sparse_emb, dense_emb, image_pe = _no_prompt_inputs(model)
	start = 0
	batch = max(1, int(seg_batch))
	while start < nframes:
		this = min(batch, nframes - start)
		chunk = frames[start:start + this]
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
	return clean_mask(labels, verbose)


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
		rate = float(ds.CineRate)
		if rate > 0:
			return rate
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
		try:
			from pydicom.pixels import convert_color_space
			photometric = str(getattr(ds, 'PhotometricInterpretation', ''))
			if photometric.upper().startswith('YBR'):
				return convert_color_space(pixels, photometric, 'RGB')
		except Exception:
			return pixels
	return pixels


def _append_skip(skip_dir, filename, reason):
	os.makedirs(skip_dir, exist_ok=True)
	path = os.path.join(skip_dir, 'skipped_dicoms.txt')
	with open(path, 'a') as handle:
		handle.write(f'{filename}\t{reason}\n')


def _write_hdf5(save_path, echo, flow_raw, tracks, mask_dict, meta, rwave, compression):
	tmp_path = save_path + '.tmp'
	if os.path.exists(tmp_path):
		os.remove(tmp_path)

	def create(handle, name, data):
		if compression and compression > 0:
			return handle.create_dataset(
				name, data=data, compression='gzip', compression_opts=int(compression))
		return handle.create_dataset(name, data=data)

	try:
		with h5py.File(tmp_path, 'w') as handle:
			create(handle, 'echo', echo.astype(np.float16))
			flow_dset = create(handle, 'flow_raw', flow_raw.astype(np.float16))
			for key, value in meta.items():
				if value is None:
					continue
				flow_dset.attrs[key] = value
			create(handle, 'RWaveTime', rwave)
			group = handle.create_group('traj')
			create(group, 'offsets', tracks.offsets.astype(np.int64))
			create(group, 'xy', tracks.xy.astype(np.float32))
			create(group, 'start_frame', tracks.start_frame.astype(np.int32))
			create(group, 'scale', tracks.scale.astype(np.float32))
			create(group, 'flags', tracks.flags.astype(np.uint8))
			saved = []
			for name, mask in mask_dict.items():
				create(handle, name, np.asarray(mask, dtype=bool))
				saved.append(name)
			flow_dset.attrs['labels'] = saved
		os.replace(tmp_path, save_path)
	except Exception:
		if os.path.exists(tmp_path):
			os.remove(tmp_path)
		raise


def load_segmentor(checkpoint_dir=None, device=None):
	if checkpoint_dir is None:
		checkpoint_dir = _DEFAULT_CHECKPOINT
	if device is None:
		device = select_device()
	args_path = os.path.join(checkpoint_dir, 'args.json')
	if not os.path.isfile(args_path):
		local_args = os.path.join(_ROOT, 'checkpoint', 'args.json')
		if os.path.isfile(local_args):
			args_path = local_args
		else:
			raise FileNotFoundError(f'args.json not found in {checkpoint_dir}')
	with open(args_path, 'r') as handle:
		args = Namespace(**json.load(handle))
	args.dir_checkpoint = checkpoint_dir
	checkpoint = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
	if not os.path.isfile(checkpoint):
		raise FileNotFoundError(f'checkpoint_best.pth not found in {checkpoint_dir}')
	model = sam_model_registry[args.arch](args, checkpoint=checkpoint, num_classes=args.num_cls)
	return model.to(device).eval(), device


def process_video(dcm_path, save_path, skip_dir, segmentor, device, clahe=False,
				  flipLR=False, verbose=True, seg_batch=4, compression=4,
				  compile_flow=True, flow_batch=4, timing=False):
	if verbose:
		print('Opening file ' + dcm_path)
	try:
		ds = dcm.dcmread(dcm_path, force=True)
		pixels = ds.pixel_array
	except Exception as error:
		print('ERROR UNABLE TO READ DICOM:\n', error)
		_append_skip(skip_dir, os.path.basename(dcm_path), 'unreadable')
		return False

	pixel_spacing = _read_pixel_spacing(ds)
	frame_rate = _read_frame_rate(ds)
	rwave = _read_rwave(ds)
	missing = []
	if pixel_spacing is None:
		missing.append('pixel_spacing')
		print('ERROR no pixel spacing metadata. Flagging and skipping DICOM')
	if frame_rate is None:
		missing.append('frame_rate')
		print('ERROR no frame rate metadata. Flagging and skipping DICOM')
	if rwave is None:
		missing.append('RWaveTime')
		print('ERROR no RWaveTimeVector metadata. Flagging and skipping DICOM')
	if missing:
		_append_skip(skip_dir, os.path.basename(dcm_path), 'missing:' + ','.join(missing))
		return False

	if timing:
		_synchronize(device)
		compute_started = time.perf_counter()
	else:
		compute_started = None

	pixels = _maybe_rgb(ds, pixels)
	frames = _ensure_rgb_movie(pixels, verbose=verbose)
	if flipLR:
		frames = np.ascontiguousarray(np.flip(frames, axis=2))
		if verbose:
			print(f'Flipped pixel array left-right, shape is now {frames.shape}')
	if verbose:
		print(f'Pixel data obtained, of shape {frames.shape}')

	echo = rgb_to_gray(frames)
	if clahe:
		if verbose:
			print(f'Applying 3D CLAHE to the grayscale clip of shape {echo.shape}')
		flow_gray = clahe_video(echo)
		echo_saved = flow_gray.astype(np.float64) / 255.0
	else:
		flow_gray = gray_to_uint8(echo)
		echo_saved = echo

	if timing:
		_synchronize(device)
		seg_started = time.perf_counter()
	else:
		seg_started = None
	mask_dict = predict_movie(gray_to_rgb(flow_gray), segmentor, device,
							  seg_batch=seg_batch, verbose=verbose)
	if timing:
		_synchronize(device)
		seg_seconds = time.perf_counter() - seg_started
	else:
		seg_seconds = None
	if mask_dict is None:
		_append_skip(skip_dir, os.path.basename(dcm_path), 'segmentation_failed')
		return False

	try:
		patient_id = str(ds.PatientID)
	except Exception:
		patient_id = os.path.basename(dcm_path).split('_')[0]
	try:
		heart_rate = float(ds.HeartRate)
	except Exception:
		heart_rate = 0.0
	try:
		sop_uid = str(ds.SOPInstanceUID)
	except Exception:
		sop_uid = os.path.splitext(os.path.basename(dcm_path))[0]

	cine = EchoCine(
		frames=np.ascontiguousarray(flow_gray),
		fps=float(frame_rate),
		sop_instance_uid=sop_uid,
		path=str(dcm_path),
		region_bbox=None,
		photometric=str(getattr(ds, 'PhotometricInterpretation', '')),
		heart_rate=heart_rate,
	)
	if verbose:
		print('Extracting dense trajectories and raw DeepFlow')
	config = IDTConfig(keep_flow=True)
	tracks = extract_trajectories(
		cine,
		device=str(device),
		config=config,
		compile_flow=compile_flow,
		progress=verbose,
		flow_batch=flow_batch,
		timing=timing,
	)
	if timing:
		_synchronize(device)
		total_seconds = time.perf_counter() - compute_started
	if tracks.flow_raw is None:
		print('ERROR raw flow was not returned by IDT')
		_append_skip(skip_dir, os.path.basename(dcm_path), 'missing_raw_flow')
		return False

	flow_raw = np.asarray(tracks.flow_raw, dtype=np.float32)
	flow_raw *= float(pixel_spacing) * float(frame_rate)

	meta = {
		'frame_rate': float(frame_rate),
		'nframes': int(echo_saved.shape[0]),
		'pixel_spacing': float(pixel_spacing),
		'ID': patient_id,
		'HR': heart_rate,
		'mode': 'A4C',
		'units_converted': True,
		'clahe': bool(clahe),
		'n_tracks': int(tracks.n_tracks),
	}
	_write_hdf5(save_path, echo_saved, flow_raw, tracks, mask_dict, meta, rwave, compression)
	if verbose:
		print(f'Wrote {save_path} with {tracks.n_tracks} tracks')
	if timing:
		nframes = int(echo_saved.shape[0])
		flow_seconds = 0.0 if tracks.flow_seconds is None else float(tracks.flow_seconds)
		traj_seconds = 0.0 if tracks.traj_seconds is None else float(tracks.traj_seconds)
		print(
			f'Timing {os.path.basename(dcm_path)}: '
			f'segmentation {_seconds_per_frame(seg_seconds, nframes):.4f} s/frame, '
			f'flow {_seconds_per_frame(flow_seconds, nframes):.4f} s/frame, '
			f'trajectories {_seconds_per_frame(traj_seconds, nframes):.4f} s/frame, '
			f'total {_seconds_per_frame(total_seconds, nframes):.4f} s/frame'
		)
	return True


def process_folder(dcm_folder, output_folder, segmentor, device, clahe=False,
				   flipLR=False, verbose=True, recalculate=False, seg_batch=4,
				   compression=4, compile_flow=True, nchunks=1, chunk_index=0,
				   flow_batch=4, timing=False):
	hdf5_dir = os.path.join(output_folder, 'hdf5_files')
	skip_dir = os.path.join(output_folder, 'skipped')
	os.makedirs(hdf5_dir, exist_ok=True)
	os.makedirs(skip_dir, exist_ok=True)
	names = [name for name in os.listdir(dcm_folder) if name.lower().endswith('.dcm')
			 and not name.startswith('._')]
	names.sort()
	if nchunks < 1:
		print(f'ERROR nchunks must be >= 1, got {nchunks}')
		return
	if chunk_index < 0 or chunk_index >= nchunks:
		print(f'ERROR chunk_index {chunk_index} is outside 0..{nchunks - 1}')
		return
	chunks = np.array_split(np.arange(len(names)), nchunks)
	chunk_indices = chunks[chunk_index]
	if len(chunk_indices) == 0:
		print(f'Chunk {chunk_index} of {nchunks} is empty')
		return
	names = [names[int(index)] for index in chunk_indices]
	if verbose:
		print(f'Found {len(names)} DICOM files in chunk {chunk_index + 1}/{nchunks} from {dcm_folder}')
	for i, filename in enumerate(names):
		dcm_path = os.path.join(dcm_folder, filename)
		save_path = os.path.join(hdf5_dir, os.path.splitext(filename)[0] + '.hdf5')
		if os.path.exists(save_path) and not recalculate:
			if verbose:
				print(f'{save_path} already exists, skipping')
			continue
		if verbose:
			print(f'Processing file {i + 1}/{len(names)}: {filename}')
		try:
			process_video(
				dcm_path, save_path, skip_dir, segmentor, device,
				clahe=clahe, flipLR=flipLR, verbose=verbose, seg_batch=seg_batch,
				compression=compression, compile_flow=compile_flow,
				flow_batch=flow_batch, timing=timing)
		except Exception:
			traceback.print_exc()
			print(f'An error occurred. Skipping {filename}')
			_append_skip(skip_dir, filename, 'exception')
		finally:
			gc.collect()
			_empty_cache(device)


def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description='Segment echo DICOMs, extract dense tracks and raw DeepFlow, save HDF5.')
	parser.add_argument('--dcm-folder', required=True, help='Directory of .dcm cine files')
	parser.add_argument('--output-folder', required=True, help='Output root; HDF5 files go in hdf5_files/')
	parser.add_argument('--clahe', action='store_true', help='Apply 3D CLAHE to the grayscale clip')
	parser.add_argument('--flipLR', action='store_true', help='Flip frames left-right before processing')
	parser.add_argument('--recalculate', action='store_true', help='Overwrite existing HDF5 files')
	parser.add_argument('--checkpoint', default=_DEFAULT_CHECKPOINT,
						help='Directory with args.json and checkpoint_best.pth')
	parser.add_argument('--seg-batch', type=int, default=4, help='Segmentation batch size')
	parser.add_argument('--flow-batch', type=int, default=4, help='DeepFlow pair batch size')
	parser.add_argument('--compression', type=int, default=4, help='gzip level; 0 disables compression')
	parser.add_argument('--no-compile-flow', action='store_true', help='Disable DeepFlow torch.compile')
	parser.add_argument('--nchunks', type=int, default=1, help='Split the DICOM list into this many chunks')
	parser.add_argument('--chunk-index', type=int, default=0, help='Chunk to process, from 0 to nchunks-1')
	parser.add_argument('--quiet', action='store_true', help='Reduce progress printing')
	parser.add_argument(
		'--timing', action='store_true',
		help='Print per-cine average time per frame for segmentation, optical flow, trajectories, and total computation')
	return parser.parse_args(argv)


if __name__ == '__main__':
	args = parse_args()
	segmentor, device = load_segmentor(checkpoint_dir=args.checkpoint)
	print(f'Segmentor on {device}')
	process_folder(
		args.dcm_folder,
		args.output_folder,
		segmentor,
		device,
		clahe=args.clahe,
		flipLR=args.flipLR,
		verbose=not args.quiet,
		recalculate=args.recalculate,
		seg_batch=args.seg_batch,
		compression=args.compression,
		compile_flow=not args.no_compile_flow,
		nchunks=args.nchunks,
		chunk_index=args.chunk_index,
		flow_batch=args.flow_batch,
		timing=args.timing,
	)
