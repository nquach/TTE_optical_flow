"""Add dense trajectories to existing HDF5 files from saved echo frames.

Each file is rewritten to a temporary copy and atomically replaced. Existing
echo, flow, masks, and RWaveTime datasets are preserved. Files that already
contain traj are skipped unless --recalculate is set. Saved flow_raw or flow
is reused when it matches the echo clip; otherwise DeepFlow is recomputed.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import traceback

import h5py
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
	sys.path.insert(0, _ROOT)

try:
	from idt_echo.config import IDTConfig
	from idt_echo.extract import extract_trajectories
except ImportError as exc:
	raise SystemExit(
		'ERROR idt_echo is required. It is the local package in this folder.'
	) from exc

_DEFAULT_HDF5_FOLDER = '/Volumes/DockSSD/research/RVENet/hdf5_files/merged'
_TRAJ_DATASETS = ('offsets', 'xy', 'start_frame', 'scale', 'flags')


def gray_to_uint8(gray):
	gray = np.asarray(gray)
	if gray.dtype == np.uint8:
		return gray
	if gray.size and np.nanmax(gray) <= 1.0:
		return np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
	return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def list_hdf5_files(hdf5_folder):
	names = []
	for filename in sorted(os.listdir(hdf5_folder)):
		if filename.startswith('._'):
			continue
		if filename.lower().endswith('.hdf5'):
			names.append(os.path.join(hdf5_folder, filename))
	return names


def default_log_dir(hdf5_folder):
	return os.path.join(os.path.dirname(os.path.abspath(hdf5_folder)), 'traj_update')


def append_log(log_dir, filename, message):
	os.makedirs(log_dir, exist_ok=True)
	path = os.path.join(log_dir, filename)
	with open(path, 'a') as handle:
		handle.write(message.rstrip() + '\n')


def flow_dataset(handle):
	"""Prefer autostrain flow_raw; fall back to legacy RVENet/TTE flow."""
	if 'flow_raw' in handle:
		return handle['flow_raw']
	if 'flow' in handle:
		return handle['flow']
	return None


def load_saved_pixel_flow(handle, echo_shape):
	"""Return pixel-unit flow (N-1, H, W, 2) or (None, reason) if unusable."""
	dataset = flow_dataset(handle)
	if dataset is None:
		return None, 'missing flow_raw and flow'
	name = dataset.name.rsplit('/', 1)[-1]
	flow = np.asarray(dataset[()], dtype=np.float32)
	n_frames, height, width = (int(echo_shape[0]), int(echo_shape[1]), int(echo_shape[2]))
	if flow.ndim != 4 or flow.shape[-1] != 2:
		return None, f'{name} must have shape (T, H, W, 2), got {flow.shape}'
	if flow.shape[1] != height or flow.shape[2] != width:
		return None, (
			f'{name} spatial shape {flow.shape[1:3]} does not match echo {(height, width)}'
		)
	if flow.shape[0] == n_frames:
		flow = flow[: n_frames - 1]
	elif flow.shape[0] != n_frames - 1:
		return None, f'{name} length {flow.shape[0]} does not match echo frames {n_frames}'
	units_converted = bool(dataset.attrs.get('units_converted', True))
	if units_converted:
		if 'pixel_spacing' not in dataset.attrs or 'frame_rate' not in dataset.attrs:
			return None, f'{name} is missing pixel_spacing or frame_rate'
		pixel_spacing = float(dataset.attrs['pixel_spacing'])
		frame_rate = float(dataset.attrs['frame_rate'])
		if not np.isfinite(pixel_spacing) or pixel_spacing <= 0:
			return None, f'{name} pixel_spacing is unusable'
		if not np.isfinite(frame_rate) or frame_rate <= 0:
			return None, f'{name} frame_rate is unusable'
		flow = flow / (pixel_spacing * frame_rate)
	return flow, None


def has_traj(filepath):
	try:
		with h5py.File(filepath, 'r') as handle:
			if 'traj' not in handle:
				return False
			group = handle['traj']
			return all(name in group for name in _TRAJ_DATASETS)
	except Exception:
		return False


def write_traj(filepath, tracks, compression):
	tmp_path = filepath + '.tmp'
	if os.path.exists(tmp_path):
		os.remove(tmp_path)
	shutil.copy2(filepath, tmp_path)
	try:
		with h5py.File(tmp_path, 'r+') as handle:
			if 'traj' in handle:
				del handle['traj']
			group = handle.create_group('traj')
			kwargs = {}
			if compression and compression > 0:
				kwargs = {'compression': 'gzip', 'compression_opts': int(compression)}
			group.create_dataset('offsets', data=tracks.offsets.astype(np.int64), **kwargs)
			group.create_dataset('xy', data=tracks.xy.astype(np.float32), **kwargs)
			group.create_dataset('start_frame', data=tracks.start_frame.astype(np.int32), **kwargs)
			group.create_dataset('scale', data=tracks.scale.astype(np.float32), **kwargs)
			group.create_dataset('flags', data=tracks.flags.astype(np.uint8), **kwargs)
		os.replace(tmp_path, filepath)
	except Exception:
		if os.path.exists(tmp_path):
			os.remove(tmp_path)
		raise


def process_file(filepath, device, compression=4, compile_flow=True, verbose=True, flow_batch=4,
				 recompute_flow=False):
	saved_flow = None
	fallback_reason = None
	with h5py.File(filepath, 'r') as handle:
		if 'echo' not in handle:
			raise KeyError('missing echo')
		echo = handle['echo'][()]
		frames = gray_to_uint8(echo)
		if frames.ndim != 3 or frames.shape[0] < 2:
			raise ValueError(f'echo must have shape (N, H, W) with N>=2, got {frames.shape}')
		if not recompute_flow:
			saved_flow, fallback_reason = load_saved_pixel_flow(handle, frames.shape)
	if verbose:
		print(f'Extracting dense trajectories from echo {frames.shape}')
		if saved_flow is not None:
			print('Reusing saved optical flow')
		elif recompute_flow:
			print('Recomputing DeepFlow')
		elif fallback_reason:
			print(f'Recomputing DeepFlow because {fallback_reason}')
		else:
			print('Recomputing DeepFlow')
	tracks = extract_trajectories(
		frames,
		device=device,
		config=IDTConfig(keep_flow=False),
		compile_flow=compile_flow,
		progress=verbose,
		flow_batch=flow_batch,
		flow=saved_flow,
	)
	write_traj(filepath, tracks, compression)
	if verbose:
		print(f'Wrote traj to {filepath} with {tracks.n_tracks} tracks')
	return int(tracks.n_tracks)


def process_folder(hdf5_folder, log_dir, recalculate=False, compression=4,
				   compile_flow=True, verbose=True, device='auto', nchunks=1, chunk_index=0,
				   flow_batch=4, recompute_flow=False):
	os.makedirs(log_dir, exist_ok=True)
	file_list = list_hdf5_files(hdf5_folder)
	if nchunks < 1:
		print(f'ERROR nchunks must be >= 1, got {nchunks}')
		return 0, 0, 0
	if chunk_index < 0 or chunk_index >= nchunks:
		print(f'ERROR chunk_index {chunk_index} is outside 0..{nchunks - 1}')
		return 0, 0, 0
	chunk_indices = np.array_split(np.arange(len(file_list)), nchunks)[chunk_index]
	if len(chunk_indices) == 0:
		print(f'Chunk {chunk_index} of {nchunks} is empty')
		return 0, 0, 0
	file_list = [file_list[int(index)] for index in chunk_indices]
	n_done = 0
	n_skip = 0
	n_fail = 0
	if verbose:
		print(f'Found {len(file_list)} HDF5 files in chunk {chunk_index + 1}/{nchunks} from {hdf5_folder}')
	for i, filepath in enumerate(file_list):
		filename = os.path.basename(filepath)
		if verbose:
			print(f'Processing file {i + 1}/{len(file_list)}: {filepath}')
		if has_traj(filepath) and not recalculate:
			n_skip += 1
			append_log(log_dir, 'skipped.txt', f'{filename}\talready_has_traj')
			if verbose:
				print(f'{filepath} already has traj, skipping')
			continue
		try:
			n_tracks = process_file(
				filepath, device=device, compression=compression,
				compile_flow=compile_flow, verbose=verbose, flow_batch=flow_batch,
				recompute_flow=recompute_flow)
			n_done += 1
			append_log(log_dir, 'completed.txt', f'{filename}\t{n_tracks}')
		except Exception as exc:
			n_fail += 1
			traceback.print_exc()
			append_log(log_dir, 'failed.txt', f'{filename}\t{exc}')
			print(f'ERROR failed {filename}: {exc}')
		finally:
			gc.collect()
	summary = (
		f'done={n_done} skipped={n_skip} failed={n_fail} total={len(file_list)}'
	)
	summary_name = 'summary.txt' if nchunks == 1 else f'summary_chunk{chunk_index}.txt'
	append_log(log_dir, summary_name, summary)
	print(summary)
	return n_done, n_skip, n_fail


def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description='Add dense trajectories to existing HDF5 files from saved echo frames.')
	parser.add_argument(
		'--hdf5-folder', default=_DEFAULT_HDF5_FOLDER,
		help='Directory of HDF5 files to update in place')
	parser.add_argument(
		'--log-dir', default=None,
		help='Directory for skip/fail logs; default is sibling traj_update/')
	parser.add_argument('--recalculate', action='store_true', help='Overwrite existing traj groups')
	parser.add_argument('--compression', type=int, default=4, help='gzip level; 0 disables compression')
	parser.add_argument('--no-compile-flow', action='store_true', help='Disable DeepFlow torch.compile')
	parser.add_argument('--flow-batch', type=int, default=4, help='DeepFlow pair batch size')
	parser.add_argument(
		'--recompute-flow', action='store_true',
		help='Ignore saved flow and recompute DeepFlow')
	parser.add_argument('--device', default='auto', help='Torch device for IDT extraction')
	parser.add_argument('--nchunks', type=int, default=1, help='Split the HDF5 list into this many chunks')
	parser.add_argument('--chunk-index', type=int, default=0, help='Chunk to process, from 0 to nchunks-1')
	parser.add_argument('--quiet', action='store_true', help='Reduce progress printing')
	return parser.parse_args(argv)


if __name__ == '__main__':
	args = parse_args()
	log_dir = args.log_dir or default_log_dir(args.hdf5_folder)
	process_folder(
		args.hdf5_folder,
		log_dir,
		recalculate=args.recalculate,
		compression=args.compression,
		compile_flow=not args.no_compile_flow,
		verbose=not args.quiet,
		device=args.device,
		nchunks=args.nchunks,
		chunk_index=args.chunk_index,
		flow_batch=args.flow_batch,
		recompute_flow=args.recompute_flow,
	)
