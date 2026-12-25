"""Chamber strain rate from spatial velocity gradients of raw DeepFlow.

Strain rate is the clinical spatial derivative of velocity (1/s). Longitudinal
and radial components use the same apex-axis split as OF_analysis_v6_WASE.py.
Each frame is summarized by the mean tracked-point strain rate.
"""

from __future__ import annotations

import argparse
import gc
import os
import pickle as pkl
import traceback

import h5py
import matplotlib.pyplot as plt
import numpy as np
import peakutils
import polars as pl
import skimage.measure
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter
from tqdm import tqdm

STRAIN_RATE_METHOD = 'spatial_gradient'
CURVE_SUMMARY = 'mean'
COMPONENTS = ['tot', 'rad', 'long']
COMPONENT_TITLES = {'tot': 'total', 'rad': 'radial', 'long': 'longitudinal'}
PEAK_KEYS = ['s', 'e', 'a']
VENTRICLE_SEGMENTS = ['global', 'base', 'mid', 'apex']
ATRIUM_SEGMENTS = ['global']
FLAG_KEPT = 0
MIN_DISTANCE_CM = 1e-4
MEAN_EMA_SPAN = 5
EMA_CYCLE_DIVISOR = 17
CONTRACTILE_PLATEAU_MS = 50.0


def safe_makedir(path):
	if not os.path.exists(path):
		os.makedirs(path)


def flow_dataset(handle):
	"""Prefer autostrain flow_raw; fall back to legacy RVENet/TTE flow."""
	if 'flow_raw' in handle:
		return handle['flow_raw']
	if 'flow' in handle:
		return handle['flow']
	raise KeyError('HDF5 file is missing flow_raw and flow')


class StrainRateDataset:
	def __init__(self, hdf5_filepath):
		self.CARDIACCYCLE_CALCULATED = False
		handle = h5py.File(hdf5_filepath, 'r')
		self.h5 = handle
		self.filename = os.path.splitext(os.path.basename(hdf5_filepath))[0]
		flow_ds = flow_dataset(handle)
		self.flow = flow_ds[()].astype(np.float32)
		self.echo = handle['echo'][()].astype(np.float32)
		self.nframes = int(self.flow.shape[0])
		self.frame_rate = float(flow_ds.attrs['frame_rate'])
		self.pixel_spacing = float(flow_ds.attrs['pixel_spacing'])
		self.ID = str(flow_ds.attrs.get('ID', self.filename))
		self.units_converted_flag = bool(flow_ds.attrs.get('units_converted', True))
		self.clahe = bool(flow_ds.attrs.get('clahe', False))
		if 'RWaveTime' in handle:
			self.RTimePresent = True
			self.RWaveTimes = handle['RWaveTime'][()]
		else:
			self.RTimePresent = False
		traj = handle['traj']
		self.traj_xy = traj['xy'][()].astype(np.float32)
		self.traj_offsets = traj['offsets'][()].astype(np.int64)
		self.traj_start = traj['start_frame'][()].astype(np.int32)
		self.traj_flags = traj['flags'][()].astype(np.uint8)
		self.n_tracks = int(self.traj_start.shape[0])

	def get_mask(self, label):
		if label not in self.h5:
			raise KeyError(f'mask {label} is missing from {self.filename}')
		mask = self.h5[label][()]
		if mask.ndim == 4:
			mask = mask[..., 0]
		return np.asarray(mask, dtype=bool)

	def close(self):
		self.h5.close()


def _frame_props(mask_arr, i):
	frame = np.squeeze(mask_arr[i])
	return skimage.measure.regionprops(skimage.measure.label(frame))


def find_correct_centroid(props):
	area_list = []
	centroid_list = []
	for prop in props:
		area_list.append(prop.area)
		centroid_list.append(prop.centroid)
	index = int(np.argmax(area_list))
	return centroid_list[index]


def find_vertex(props):
	area_list = [prop.area for prop in props]
	index = int(np.argmax(area_list))
	coords = props[index].coords
	top_idx = int(np.argmin(coords[:, 0]))
	return coords[top_idx]


def _track_points(mask_arr, nframes, finder, filter=True, savgol_window=10, savgol_poly=4, verbose=False):
	points = []
	i = 0
	while i < nframes:
		props = _frame_props(mask_arr, i)
		if len(props) >= 1:
			points.append(finder(props))
			i += 1
			continue
		if len(points) > 0:
			points.append(points[i - 1])
			if verbose:
				print('WARNING: EMPTY MASK at Frame ', i)
			i += 1
			continue
		j = i + 1
		found = None
		while j < nframes:
			props = _frame_props(mask_arr, j)
			if len(props) >= 1:
				found = finder(props)
				break
			j += 1
		if found is None:
			print('ERROR first frame has no reference point!')
			return None
		if verbose:
			print(f'WARNING: EMPTY MASK frame {i} to frame {j}, using point from frame {j}...')
		points.extend([found] * (j - i + 1))
		i = j + 1
	if filter:
		if len(points) < savgol_window:
			print('ERROR: Cannot apply savgol filter! List smaller than window')
		else:
			points = savgol_filter(points, savgol_window, savgol_poly, axis=0)
	return np.asarray(points, dtype=np.float64)


def calc_centroids(mask_arr, nframes, **kwargs):
	return _track_points(mask_arr, nframes, find_correct_centroid, **kwargs)


def calc_vertices(mask_arr, nframes, **kwargs):
	return _track_points(mask_arr, nframes, find_vertex, **kwargs)


def unit_axes(vertex, centroid):
	delta = np.asarray(centroid, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
	norm = np.linalg.norm(delta)
	if not np.isfinite(norm) or norm < 1e-8:
		long_xy = np.array([0.0, -1.0], dtype=np.float64)
	else:
		long_yx = delta / norm
		long_xy = np.array([long_yx[1], long_yx[0]], dtype=np.float64)
	rad_xy = np.array([-long_xy[1], long_xy[0]], dtype=np.float64)
	return long_xy, rad_xy


def cardiac_cycles_by_RTime(ds, rr_sys_ratio=0.333, verbose=False):
	if not ds.RTimePresent:
		print('ERROR no R Wave Time Vector metadata present for automatic cardiac cycle calculation!')
		return []
	r_times = np.atleast_1d(np.asarray(ds.RWaveTimes, dtype=np.float64))
	if r_times.size < 2:
		print('ERROR not enough R waves recorded to determine at least 1 cardiac cycle!')
		return []
	frame_times = np.arange(ds.nframes) * (1000.0 / ds.frame_rate)

	def interval_frames(start, stop):
		idx = np.atleast_1d(np.squeeze(np.argwhere(np.logical_and(frame_times >= start, frame_times <= stop))))
		if idx.size == 0:
			return None
		return [int(idx[0]), int(idx[-1])]

	cycles = []
	for i in range(r_times.size - 1):
		r1 = r_times[i]
		r2 = r_times[i + 1]
		sys_end = r1 + (r2 - r1) * rr_sys_ratio
		sys_f = interval_frames(r1, sys_end)
		dia_f = interval_frames(sys_end, r2)
		if sys_f is None or dia_f is None:
			continue
		complete = bool(r1 >= frame_times[0] and r2 <= frame_times[-1])
		cycles.append({'sys': sys_f, 'dia': dia_f, 'complete': complete})

	ds.sys_frames = [c['sys'] for c in cycles]
	ds.dia_frames = [c['dia'] for c in cycles]
	ds.CARDIACCYCLE_CALCULATED = True
	if verbose:
		print('cardiac cycles:', cycles)
	return cycles


def compute_reference_points(ds, label, ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4, verbose=False):
	n_mask = min(ds.nframes, ds.get_mask(label).shape[0])
	kwargs = dict(filter=ref_filter_flag, savgol_window=ref_savgol_window, savgol_poly=ref_savgol_poly, verbose=verbose)
	if label in ('rv', 'lv'):
		inner_masks = ds.get_mask(label + '_inner')[:n_mask]
		centroid = calc_centroids(inner_masks, n_mask, **kwargs)
		vertex = calc_vertices(inner_masks, n_mask, **kwargs)
		if centroid is None or vertex is None:
			return None
		return {'centroid': centroid, 'vertex': vertex}
	if label in ('ra', 'la'):
		ref_label = 'rv' if label == 'ra' else 'lv'
		centroid = calc_centroids(ds.get_mask(label + '_inner')[:n_mask], n_mask, **kwargs)
		ref_centroid = calc_centroids(ds.get_mask(ref_label + '_inner')[:n_mask], n_mask, **kwargs)
		if centroid is None or ref_centroid is None:
			return None
		return {'centroid': centroid, 'ref_centroid': ref_centroid}
	raise ValueError(f'label must be [ra, rv, la, lv], got {label}')


def chamber_tracks(ds, mask):
	"""Keep FLAG_KEPT tracks whose origin lies inside the chamber mask."""
	kept = []
	height, width = mask.shape[1], mask.shape[2]
	n_mask = mask.shape[0]
	for i in range(ds.n_tracks):
		if int(ds.traj_flags[i]) != FLAG_KEPT:
			continue
		xy = ds.traj_xy[int(ds.traj_offsets[i]):int(ds.traj_offsets[i + 1])]
		start = int(ds.traj_start[i])
		if start < 0 or start >= n_mask or xy.shape[0] == 0:
			continue
		x0 = int(np.clip(np.rint(xy[0, 0]), 0, width - 1))
		y0 = int(np.clip(np.rint(xy[0, 1]), 0, height - 1))
		if not mask[start, y0, x0]:
			continue
		kept.append({'xy': xy, 'start': start})
	return kept


def sample_field(field, x, y):
	x = np.atleast_1d(np.asarray(x, dtype=np.float64))
	y = np.atleast_1d(np.asarray(y, dtype=np.float64))
	coords = np.vstack([y, x])
	return map_coordinates(field, coords, order=1, mode='nearest')


def velocity_components(flow_frame, long_xy, rad_xy, flip_rad=False):
	u = flow_frame[..., 0]
	v = flow_frame[..., 1]
	speed = np.sqrt(u * u + v * v)
	long_v = u * long_xy[0] + v * long_xy[1]
	rad_v = u * rad_xy[0] + v * rad_xy[1]
	if flip_rad:
		rad_v = -rad_v
	return speed, long_v, rad_v


def spatial_strain_rate_fields(flow_frame, spacing, long_xy, rad_xy, flip_rad=False):
	"""Clinical 2D strain-rate tensor from raw DeepFlow in cm/s."""
	u = flow_frame[..., 0]
	v = flow_frame[..., 1]
	du_dy, du_dx = np.gradient(u, spacing, spacing)
	dv_dy, dv_dx = np.gradient(v, spacing, spacing)
	sxx = du_dx
	syy = dv_dy
	sxy = 0.5 * (du_dy + dv_dx)
	lx, ly = float(long_xy[0]), float(long_xy[1])
	rx, ry = float(rad_xy[0]), float(rad_xy[1])
	if flip_rad:
		rx, ry = -rx, -ry
	long_sr = sxx * lx * lx + syy * ly * ly + 2.0 * sxy * lx * ly
	rad_sr = sxx * rx * rx + syy * ry * ry + 2.0 * sxy * rx * ry
	mean = 0.5 * (sxx + syy)
	disc = np.sqrt(np.maximum(((sxx - syy) * 0.5) ** 2 + sxy ** 2, 0.0))
	lam1 = mean + disc
	lam2 = mean - disc
	principal = np.where(np.abs(lam1) >= np.abs(lam2), lam1, lam2)
	sign = np.sign(sxx + syy)
	sign[sign == 0] = 1.0
	tot_sr = sign * np.maximum(np.abs(lam1), np.abs(lam2))
	return tot_sr, rad_sr, long_sr


def pack_tracks(tracks):
	if not tracks:
		return (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
				np.zeros((0, 2), dtype=np.float32), np.zeros(1, dtype=np.int64))
	lengths = np.asarray([track['xy'].shape[0] for track in tracks], dtype=np.int32)
	starts = np.asarray([track['start'] for track in tracks], dtype=np.int32)
	xy = np.concatenate([track['xy'] for track in tracks], axis=0).astype(np.float32)
	offsets = np.zeros(len(tracks) + 1, dtype=np.int64)
	offsets[1:] = np.cumsum(lengths)
	return starts, lengths, xy, offsets


def active_track_points(starts, lengths, xy, offsets, frame):
	local = frame - starts
	valid = (local >= 0) & (local < lengths)
	if not np.any(valid):
		return np.zeros((0, 2), dtype=np.float32), valid
	idx = offsets[:-1][valid] + local[valid]
	return xy[idx], valid


def segment_masks(y, x, vertex, max_dist, atrial):
	n = y.shape[0]
	masks = {'global': np.ones(n, dtype=bool)}
	if atrial or n == 0:
		return masks
	dist = np.hypot(y - vertex[0], x - vertex[1])
	if max_dist <= 0:
		masks['apex'] = np.zeros(n, dtype=bool)
		masks['mid'] = np.zeros(n, dtype=bool)
		masks['base'] = np.zeros(n, dtype=bool)
		return masks
	masks['apex'] = dist <= (max_dist / 3.0)
	masks['mid'] = (dist > (max_dist / 3.0)) & (dist <= (2.0 * max_dist / 3.0))
	masks['base'] = dist > (2.0 * max_dist / 3.0)
	return masks


def collect_tracked_strain_rates(ds, label, refs, tracks, verbose=False):
	"""Return per-frame arrays of tracked-point strain rates for tot/rad/long."""
	mask = ds.get_mask(label)[:ds.nframes]
	atrial = label in ('ra', 'la')
	flip_rad = atrial
	nframes = ds.nframes
	height, width = mask.shape[1], mask.shape[2]
	segments = ATRIUM_SEGMENTS if atrial else VENTRICLE_SEGMENTS
	samples = {seg: {comp: [np.zeros(0, dtype=np.float64) for _ in range(nframes)] for comp in COMPONENTS} for seg in segments}

	if atrial:
		vertex_list = refs['ref_centroid']
		centroid_list = refs['centroid']
	else:
		vertex_list = refs['vertex']
		centroid_list = refs['centroid']

	starts, lengths, xy, offsets = pack_tracks(tracks)
	iterator = range(nframes)
	if verbose:
		iterator = tqdm(iterator, desc=f'{label} strain rate', disable=False)

	for t in iterator:
		long_xy, rad_xy = unit_axes(vertex_list[t], centroid_list[t])
		speed, long_v, rad_v = velocity_components(ds.flow[t], long_xy, rad_xy, flip_rad=flip_rad)
		tot_sr, rad_sr, long_sr = spatial_strain_rate_fields(
			ds.flow[t], ds.pixel_spacing, long_xy, rad_xy, flip_rad=flip_rad)
		chamber = mask[t]
		# Dense chamber velocity magnitudes are computed so the split field is
		# available even when a frame has no tracks; curves still use tracks.
		_ = (speed, long_v, rad_v)

		if atrial:
			max_dist = 0.0
			vertex = vertex_list[t]
		else:
			vertex = vertex_list[t]
			ys, xs = np.nonzero(chamber)
			max_dist = 0.0 if ys.size == 0 else float(np.max(np.hypot(ys - vertex[0], xs - vertex[1])))

		pts, _ = active_track_points(starts, lengths, xy, offsets, t)
		if pts.shape[0] == 0:
			continue
		x = pts[:, 0]
		y = pts[:, 1]
		xi = np.clip(np.rint(x).astype(np.int32), 0, width - 1)
		yi = np.clip(np.rint(y).astype(np.int32), 0, height - 1)
		inside = chamber[yi, xi]
		if not np.any(inside):
			continue
		x = x[inside]
		y = y[inside]
		vals = {
			'tot': sample_field(tot_sr, x, y),
			'rad': sample_field(rad_sr, x, y),
			'long': sample_field(long_sr, x, y),
		}
		seg_masks = segment_masks(y, x, vertex, max_dist, atrial)
		for seg in segments:
			keep = seg_masks[seg]
			for comp in COMPONENTS:
				samples[seg][comp][t] = np.asarray(vals[comp][keep], dtype=np.float64)
	return samples


def _finite(values):
	arr = np.asarray(values, dtype=np.float64)
	return arr[np.isfinite(arr)]


def compute_mean_curves(samples):
	"""Per-frame mean of finite tracked-point strain rates, with empty-frame carry."""
	curves = {}
	for segment, comp_samples in samples.items():
		curves[segment] = {}
		nframes = len(comp_samples['tot'])
		for comp in COMPONENTS:
			mean_curve = np.zeros(nframes, dtype=np.float64)
			last = 0.0
			for t, values in enumerate(comp_samples[comp]):
				finite = _finite(values)
				if finite.size == 0:
					mean_curve[t] = last
				else:
					last = float(np.mean(finite))
					mean_curve[t] = last
			curves[segment][comp] = mean_curve
	return curves


def resolve_ema_span(ds, ema_span=MEAN_EMA_SPAN):
	"""Set EMA span to 1/17 of the mean R-R interval in frames."""
	if not ds.units_converted_flag or not ds.RTimePresent:
		return int(ema_span)
	r_times = np.atleast_1d(np.asarray(ds.RWaveTimes, dtype=np.float64))
	if r_times.size < 2:
		return int(ema_span)
	mean_rr_ms = float(np.mean(np.diff(r_times)))
	rr_frames = float(ds.frame_rate) * mean_rr_ms / 1000.0
	return max(1, int(round(rr_frames / float(EMA_CYCLE_DIVISOR))))


def ema_smooth_curve(curve, span=MEAN_EMA_SPAN):
	"""Bidirectional EMA smooth a 1D curve. Alpha is 2 / (span + 1)."""
	curve = np.asarray(curve, dtype=np.float64)
	n = int(curve.size)
	if n == 0:
		return curve
	span = max(1, int(span))
	alpha = 2.0 / (span + 1.0)
	forward = np.empty(n, dtype=np.float64)
	forward[0] = curve[0]
	one_minus = 1.0 - alpha
	for i in range(1, n):
		forward[i] = alpha * curve[i] + one_minus * forward[i - 1]
	backward = np.empty(n, dtype=np.float64)
	backward[-1] = forward[-1]
	for i in range(n - 2, -1, -1):
		backward[i] = alpha * forward[i] + one_minus * backward[i + 1]
	return backward


def _window_peak(curve, peaks_i, start, stop, fallback):
	n = len(curve)
	candidate_i = [int(k) for k in peaks_i if start <= k <= stop]
	if len(candidate_i) > 0:
		return candidate_i[int(np.argmax(curve[candidate_i]))]
	lo = int(min(max(start, 0), n - 1))
	hi = int(min(stop, n))
	if hi <= lo:
		return lo
	return int(fallback(curve[lo:hi]) + lo)


def pick_cycle_peaks(filt_sys, filt_dia, cycles, peak_thres=0.1, min_dist=2, sys_sign=1, dia_sign=1):
	sys_signed = sys_sign * filt_sys
	sys_peaks_i = peakutils.peak.indexes(sys_signed, thres=peak_thres, min_dist=min_dist)
	# Ventricles keep the original diastolic search on filt_dia with an argmin
	# fallback. Atria use dia_sign=-1 so e/a are the most negative peaks.
	if dia_sign < 0:
		dia_curve = -np.asarray(filt_dia, dtype=np.float64)
		dia_fallback = np.argmax
	else:
		dia_curve = filt_dia
		dia_fallback = np.argmin
	dia_peaks_i = peakutils.peak.indexes(dia_curve, thres=peak_thres, min_dist=min_dist)
	cycle_peaks = []
	for cycle in cycles:
		s_start, s_stop = cycle['sys']
		d_start, d_stop = cycle['dia']
		two_thirds = int(np.floor((d_stop - d_start) * 2 / 3))
		e_start, e_stop = d_start, d_start + two_thirds
		a_start = e_stop + 1
		a_stop = d_stop + 1
		cycle_peaks.append({
			'R_start': int(s_start),
			's': _window_peak(sys_signed, sys_peaks_i, s_start, s_stop, np.argmax),
			'e': _window_peak(dia_curve, dia_peaks_i, e_start, e_stop, dia_fallback),
			'a': _window_peak(dia_curve, dia_peaks_i, a_start, a_stop, dia_fallback),
			'R_end': int(d_stop),
		})
	return cycle_peaks


def aggregate_cycles(vals):
	vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
	if vals.size == 0:
		return np.nan, np.nan, np.nan
	return float(vals[np.argmax(np.abs(vals))]), float(np.mean(vals)), float(np.median(vals))


def integrate_cycle_strain(sr_curve, start, stop, dt):
	"""Trapezoidal integral of strain rate over one cycle, reset to 0 at start."""
	start = int(start)
	stop = int(stop)
	n = stop - start + 1
	strain = np.full(max(n, 0), np.nan, dtype=np.float64)
	if n <= 0:
		return strain
	seg = np.asarray(sr_curve[start:stop + 1], dtype=np.float64)
	strain[0] = 0.0
	if n > 1:
		strain[1:] = np.cumsum(0.5 * (seg[1:] + seg[:-1]) * float(dt))
	return strain


def peak_systolic_strain_index(strain_cycle, atrial=False):
	"""Ventricles take the cycle minimum; atria take the cycle maximum."""
	arr = np.asarray(strain_cycle, dtype=np.float64)
	if arr.size == 0 or not np.any(np.isfinite(arr)):
		return None
	if atrial:
		return int(np.nanargmax(arr))
	return int(np.nanargmin(arr))


def diastole_half_index(cycle):
	"""Last frame of the first half of diastole."""
	d_start, d_stop = int(cycle['dia'][0]), int(cycle['dia'][1])
	return d_start + (d_stop - d_start) // 2


def cycle_min_index(strain_cycle):
	"""Index of the most negative strain in one integrated cycle."""
	arr = np.asarray(strain_cycle, dtype=np.float64)
	if arr.size == 0 or not np.any(np.isfinite(arr)):
		return None
	return int(np.nanargmin(arr))


def contractile_plateau_strain(strain_curve, cycle, frame_rate):
	"""Median strain of the flattest 50 ms window in the second half of diastole."""
	half = diastole_half_index(cycle)
	lo = half + 1
	hi = int(cycle['dia'][1])
	nwin = max(1, int(np.round(CONTRACTILE_PLATEAU_MS * float(frame_rate) / 1000.0)))
	if hi < lo:
		return np.nan, None
	nwin = min(nwin, hi - lo + 1)
	best_std = None
	best_lo = lo
	best_med = np.nan
	for start in range(lo, hi - nwin + 2):
		vals = np.asarray(strain_curve[start:start + nwin], dtype=np.float64)
		finite = vals[np.isfinite(vals)]
		if finite.size == 0:
			continue
		std = float(np.std(finite))
		if best_std is None or std < best_std:
			best_std = std
			best_lo = start
			best_med = float(np.median(finite))
	if best_std is None:
		return np.nan, None
	return best_med, int(best_lo + nwin // 2)


def cycle_strain_curves(sr_curve, cycles, frame_rate, atrial=False):
	"""Integrate each R-R cycle and pick ventricular or atrial strain metrics."""
	sr_curve = np.asarray(sr_curve, dtype=np.float64)
	nframes = int(sr_curve.size)
	dt = 1.0 / float(frame_rate)
	strain_curve = np.full(nframes, np.nan, dtype=np.float64)
	peak_idx = []
	peak_vals = []
	reservoir_idx = []
	reservoir_vals = []
	contractile_idx = []
	contractile_vals = []
	conduit_vals = []
	min_idx = []
	for cycle in cycles:
		start = int(cycle['sys'][0])
		stop = int(cycle['dia'][1])
		if start < 0 or stop >= nframes or stop < start:
			peak_idx.append(None)
			peak_vals.append(np.nan)
			reservoir_idx.append(None)
			reservoir_vals.append(np.nan)
			contractile_idx.append(None)
			contractile_vals.append(np.nan)
			conduit_vals.append(np.nan)
			min_idx.append(None)
			continue
		seg = integrate_cycle_strain(sr_curve, start, stop, dt)
		strain_curve[start:stop + 1] = seg
		if atrial:
			local_min = cycle_min_index(seg)
			if local_min is None:
				min_idx.append(None)
				cycle_min = np.nan
			else:
				min_idx.append(start + local_min)
				cycle_min = float(strain_curve[start + local_min])
			res_stop = min(diastole_half_index(cycle), stop)
			res_seg = strain_curve[start:res_stop + 1]
			local = peak_systolic_strain_index(res_seg, atrial=True)
			if local is None or not np.isfinite(cycle_min):
				reservoir_idx.append(None)
				reservoir_vals.append(np.nan)
			else:
				idx = start + local
				reservoir_idx.append(idx)
				reservoir_vals.append(float(strain_curve[idx] - cycle_min))
			plat, plat_idx = contractile_plateau_strain(strain_curve, cycle, frame_rate)
			contractile_idx.append(plat_idx)
			if np.isfinite(plat) and np.isfinite(cycle_min):
				contractile_vals.append(float(plat - cycle_min))
			else:
				contractile_vals.append(np.nan)
			if np.isfinite(reservoir_vals[-1]) and np.isfinite(contractile_vals[-1]):
				conduit_vals.append(float(reservoir_vals[-1] - contractile_vals[-1]))
			else:
				conduit_vals.append(np.nan)
			peak_idx.append(reservoir_idx[-1])
			peak_vals.append(reservoir_vals[-1])
			continue
		local = peak_systolic_strain_index(seg, atrial=False)
		if local is None:
			peak_idx.append(None)
			peak_vals.append(np.nan)
		else:
			idx = start + local
			peak_idx.append(idx)
			peak_vals.append(float(strain_curve[idx]))
		reservoir_idx.append(None)
		reservoir_vals.append(np.nan)
		contractile_idx.append(None)
		contractile_vals.append(np.nan)
		conduit_vals.append(np.nan)
		min_idx.append(None)
	return {
		'strain_curve': strain_curve,
		'peak_idx': peak_idx,
		'peak_vals': peak_vals,
		'reservoir_idx': reservoir_idx,
		'reservoir_vals': reservoir_vals,
		'contractile_idx': contractile_idx,
		'contractile_vals': contractile_vals,
		'conduit_vals': conduit_vals,
		'min_idx': min_idx,
	}


def analyze_component(comp, mean_curve, cycles, peak_thres=0.1, min_dist=2,
					  ema_span=MEAN_EMA_SPAN, atrial=False, frame_rate=1.0):
	filt = ema_smooth_curve(mean_curve, span=ema_span)
	if atrial:
		sys_sign = 1
		dia_sign = -1
	else:
		# Ventricular total, radial, and longitudinal systolic shortening is negative.
		sys_sign = -1
		dia_sign = 1
	cycle_peaks = pick_cycle_peaks(
		filt, filt, cycles, peak_thres=peak_thres, min_dist=min_dist,
		sys_sign=sys_sign, dia_sign=dia_sign)
	values = {key: [] for key in PEAK_KEYS}
	for cp in cycle_peaks:
		values['s'].append(filt[cp['s']])
		values['e'].append(filt[cp['e']])
		values['a'].append(filt[cp['a']])
	metrics = {}
	cycle_sr = {}
	for key in PEAK_KEYS:
		peak, mean, median = aggregate_cycles(values[key])
		metrics[f'peak_{key}_strain_rate'] = peak
		metrics[f'mean_{key}_strain_rate'] = mean
		metrics[f'median_{key}_strain_rate'] = median
		cycle_sr[key] = [float(v) for v in values[key]]
	strain_info = cycle_strain_curves(filt, cycles, frame_rate, atrial=atrial)
	if atrial:
		for name, vals in (
			('reservoir_strain', strain_info['reservoir_vals']),
			('contractile_strain', strain_info['contractile_vals']),
			('conduit_strain', strain_info['conduit_vals']),
		):
			peak, mean, median = aggregate_cycles(vals)
			metrics[f'peak_{name}'] = peak
			metrics[f'mean_{name}'] = mean
			metrics[f'median_{name}'] = median
	else:
		peak, mean, median = aggregate_cycles(strain_info['peak_vals'])
		metrics['peak_systolic_strain'] = peak
		metrics['mean_peak_systolic_strain'] = mean
		metrics['median_peak_systolic_strain'] = median
	metrics['n_cycles'] = len(cycle_peaks)
	plot_data = {
		'mean_curve': filt,
		'cycle_peaks': cycle_peaks,
		'sys_sign': sys_sign,
		'cycle_strain_rate': cycle_sr,
		'strain_curve': strain_info['strain_curve'],
		'strain_peak_idx': strain_info['peak_idx'],
		'cycle_peak_systolic_strain': [float(v) for v in strain_info['peak_vals']],
		'reservoir_idx': strain_info['reservoir_idx'],
		'contractile_idx': strain_info['contractile_idx'],
		'min_idx': strain_info['min_idx'],
		'cycle_reservoir_strain': [float(v) for v in strain_info['reservoir_vals']],
		'cycle_contractile_strain': [float(v) for v in strain_info['contractile_vals']],
		'cycle_conduit_strain': [float(v) for v in strain_info['conduit_vals']],
		'atrial': bool(atrial),
	}
	return metrics, plot_data


def _shade_cycles(ax, x, cycles, nframes, legend=False):
	for i, cycle in enumerate(cycles):
		s_start, s_stop = cycle['sys']
		d_start, d_stop = cycle['dia']
		ax.axvspan(x[s_start], x[min(s_stop, nframes - 1)], facecolor='0.8', alpha=0.5,
				   label='Systole' if (legend and i == 0) else None)
		ax.axvspan(x[d_start], x[min(d_stop, nframes - 1)], facecolor='0.8', alpha=0.25,
				   label='Diastole' if (legend and i == 0) else None)


def _annotate_atrial_strain(ax, x, pdata, cycles):
	"""Mark atrial reservoir and contractile distances with dashed lines and arrows."""
	strain = np.asarray(pdata['strain_curve'], dtype=np.float64)
	min_idx = pdata.get('min_idx', [])
	res_idx = pdata.get('reservoir_idx', [])
	plat_idx = pdata.get('contractile_idx', [])
	n = min(len(cycles), len(min_idx), len(res_idx), len(plat_idx))
	for i in range(n):
		if min_idx[i] is None or res_idx[i] is None or plat_idx[i] is None:
			continue
		start = int(cycles[i]['sys'][0])
		stop = int(cycles[i]['dia'][1])
		i_min = int(min_idx[i])
		i_res = int(res_idx[i])
		i_plat = int(plat_idx[i])
		y_min = float(strain[i_min])
		y_res = float(strain[i_res])
		y_plat = float(strain[i_plat])
		if not (np.isfinite(y_min) and np.isfinite(y_res) and np.isfinite(y_plat)):
			continue
		ax.hlines(y_min, x[start], x[stop], linestyles='dashed', colors='0.35', lw=0.8)
		ax.hlines(y_res, x[start], x[stop], linestyles='dashed', colors='r', lw=0.8)
		ax.hlines(y_plat, x[start], x[stop], linestyles='dashed', colors='b', lw=0.8)
		ax.annotate(
			'', xy=(x[i_res], y_res), xytext=(x[i_res], y_min),
			arrowprops=dict(arrowstyle='<->', color='r', lw=1.0))
		ax.annotate(
			'', xy=(x[i_plat], y_plat), xytext=(x[i_plat], y_min),
			arrowprops=dict(arrowstyle='<->', color='b', lw=1.0))


def plot_segment_derived(ds, label, segment, plot_data, cycles, save_path):
	comps = [comp for comp in COMPONENTS if comp in plot_data]
	fig, axes = plt.subplots(
		nrows=2, ncols=len(comps), sharex=True, figsize=(5 * len(comps), 7), squeeze=False)
	x = np.arange(ds.nframes) * (1000.0 / ds.frame_rate)
	for j, comp in enumerate(comps):
		pdata = plot_data[comp]
		ax_sr = axes[0][j]
		_shade_cycles(ax_sr, x, cycles, ds.nframes, legend=(j == 0))
		ax_sr.plot(x, pdata['mean_curve'], 'k-', label='strain rate')
		cps = pdata['cycle_peaks']
		s_idx = [cp['s'] for cp in cps]
		ax_sr.plot(x[s_idx], pdata['mean_curve'][s_idx], 'r+', ms=10, label='s')
		for key, marker in (('e', 'b+'), ('a', 'c+')):
			idx = [cp[key] for cp in cps]
			ax_sr.plot(x[idx], pdata['mean_curve'][idx], marker, ms=10, label=key)
		ax_sr.axhline(0, color='0.5', lw=0.5)
		ax_sr.set_ylabel('strain rate (1/s)')
		ax_sr.set_title(
			f'{segment.capitalize()} {label.upper()} {COMPONENT_TITLES[comp]} strain rate')
		if j == 0:
			ax_sr.legend(loc='upper right', fontsize=6)

		ax_st = axes[1][j]
		_shade_cycles(ax_st, x, cycles, ds.nframes, legend=(j == 0))
		ax_st.plot(x, pdata['strain_curve'], 'k-', label='strain')
		if pdata.get('atrial'):
			_annotate_atrial_strain(ax_st, x, pdata, cycles)
			res_idx = [int(i) for i in pdata['reservoir_idx'] if i is not None]
			if res_idx:
				ax_st.plot(x[res_idx], pdata['strain_curve'][res_idx], 'r+', ms=10, label='reservoir')
			plat_idx = [int(i) for i in pdata['contractile_idx'] if i is not None]
			if plat_idx:
				ax_st.plot(x[plat_idx], pdata['strain_curve'][plat_idx], 'b+', ms=10, label='contractile')
		else:
			idx = [int(i) for i in pdata['strain_peak_idx'] if i is not None]
			if idx:
				ax_st.plot(x[idx], pdata['strain_curve'][idx], 'r+', ms=10, label='peak systolic')
		ax_st.axhline(0, color='0.5', lw=0.5)
		ax_st.set_ylabel('strain')
		ax_st.set_title(f'{segment.capitalize()} {label.upper()} {COMPONENT_TITLES[comp]} strain')
		ax_st.set_xlabel('Time (ms)')
		if j == 0:
			ax_st.legend(loc='upper right', fontsize=6)
	fig.tight_layout()
	fig.savefig(save_path)
	plt.close(fig)


def analyze_label(ds, label, cycles, plot_dir, peak_thres=0.1, min_dist=2,
				  ema_span=MEAN_EMA_SPAN,
				  ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
				  save_plots=True, verbose=False):
	ema_span = resolve_ema_span(ds, ema_span=ema_span)
	if verbose:
		print(f'EMA span: {ema_span}')
	refs = compute_reference_points(ds, label, ref_filter_flag=ref_filter_flag,
									ref_savgol_window=ref_savgol_window,
									ref_savgol_poly=ref_savgol_poly, verbose=verbose)
	if refs is None:
		raise RuntimeError(f'failed to compute reference points for {label}')
	mask = ds.get_mask(label)[:ds.nframes]
	tracks = chamber_tracks(ds, mask)
	if verbose:
		print(f'{label}: {len(tracks)} kept tracks originate in the chamber mask')
	samples = collect_tracked_strain_rates(ds, label, refs, tracks, verbose=verbose)
	curves = compute_mean_curves(samples)
	result = {
		f'{label}_method': STRAIN_RATE_METHOD,
		f'{label}_curve_summary': CURVE_SUMMARY,
		f'{label}_n_tracks': len(tracks),
		f'{label}_frame_rate': float(ds.frame_rate),
		f'{label}_pixel_spacing': float(ds.pixel_spacing),
	}
	details = {
		'cycles': cycles,
		'frame_rate': float(ds.frame_rate),
		'nframes': int(ds.nframes),
		'method': STRAIN_RATE_METHOD,
		'curve_summary': CURVE_SUMMARY,
	}
	for segment, seg_curves in curves.items():
		seg_plot_data = {}
		try:
			for comp in COMPONENTS:
				metrics, plot_data = analyze_component(
					comp, seg_curves[comp], cycles,
					peak_thres=peak_thres, min_dist=min_dist,
					ema_span=ema_span, atrial=(label in ('ra', 'la')),
					frame_rate=ds.frame_rate)
				seg_plot_data[comp] = plot_data
				for key, value in metrics.items():
					result[f'{label}_{segment}_{comp}_{key}'] = value
			details.setdefault('cycle_strain_rate', {})[segment] = {
				comp: seg_plot_data[comp]['cycle_strain_rate'] for comp in seg_plot_data}
			if label in ('ra', 'la'):
				details.setdefault('cycle_reservoir_strain', {})[segment] = {
					comp: seg_plot_data[comp]['cycle_reservoir_strain'] for comp in seg_plot_data}
				details.setdefault('cycle_contractile_strain', {})[segment] = {
					comp: seg_plot_data[comp]['cycle_contractile_strain'] for comp in seg_plot_data}
				details.setdefault('cycle_conduit_strain', {})[segment] = {
					comp: seg_plot_data[comp]['cycle_conduit_strain'] for comp in seg_plot_data}
			else:
				details.setdefault('cycle_peak_systolic_strain', {})[segment] = {
					comp: seg_plot_data[comp]['cycle_peak_systolic_strain'] for comp in seg_plot_data}
			details.setdefault('mean_curves', {})[segment] = {
				comp: [float(v) for v in seg_curves[comp]] for comp in COMPONENTS}
		except Exception:
			traceback.print_exc()
			print(f'ERROR analyzing {label} {segment}, filling with NaN')
			for comp in COMPONENTS:
				for key in PEAK_KEYS:
					for stat in ('peak', 'mean', 'median'):
						result[f'{label}_{segment}_{comp}_{stat}_{key}_strain_rate'] = np.nan
				if label in ('ra', 'la'):
					for metric in ('reservoir_strain', 'contractile_strain', 'conduit_strain'):
						for stat in ('peak', 'mean', 'median'):
							result[f'{label}_{segment}_{comp}_{stat}_{metric}'] = np.nan
				else:
					result[f'{label}_{segment}_{comp}_peak_systolic_strain'] = np.nan
					result[f'{label}_{segment}_{comp}_mean_peak_systolic_strain'] = np.nan
					result[f'{label}_{segment}_{comp}_median_peak_systolic_strain'] = np.nan
				result[f'{label}_{segment}_{comp}_n_cycles'] = 0
			continue
		if save_plots:
			try:
				save_path = os.path.join(plot_dir, f'{ds.filename}_{segment}_{label}_strain_rate.png')
				plot_segment_derived(ds, label, segment, seg_plot_data, cycles, save_path)
			except Exception:
				traceback.print_exc()
				print(f'ERROR plotting {label} {segment}')
	return result, details


def _atomic_pkl_dump(data, path):
	tmp = path + '.tmp'
	with open(tmp, 'wb') as handle:
		pkl.dump(data, handle)
	os.replace(tmp, path)


def _load_result_pkl(path):
	try:
		with open(path, 'rb') as handle:
			data = pkl.load(handle)
	except Exception:
		print(f'ERROR could not read {path}')
		return None
	return data if isinstance(data, dict) else None


def list_hdf5_files(hdf5_folder):
	names = []
	for filename in sorted(os.listdir(hdf5_folder)):
		if filename.startswith('._'):
			continue
		if filename.lower().endswith('.hdf5'):
			names.append(os.path.join(hdf5_folder, filename))
	return names


def _select_chunk(file_list, nchunks, chunk_index):
	if nchunks < 1:
		print(f'ERROR nchunks must be >= 1, got {nchunks}')
		return None
	if chunk_index < 0 or chunk_index >= nchunks:
		print(f'ERROR chunk_index {chunk_index} is outside 0..{nchunks - 1}')
		return None
	chunks = np.array_split(np.arange(len(file_list)), nchunks)
	chunk_indices = chunks[chunk_index]
	if len(chunk_indices) == 0:
		print(f'Chunk {chunk_index} of {nchunks} is empty')
		return None
	return [file_list[int(index)] for index in chunk_indices]


def analyze_hdf5_folder(hdf5_folder, save_dir, label_list, recalculate=False, rr_sys_ratio=0.333,
						peak_thres=0.1, min_dist=2,
						ema_span=MEAN_EMA_SPAN,
						ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
						save_plots=True, verbose=True, nchunks=1, chunk_index=0):
	file_list = _select_chunk(list_hdf5_files(hdf5_folder), nchunks, chunk_index)
	if file_list is None:
		return
	error_list = []
	no_rtime_list = []
	for i, filepath in enumerate(file_list):
		filename = os.path.basename(filepath)
		if verbose:
			print(f'Processing file {i + 1}/{len(file_list)}: {filepath}')
		ds = None
		try:
			for label in label_list:
				save_subdir = os.path.join(save_dir, label + '_derived')
				pkl_dir = os.path.join(save_subdir, 'pkl_files')
				plot_dir = os.path.join(save_subdir, 'plots')
				safe_makedir(pkl_dir)
				safe_makedir(plot_dir)
				save_path = os.path.join(pkl_dir, os.path.splitext(filename)[0] + '_' + label + '_derived_data.pkl')
				if os.path.exists(save_path) and not recalculate:
					if verbose:
						print(f'{save_path} already exists, skipping!')
					continue
				try:
					if ds is None:
						ds = StrainRateDataset(filepath)
					if not ds.RTimePresent:
						print('ERROR no R time metadata present! Skipping')
						no_rtime_list.append(filepath)
						break
					cycles = cardiac_cycles_by_RTime(ds, rr_sys_ratio=rr_sys_ratio, verbose=verbose)
					if len(cycles) == 0:
						print('ERROR no cardiac cycles found! Skipping')
						if filepath not in error_list:
							error_list.append(filepath)
						break
					if verbose:
						print(f'Analyzing {label} mean curve...')
					result, details = analyze_label(
						ds, label, cycles, plot_dir, peak_thres=peak_thres,
						min_dist=min_dist, ema_span=ema_span,
						ref_filter_flag=ref_filter_flag, ref_savgol_window=ref_savgol_window,
						ref_savgol_poly=ref_savgol_poly, save_plots=save_plots,
						verbose=verbose)
					result['Filename'] = filename
					result['label'] = label
					result['_details'] = details
					_atomic_pkl_dump(result, save_path)
					if verbose:
						print(f'Saved {save_path}')
				except Exception:
					traceback.print_exc()
					print(f'An error occurred processing {label} of {filepath}')
					if filepath not in error_list:
						error_list.append(filepath)
				gc.collect()
		except Exception:
			traceback.print_exc()
			print(f'An error occurs processing this hdf5 file: {filepath}')
			if filepath not in error_list:
				error_list.append(filepath)
		finally:
			if ds is not None:
				ds.close()
			gc.collect()

	error_dir = os.path.join(save_dir, 'errors')
	safe_makedir(error_dir)
	if nchunks > 1:
		error_name = f'error_filelist_chunk{chunk_index}.pkl'
		rtime_name = f'no_rtime_chunk{chunk_index}.pkl'
	else:
		error_name = 'error_filelist.pkl'
		rtime_name = 'no_rtime.pkl'
	_atomic_pkl_dump(error_list, os.path.join(error_dir, error_name))
	_atomic_pkl_dump(no_rtime_list, os.path.join(error_dir, rtime_name))
	print(f'Total files unable to be processed: {len(error_list)}')
	print(f'Total files skipped for missing R wave times: {len(no_rtime_list)}')


def _master_rows(save_dir, label_list):
	rows = []
	for label in label_list:
		pkl_dir = os.path.join(save_dir, label + '_derived', 'pkl_files')
		if not os.path.isdir(pkl_dir):
			continue
		for filename in sorted(os.listdir(pkl_dir)):
			if not filename.endswith('.pkl') or filename.startswith('._'):
				continue
			data = _load_result_pkl(os.path.join(pkl_dir, filename))
			if data is None:
				continue
			base = {
				'Filename': data.get('Filename'),
				'label': data.get('label', label),
				'method': data.get(f'{label}_method', STRAIN_RATE_METHOD),
				'curve_summary': data.get(f'{label}_curve_summary', CURVE_SUMMARY),
			}
			segments = VENTRICLE_SEGMENTS if label in ('rv', 'lv') else ATRIUM_SEGMENTS
			for segment in segments:
				for comp in COMPONENTS:
					row = dict(base)
					row['segment'] = segment
					row['component'] = comp
					row['n_cycles'] = data.get(f'{label}_{segment}_{comp}_n_cycles', np.nan)
					for key in PEAK_KEYS:
						for stat in ('peak', 'mean', 'median'):
							row[f'{stat}_{key}_strain_rate'] = data.get(
								f'{label}_{segment}_{comp}_{stat}_{key}_strain_rate', np.nan)
					row['peak_systolic_strain'] = data.get(
						f'{label}_{segment}_{comp}_peak_systolic_strain', np.nan)
					row['mean_peak_systolic_strain'] = data.get(
						f'{label}_{segment}_{comp}_mean_peak_systolic_strain', np.nan)
					row['median_peak_systolic_strain'] = data.get(
						f'{label}_{segment}_{comp}_median_peak_systolic_strain', np.nan)
					for metric in ('reservoir_strain', 'contractile_strain', 'conduit_strain'):
						for stat in ('peak', 'mean', 'median'):
							row[f'{stat}_{metric}'] = data.get(
								f'{label}_{segment}_{comp}_{stat}_{metric}', np.nan)
					rows.append(row)
	return rows


def aggregate_master_csv(label_list, save_dir):
	rows = _master_rows(save_dir, label_list)
	csv_path = os.path.join(save_dir, 'master_strain_rate.csv')
	if not rows:
		print('No pickle files found for master CSV')
		return csv_path
	df = pl.from_dicts(rows, infer_schema_length=None)
	print(f'Saving master csv as {csv_path} ({df.height} rows, {df.width} columns)')
	df.write_csv(csv_path)
	return csv_path


def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description='Analyze mean strain-rate curves from HDF5 files and write a master CSV.')
	parser.add_argument('--output-folder', required=True, help='Root that contains hdf5_files/ and receives analysis outputs')
	parser.add_argument('--hdf5-folder', default=None, help='Override HDF5 directory; default is output-folder/hdf5_files')
	parser.add_argument('--labels', nargs='+', default=['rv', 'lv', 'ra', 'la'], help='Chambers to analyze')
	parser.add_argument('--recalculate', action='store_true')
	parser.add_argument('--rr-sys-ratio', type=float, default=0.333)
	parser.add_argument('--ema-span', type=int, default=MEAN_EMA_SPAN,
						help='Fallback EMA span when adaptive span cannot be computed')
	parser.add_argument('--peak-thres', type=float, default=0.1)
	parser.add_argument('--min-dist', type=int, default=2)
	parser.add_argument('--no-plots', action='store_true')
	parser.add_argument('--quiet', action='store_true')
	parser.add_argument('--nchunks', type=int, default=1, help='Split the HDF5 list into this many chunks')
	parser.add_argument('--chunk-index', type=int, default=0, help='Chunk to process, from 0 to nchunks-1')
	parser.add_argument('--aggregate-only', action='store_true',
						help='Rebuild master_strain_rate.csv from existing pickles')
	return parser.parse_args(argv)


if __name__ == '__main__':
	args = parse_args()
	if args.aggregate_only:
		aggregate_master_csv(args.labels, args.output_folder)
	else:
		hdf5_folder = args.hdf5_folder or os.path.join(args.output_folder, 'hdf5_files')
		analyze_hdf5_folder(
			hdf5_folder,
			args.output_folder,
			args.labels,
			recalculate=args.recalculate,
			rr_sys_ratio=args.rr_sys_ratio,
			peak_thres=args.peak_thres,
			min_dist=args.min_dist,
			ema_span=args.ema_span,
			save_plots=not args.no_plots,
			verbose=not args.quiet,
			nchunks=args.nchunks,
			chunk_index=args.chunk_index,
		)
		if args.nchunks == 1:
			aggregate_master_csv(args.labels, args.output_folder)
