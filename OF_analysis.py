"""Optical-flow velocity analysis for autostrain HDF5 files.

Adapted from TTE_optical_flow/OF_analysis_v6_WASE.py. Dense chamber-mask
percentiles are computed on flow_raw, or on flow when flow_raw is absent.
"""

import argparse
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import imageio.v3 as iio
import matplotlib.colors
import matplotlib.cm as cm
from tqdm import tqdm
from skimage import feature
from skimage.color import rgb2gray, gray2rgb
from skimage.morphology import disk
from skimage.util import img_as_ubyte
from skimage.transform import warp_polar
import skimage.measure
from matplotlib.colors import LogNorm, Normalize
import pickle as pkl
import multiprocessing
import gc
from scipy.signal import savgol_filter
import peakutils
import h5py
import polars as pl
from scipy.stats import mode
from tsmoothie.smoother import SpectralSmoother
import neurokit2 as nk
import traceback
import math
from shapely.geometry import LineString
from shapely.ops import unary_union, polygonize

#UTILITY FUNCTIONS
def safe_makedir(path):
	if not os.path.exists(path):
		os.makedirs(path)

def index_smallest_positive(l):
	non_neg = [i for i in l if i > 0]
	if len(non_neg) == 0:
		return None
	min = np.min(non_neg)
	return l.index(min)

def find_start_stop(arr):
	diffs = np.diff(arr)
	breaks = np.where(diffs != 1)[0] + 1
	clusters = []
	start_idx = 0
	for end_idx in breaks:
		clusters.append([arr[start_idx], arr[end_idx-1]])
		start_idx = end_idx
		clusters.append([arr[start_idx], arr[-1]])
	return clusters

def overlay_resize_img(arr1, arr2, resize_factor=0.25, alpha=0.5):
	arr1 = cv2.resize(img_as_ubyte(np.squeeze(arr1)), (0,0), fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_AREA)
	arr2 = cv2.resize(img_as_ubyte(np.squeeze(arr2)), (0,0), fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_AREA)
	beta = 1 - alpha
	overlayed = cv2.addWeighted(arr1, alpha, arr2, beta, 0)
	return overlayed

def fix_ecg(ecg_arr, sampling_rate, smooth_fraction=0.2, pad_len=20):
	ecg = nk.ecg_clean(ecg_arr, sampling_rate=sampling_rate, method='vg')
	smoother_ecg = SpectralSmoother(smooth_fraction=smooth_fraction, pad_len=pad_len)
	smoother_ecg.smooth(ecg)
	filt_ecg = np.squeeze(smoother_ecg.smooth_data[0])
	return filt_ecg

#frame_times = array of time of video frames in msec
#intervals = list of lists of start stop times in msec
def timeinterval2index(intervals, frame_times):
	frame_i = []
	for interval in intervals:
		start, stop = interval
		frame_indices = np.squeeze(np.argwhere(np.logical_and(frame_times >= start, frame_times <= stop)))
		frame_i.append([int(frame_indices[0]), int(frame_indices[-1])])
	return frame_i

def frame2time(intervals, sampling_rate):
	time_intervals = []
	for interval in intervals:
		time_intervals.append([float(i)/float(sampling_rate) for i in interval])
	return time_intervals

def vectorized_distance(frame, point):
	indices = np.argwhere(frame != 0)
	values = frame[frame != 0]
	diff = indices - point
	distances = np.sqrt(np.einsum('ij,ij->i', diff, diff))
	data_vectorized = np.column_stack((values, distances))
	return list(map(tuple, data_vectorized.tolist()))

def _as_mask_3d(mask):
	mask = np.asarray(mask)
	if mask.ndim == 4:
		mask = mask[..., 0]
	return np.asarray(mask, dtype=bool)


def flow_dataset(handle):
	"""Prefer autostrain flow_raw; fall back to legacy RVENet/TTE flow."""
	if 'flow_raw' in handle:
		return handle['flow_raw']
	if 'flow' in handle:
		return handle['flow']
	raise KeyError('HDF5 file is missing flow_raw and flow')


class OpticalFlowDataset:
	def __init__(self, hdf5_filepath):
		self.CARDIACCYCLE_CALCULATED = False
		f = h5py.File(hdf5_filepath, 'r')
		self.h5 = f
		self.filename = os.path.splitext(os.path.basename(hdf5_filepath))[0]
		self.ds_OF = flow_dataset(f)
		self.ds_echo = f['echo'] #this will be grayscale (N,H,W)
		self.vel_array = self.ds_OF[()].astype(np.float32) #deep copy the optical flow array
		self.nframes = int(self.vel_array.shape[0])
		self.mode = self.ds_OF.attrs.get('mode', 'A4C')
		if 'RWaveTime' in f:
			self.RTimePresent = True
			self.RWaveTimes = f['RWaveTime'][()]
		else:
			self.RTimePresent = False

		self.waveforms_present = bool(self.ds_OF.attrs.get('waveforms_present', False))
		self.units_converted_flag = bool(self.ds_OF.attrs.get('units_converted', True))
		if self.units_converted_flag:
			self.frame_rate = self.ds_OF.attrs['frame_rate']
			self.pixel_spacing = self.ds_OF.attrs['pixel_spacing']
			self.ID = self.ds_OF.attrs.get('ID', self.filename)
		else:
			self.frame_rate = 1
			self.pixel_spacing = 1
		if self.waveforms_present:
			if 'art' in f:
				self.art = f['art'][()]
				self.art_sampling_rate = f['art'].attrs['sampling_rate']
			else:
				print('ERROR no ART waveform!')

			if 'ecg' in f:
				self.ecg = f['ecg'][()]
				self.ecg_sampling_rate = f['ecg'].attrs['sampling_rate']
			else:
				print('ERROR no ECG waveform')
			if 'cvp' in f:
				self.cvp_exists = True
				self.cvp = f['cvp'][()]
				self.cvp_sampling_rate = f['cvp'].attrs['sampling_rate']
			else:
				self.cvp_exists = False
			if 'pap' in f:
				self.pap = f['pap'][()]
				self.pap_exists = True
				self.pap_sampling_rate = f['pap'].attrs['sampling_rate']
			else:
				self.pap_exists = False

		self.accepted_labels = list(self.ds_OF.attrs['labels'])
		self.accepted_params = ['velocity']
		self.mask_dict = {}
		for label in self.accepted_labels:
			self.mask_dict[label] = _as_mask_3d(f[label][()])[:self.nframes]

	def _validate_label(self, label):
		if label in self.accepted_labels:
			return True
		else:
			return False

	def _validate_param(self, param):
		if param in self.accepted_params:
			return True
		else:
			return False

	def _param_unit(self, param):
		if self.units_converted_flag:
			if param == 'velocity':
				return 'cm/s'
			elif param == 'acceleration':
				return 'cm/s2'
			elif param == 'PWR':
				return 'cm2/s3'
			else:
				print(f'ERROR! {param} is not a valid optical flow parameter, choose from {self.accepted_params}')
				return None
		else:
			if param == 'velocity':
				return 'pixel/frame'
			elif param == 'acceleration':
				return 'pixel/frame2'
			elif param == 'PWR':
				return 'pixel2/frame3'
			else:
				print(f'ERROR! {param} is not a valid optical flow parameter, choose from {self.accepted_params}')
				return None

	def get_echo(self):
		return np.asarray(self.ds_echo[:self.nframes])

	def get_mask(self, label):
		if self._validate_label(label):
			return self.mask_dict[label]
		else:
			print(f'ERROR {label} not a valid key. Choose from {self.accepted_labels}')
			return None

	def get_velocity(self, label):
		if self._validate_label(label):
			mask = self.get_mask(label)
			return self.vel_array[:self.nframes] * mask[..., None]
		else:
			print(f'ERROR {label} not a valid key. Choose from {self.accepted_labels}')
			return None

	def get_masked_arr(self, param, label):
		if param == 'velocity':
			return self.get_velocity(label)
		else:
			print(f'ERROR! {param} is not a valid optical flow parameter, choose from {self.accepted_params}')
			return

	#area of label_inner mask per frame in cm2 (pixel2 if units not converted)
	def get_chamber_area(self, label):
		inner_label = label + '_inner'
		if not self._validate_label(inner_label):
			print(f'ERROR {inner_label} not a valid key. Choose from {self.accepted_labels}')
			return None
		mask = self.get_mask(inner_label)
		pixel_count = mask[:self.nframes].reshape(self.nframes, -1).sum(axis=1).astype(np.float64)
		return pixel_count * float(self.pixel_spacing)**2

	def close(self):
		try:
			self.h5.close()
		except Exception:
			pass

def sysdia_frames_by_RTime(ds, recalculate=False, verbose=False, rr_sys_ratio=0.4):
	if not recalculate and ds.CARDIACCYCLE_CALCULATED:
		if verbose:
			print('Cardiac cycle info calculated already! skipping calculation by DICOM metadata!')
		return #skip if not recalculating and systolic and diastolic frames were already calculated
	if not ds.RTimePresent:
		print('ERROR no R Wave Time Vector metadata present for automatic cardiac cycle calculation!')
		return
	if ds.RWaveTimes.size < 2:
		print('ERROR not enough R waves recorded to determine at least 1 cardiac cycle!')
		return
	frame_times = np.arange(ds.nframes)*(1000/ds.frame_rate)
	sys_times = []
	dia_times = []
	if verbose:
		print('Calculating cardiac gating...')
	for i in range(ds.RWaveTimes.size-1):
		r1 = ds.RWaveTimes[i]
		r2 = ds.RWaveTimes[i+1]
		rr_time = r2 - r1
		sys_end = r1 + rr_time * rr_sys_ratio
		sys_interval = [r1, sys_end]
		dia_interval = [sys_end, r2]
		sys_times.append(sys_interval)
		dia_times.append(dia_interval)

	sys_frames = timeinterval2index(sys_times, frame_times)
	dia_frames = timeinterval2index(dia_times, frame_times)
	if verbose:
		print('systole frames:', sys_frames)
		print('diastole frames:', dia_frames)
	ds.sys_frames = sys_frames
	ds.dia_frames = dia_frames
	ds.CARDIACCYCLE_CALCULATED = True
	return

def sysdia_frames_by_ecg_lazy(ds, ecg_arr, sampling_rate=500, smooth_fraction=0.2, pad_len=20, recalculate=False, verbose=False,
												save_ecg_plot=False, save_dir=None, show_plot=False, rr_sys_ratio=0.4, sys_extension=2):
	if not recalculate and ds.CARDIACCYCLE_CALCULATED:
		if verbose:
			print('Cardiac cycle info calculated already! skipping calculation by ecg_lazy!')
		return #skip if not recalculating and systolic and diastolic frames were already calculated

	sys_i = []
	dia_i = []
	ecg = nk.ecg_clean(ecg_arr, sampling_rate=sampling_rate, method='vg')
	smoother_ecg = SpectralSmoother(smooth_fraction=smooth_fraction, pad_len=pad_len)
	smoother_ecg.smooth(ecg)
	filt_ecg = np.squeeze(smoother_ecg.smooth_data[0])
	n_elem = filt_ecg.shape[0]
	# Get R-peaks location
	_, rpeaks = nk.ecg_peaks(filt_ecg, sampling_rate=sampling_rate, method='khamis2016', correct_artifacts=True, show=False)
	r_i = rpeaks['ECG_R_Peaks']

	for i in range(len(r_i)-1):
		r1 = r_i[i].item()
		r2 = r_i[i+1].item()
		rr_time = r2 - r1
		sys_end = r1 + rr_time * rr_sys_ratio
		sys_interval = [r1, sys_end]
		dia_interval = [sys_end, r2]
		sys_i.append(sys_interval)
		dia_i.append(dia_interval)

	frame_times = np.arange(ds.nframes)*(1/ds.frame_rate)
	sys_frames = timeinterval2index(frame2time(sys_i, sampling_rate), frame_times)
	dia_frames = timeinterval2index(frame2time(dia_i, sampling_rate), frame_times)

	sys_frames = [[s[0], np.min([s[1] + sys_extension, ds.nframes-1])] for s in sys_frames] #add sys_extension frames to sys frames interval for better coverage
	if verbose:
		print('systole frames:', sys_frames)
		print('diastole frames:', dia_frames)

	if save_ecg_plot or show_plot:
		fig, ax = plt.subplots(nrows=1,ncols=1)
		ecg_times = np.arange(n_elem)*(1000/sampling_rate)
		ax.plot(ecg_times, filt_ecg)
		ax.set_xlabel('Time (msec)')
		ax.set_ylabel('Voltage (mV)')
		for start, stop in sys_i:
			ax.axvspan(ecg_times[start], ecg_times[stop], facecolor='0.8', alpha=0.5)
		for start, stop in dia_i:
			ax.axvspan(ecg_times[start], ecg_times[stop], facecolor='0.9', alpha=0.5)

		if save_dir != None and save_ecg_plot:
			safe_makedir(save_dir)
			save_name = ds.filename + '_' + label + '_' + param + '_sysdia_ecg_diagnostic_plot.png'
			save_path = os.path.join(save_dir, save_name)
			fig.savefig(save_path)
		else:
			if save_ecg_plot:
				print('ERROR save_dir cant be None if save_ecg_plot flag is True!')
		if not show_plot:
			plt.close(fig)

	ds.sys_frames = sys_frames
	ds.dia_frames = dia_frames
	ds.CARDIACCYCLE_CALCULATED = True
	return

#Point Finding
def find_correct_centroid(props):
	num_regions = len(props)
	area_list = []
	centroid_list = []
	for i in range(num_regions):
		prop = props[i]
		area_list.append(prop.area)
		centroid_list.append(prop.centroid)
	index = np.argmax(area_list)
	return centroid_list[index] #return centroid of region with largest pixel area

def _frame_props(mask_arr, i):
	frame = np.squeeze(mask_arr[i])
	if frame.ndim == 3:
		frame = frame[..., 0]
	return skimage.measure.regionprops(skimage.measure.label(frame))

def calc_centroids(mask_arr, nframes, filter=True, savgol_window=10, savgol_poly=4, verbose=False):
	if verbose:
		print('Calculating centroids...')
	centroid_list = []
	i = 0
	while i < nframes:
		props = _frame_props(mask_arr, i)
		if len(props) >= 1:
			centroid_list.append(find_correct_centroid(props))
			i += 1
			continue
		if len(centroid_list) > 0:
			centroid_list.append(centroid_list[i-1]) #copy the same if image mask is empty
			print('WARNING: EMPTY MASK at Frame ', i)
			i += 1
			continue
		j = i+1
		found = None
		while j < nframes:
			props = _frame_props(mask_arr, j)
			if len(props) >= 1:
				found = find_correct_centroid(props)
				break
			j += 1
		if found is None:
			print('ERROR first frame has no centroid!')
			return None
		# Leading empty frames borrow this point. Resume after it so they are not appended again.
		print(f'WARNING: EMPTY MASK frame {i} to frame {j}, using centroid from frame {j}...')
		centroid_list.extend([found] * (j - i + 1))
		i = j + 1

	if filter:
		if verbose:
			print('Applying savgol filter...')
		if len(centroid_list) < savgol_window:
			print('ERROR: Cannot apply savgol filter! List smaller than window')
		else:
			centroid_list = savgol_filter(centroid_list, savgol_window, savgol_poly, axis=0)

	if verbose:
		print('Sample centroid coord and vel:', centroid_list[0])
		print('Done!')
	return centroid_list

def find_vertex(props):
	num_regions = len(props)
	area_list = []
	for i in range(num_regions):
		prop = props[i]
		area_list.append(prop.area)
	index = np.argmax(area_list)
	coords = props[index].coords
	top_idx = np.argmin(coords[:,0])
	return coords[top_idx]

def calc_vertices(mask_arr, nframes, filter=True, savgol_window=10, savgol_poly=4, verbose=False):
	if verbose:
		print('Calculating vertices...')
	vertex_list = []
	i = 0
	while i < nframes:
		props = _frame_props(mask_arr, i)
		if len(props) >= 1:
			vertex_list.append(find_vertex(props))
			i += 1
			continue
		if len(vertex_list) > 0:
			vertex_list.append(vertex_list[i-1]) #copy the same if image mask is empty
			print('WARNING: EMPTY MASK at Frame ', i)
			i += 1
			continue
		j = i+1
		found = None
		while j < nframes:
			props = _frame_props(mask_arr, j)
			if len(props) >= 1:
				found = find_vertex(props)
				break
			j += 1
		if found is None:
			print('ERROR first frame has no vertex!')
			return None
		print(f'WARNING: EMPTY MASK frame {i} to frame {j}, using vertex from frame {j}...')
		vertex_list.extend([found] * (j - i + 1))
		i = j + 1

	if filter:
		if verbose:
			print('Applying savgol filter...')
		if len(vertex_list) < savgol_window:
			print('ERROR: Cannot apply savgol filter! List smaller than window')
		else:
			vertex_list = savgol_filter(vertex_list, savgol_window, savgol_poly, axis=0)

	if verbose:
		print('Sample vertex coord and vel:', vertex_list[0])
		print('Done!')
	return vertex_list

#defines a radial outward grid so inward motion is negative magnitude
def radial_vecgrid(H, W, centroid_list, nframes, verbose=True):
	vec_list = []
	if verbose:
		print('Calculating radial unit vector grid...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		center = centroid_list[i]
		center_H = center[0]
		center_W = center[1]
		H_arr = np.full((H, W), center_H)
		W_arr = np.full((H,W), center_W)
		end_arr = np.transpose(np.asarray([H_arr, W_arr]), (1, 2, 0))
		pos_H = np.arange(0, H, 1)
		pos_W = np.arange(0, W, 1)
		pos_arr_H, pos_arr_W = np.meshgrid(pos_H, pos_W,)
		pos_arr = np.transpose(np.asarray([pos_arr_H, pos_arr_W]), (2, 1, 0))
		vec_arr = end_arr - pos_arr 
		norm = np.linalg.norm(vec_arr, axis=2)
		norm2 = np.transpose(np.asarray([norm,norm]), (1,2,0))
		unitvec = np.nan_to_num(vec_arr/norm2, nan=0) #there is a division by 0 at position (center_x, center_y)
		vec_list.append(unitvec[..., ::-1])
	return np.stack(vec_list)

def unit_vecgrid(H, W, vertex_list, centroid_list, nframes, verbose=True):
	vec_list = []
	if verbose:
		print('Calculating basally directed unit vector grid...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		apex_unitvec = -1*(vertex_list[i] - centroid_list[i])/np.linalg.norm(vertex_list[i] - centroid_list[i])
		apex_unitvec = [apex_unitvec[1], apex_unitvec[0]] #swap x,y since they are H,W
		vec_list.append(np.tile(apex_unitvec, [H, W, 1]))
	return np.stack(vec_list)

def calc_proj_mag(OF_arr, unitvec_arr): #must be (N, H, W, 2)
	mag_proj_arr = np.sum(OF_arr*unitvec_arr, axis=3)
	return mag_proj_arr

def calculate_comp_magnitude(OF_arr, centroid_list, verbose=False): #(N, H, W, 2)
	nframes = len(centroid_list)
	OF_arr = OF_arr[:nframes,...] #truncate to the correct number of frames
	H = OF_arr.shape[1] #600
	W = OF_arr.shape[2] #800
	unitvec_arr = radial_vecgrid(H, W, centroid_list, nframes, verbose=verbose)
	ortho_unitvec_arr = np.stack([-1*unitvec_arr[:,:,:,1], unitvec_arr[:,:,:,0]], axis=-1)
	if verbose:
		print('Shape of unit vector grid:', unitvec_arr.shape)
		print("calculating OF magnitude of projections onto unit vectors...")
	rad_arr = calc_proj_mag(OF_arr, unitvec_arr)
	long_arr = calc_proj_mag(OF_arr, ortho_unitvec_arr)
	return (rad_arr, long_arr)

def calculate_apex_comp_magnitude(OF_arr, vertex_list, centroid_list, verbose=False): #(N, H, W, 2)
	nframes = len(centroid_list)
	OF_arr = OF_arr[:nframes,...] #truncate to the correct number of frames
	H = OF_arr.shape[1] #600
	W = OF_arr.shape[2] #800
	unitvec_arr = unit_vecgrid(H, W, vertex_list, centroid_list, nframes, verbose=verbose)
	ortho_unitvec_arr = np.stack([-1*unitvec_arr[:,:,:,1], unitvec_arr[:,:,:,0]], axis=-1)
	if verbose:
		print('Shape of unit vector grid:', unitvec_arr.shape)
		print("calculating OF magnitude of projections onto unit vectors...")
	long_arr = calc_proj_mag(OF_arr, unitvec_arr)
	rad_arr = calc_proj_mag(OF_arr, ortho_unitvec_arr)
	return (rad_arr, long_arr)

def calc_3dhist_data(mag_arr_flat_list, nframes, perc_hi=99, nbins=1000, verbose=False):
	mag_max = np.max([np.max(i) for i in mag_arr_flat_list])
	mag_min = np.min([np.min(i) for i in mag_arr_flat_list])

	mag_edges = []
	perc_hi_list = []
	mag_freq_list = []

	if verbose:
		print('Calculating 3d histogram data...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		flat = mag_arr_flat_list[i]
		if len(flat) == 0:
			print(f'ERROR len(flat_nonzero) is 0 for frame {i}')
			perc_hi_list.append(perc_hi_list[-1])
			mag_freq_list.append(mag_freq_list[-1])
		else:
			perc_hi_list.append(np.percentile(flat, perc_hi))
			freq, mag_edges = np.histogram(flat, bins=nbins, range=(mag_min, mag_max))
			mag_freq_list.append(freq+1) #prevent frequency of 0 for lognorm

	hi_arr = np.asarray(perc_hi_list)
	mag_freq_arr = np.stack(mag_freq_list)
	return mag_freq_arr, mag_edges[:-1], hi_arr

def calc_3d_hist_data_ventricle(mag_arr, nframes, vertex_list, perc_hi=99, nbins=1000, verbose=False):
	tot_arr_list = []
	base_arr_list = []
	mid_arr_list = []
	apex_arr_list = []
	if verbose:
		print('Separating regional optical flow magnitudes...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		frame = mag_arr[i,...]
		vertex = vertex_list[i]
		#data = [(val, math.dist(idx, vertex)) for idx, val in np.ndenumerate(frame) if val != 0]
		data = vectorized_distance(frame, vertex)
		df = pl.DataFrame(data, schema=['mag', 'distance'], orient='row')
		max_dist = 0
		if len(df['distance'].to_list()) != 0:
			max_dist = df.select(pl.col('distance').max()).item()
		apex_df = df.filter(pl.col('distance').is_between(0, max_dist/3.0))
		mid_df = df.filter(pl.col('distance').is_between(max_dist/3.0, 2*max_dist/3.0))
		base_df = df.filter(pl.col('distance').is_between(2*max_dist/3.0, max_dist))

		if len(df['mag'].to_list()) == 0:
			print(f'ERROR no pixels in frame {i}')
			tot_arr_list.append([0]*5)
		else:
			tot_arr_list.append(df['mag'].to_list())
		if len(apex_df['mag'].to_list()) == 0:
			print(f'ERROR no apex pixels in frame {i}')
			apex_arr_list.append([0]*5)
		else:
			apex_arr_list.append(apex_df['mag'].to_list())
		if len(mid_df['mag'].to_list()) == 0:
			print(f'ERROR no mid pixels in frame {i}')
			mid_arr_list.append([0]*5)
		else:
			mid_arr_list.append(mid_df['mag'].to_list())
		if len(base_df['mag'].to_list()) == 0:
			print(f'ERROR no base pixels in frame {i}')
			base_arr_list.append([0]*5)
		else:
			base_arr_list.append(base_df['mag'].to_list())

	tot_result = calc_3dhist_data(tot_arr_list, nframes, perc_hi=perc_hi, nbins=nbins)
	base_result = calc_3dhist_data(base_arr_list, nframes, perc_hi=perc_hi, nbins=nbins)
	mid_result = calc_3dhist_data(mid_arr_list, nframes, perc_hi=perc_hi, nbins=nbins)
	apex_result = calc_3dhist_data(apex_arr_list, nframes, perc_hi=perc_hi, nbins=nbins)

	return {'global':tot_result, 'base':base_result, 'mid':mid_result, 'apex':apex_result}

def calc_3d_hist_data_atria(mag_arr, nframes, perc_hi=99, nbins=1000, verbose=False):
	mag_max = np.max(mag_arr)
	mag_min = np.min(mag_arr)
	mag_edges = []
	perc_hi_list = []
	mag_freq_list = []
	if verbose:
		print('Calculating 3d histogram data...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		mag_frame = mag_arr[i,:,:]
		flat = np.ravel(mag_frame)
		flat_nonzero = flat[flat != 0]
		if len(flat_nonzero) == 0:
			print(f'ERROR len(flat_nonzero) is 0 for frame {i}')
			flat_nonzero = [0]*5 #zeros as filler

		perc_hi_list.append(np.percentile(flat_nonzero, perc_hi))
		freq, mag_edges = np.histogram(flat_nonzero, bins=nbins, range=(mag_min, mag_max))
		mag_freq_list.append(freq+1) #prevent frequency of 0 for lognorm

	hi_arr = np.asarray(perc_hi_list)
	mag_freq_arr = np.stack(mag_freq_list)
	return mag_freq_arr, mag_edges[:-1], hi_arr

def calculate_3dhist(ds, param, label, ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
										 nbins=1000, perc_hi=99, verbose=False): #assumes already converted
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return
	if not ds._validate_label(label):
		print(f'ERROR {label} not a valid key. Choose from {ds.accepted_labels}')
		return
	arr = ds.get_masked_arr(param, label) #retrieve masked array of parameter
	mag_list = []
	for i in range(ds.nframes):
		flow = np.squeeze(arr[i,:,:,:])
		mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
		mag_list.append(mag)
	mag_arr = np.stack(mag_list)
	inner_masks = ds.get_mask(label + '_inner')

	if label == 'rv' or label == 'lv':
		vertex_list = calc_vertices(inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	 savgol_poly=ref_savgol_poly, verbose=verbose)
		if verbose:
			print('Calculating total global and regional 3d histogram...')
		result_dict = calc_3d_hist_data_ventricle(mag_arr, ds.nframes, vertex_list, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		return result_dict
	elif label == 'ra' or label == 'la':
		result = calc_3d_hist_data_atria(mag_arr, ds.nframes, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		return result
	else:
		print(f'ERROR label must be [ra, rv, la, lv], got {label}')
		return

def total_plotter(ds, param, label, mag, mag_edges, save_path, segment='global', waveform_data=None, sampling_rate=None, 
	show_sysdia=False, cc_method='metadata', cc_smooth_fraction=0.2, cc_pad_len=20, rr_sys_ratio=0.45, 
	show_img=False, recalculate=False, verbose=False):
	if np.any(waveform_data == None):
		waveform_exists = False
	else:
		waveform_exists = True

	if waveform_exists and sampling_rate==None:
		print('ERROR, must specify sampling rate if waveform data is provided!')
		return

	if show_sysdia:
		if not ds.CARDIACCYCLE_CALCULATED or recalculate:
			if cc_method == 'metadata':
				sysdia_frames_by_RTime(ds, recalculate=recalculate, verbose=verbose, rr_sys_ratio=rr_sys_ratio)
			elif cc_method == 'ecg_lazy':
				sysdia_frames_by_ecg_lazy(ds, waveform_data, sampling_rate=sampling_rate, smooth_fraction=cc_smooth_fraction, pad_len=cc_pad_len, recalculate=recalculate,
																	verbose=verbose, rr_sys_ratio=rr_sys_ratio)
			else:
				print(f'ERROR! cc_method must be [ecg_lazy, metadata] not {cc_method}')
				return

		true_dia = ds.dia_frames
		true_sys = ds.sys_frames

	mag_norm = LogNorm(vmin=np.min(mag), vmax=np.max(mag))

	if waveform_exists and show_sysdia:
		if 'ecg' in cc_method:
			waveform_data = fix_ecg(waveform_data, sampling_rate=sampling_rate)
		fig, (ax1, ax_t) = plt.subplots(nrows=2,ncols=1, sharex=True, sharey=False, figsize=(8,5), layout='constrained',
																 gridspec_kw={'height_ratios': [4, 1]})
		wave_times = np.arange(waveform_data.size)*(1000/sampling_rate)
		ax_t.plot(wave_times, waveform_data)
		x = np.arange(ds.nframes)*(1000/ds.frame_rate)
		if len(true_sys) > 0:
			counter = 0
			for start, stop in true_sys:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5, label='Systole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5)
				counter += 1

		if len(true_dia) > 0:
			counter = 0
			for start, stop in true_dia:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25, label='Diastole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25)
				counter += 1
		ax_t.legend(loc='lower right')
	elif show_sysdia and not waveform_exists:
		fig, (ax1, ax_t) = plt.subplots(nrows=2,ncols=1, sharex=True, sharey=False, figsize=(8,5), layout='constrained',
																 gridspec_kw={'height_ratios': [4, 0.5]})
		x = np.arange(ds.nframes)*(1000/ds.frame_rate)
		if len(true_sys) > 0:
			counter = 0
			for start, stop in true_sys:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5, label='Systole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5)
				counter += 1

		if len(true_dia) > 0:
			counter = 0
			for start, stop in true_dia:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25, label='Diastole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25)
				counter += 1
		ax_t.legend(loc='lower right')
	else:
		fig, ax1 = plt.subplots(nrows=1,ncols=1, figsize=(8,6))
	xgrid = np.arange(ds.nframes)*(1000/ds.frame_rate)
	ygrid_mag = mag_edges
	plt1 = ax1.pcolormesh(xgrid, ygrid_mag, mag.T, norm=mag_norm, cmap='hot')
	ax1.set_ylabel(param.capitalize() + ' (' + ds._param_unit(param) + ')')
	ax1.set_title('Magnitude of ' + segment.capitalize() + ' ' + label.upper() + ' ' + param.capitalize() + ' vs Time (ms)')
	ax_t.set_xlabel('Time (ms)')
	fig.colorbar(plt1, ax=ax1, label='log(freq)')
	fig.savefig(save_path)
	if not show_img:
		plt.close(fig)
	else:
		plt.show()

def plot_heatmap(ds, param, label, save_dir, nbins=1000,
								 verbose=False, waveform_data=None, sampling_rate=None,
								 ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
								 show_sysdia=False, cc_method='metadata',
								 cc_smooth_fraction=0.2, cc_pad_len=20, rr_sys_ratio=0.45,
								 show_img=False, recalculate=True):
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return
	if not ds._validate_label(label):
		print(f'ERROR {label} not a valid key. Choose from {ds.accepted_labels}')
		return

	safe_makedir(save_dir)
	if label == 'ra' or label == 'la': 
		if show_sysdia:
			global_save_name = ds.filename + '_global_' + label + '_' + param + '_' + cc_method +'_total_3dhist.png'
		else:
			global_save_name = ds.filename + '_global_' + label + '_' + param +'_total_3dhist.png'
		global_save_path = os.path.join(save_dir, global_save_name)
		if os.path.exists(global_save_path) and not recalculate:
			print(f'{global_save_path} already exists, skipping!')
			return
	elif label == 'rv' or label == 'lv':
		if show_sysdia:
			global_save_name = ds.filename + '_global_' + label + '_' + param + '_' + cc_method +'_total_3dhist.png'
			base_save_name = ds.filename + '_base_' + label + '_' + param + '_' + cc_method +'_total_3dhist.png'
			mid_save_name = ds.filename + '_mid_' + label + '_' + param + '_' + cc_method +'_total_3dhist.png'
			apex_save_name = ds.filename + '_apex_' + label + '_' + param + '_' + cc_method +'_total_3dhist.png'
		else:
			global_save_name = ds.filename + '_global_' + label + '_' + param +'_total_3dhist.png'
			base_save_name = ds.filename + '_base_' + label + '_' + param +'_total_3dhist.png'
			mid_save_name = ds.filename + '_mid_' + label + '_' + param +'_total_3dhist.png'
			apex_save_name = ds.filename + '_apex_' + label + '_' + param +'_total_3dhist.png'
		global_save_path = os.path.join(save_dir, global_save_name)
		base_save_path = os.path.join(save_dir, base_save_name)
		mid_save_path = os.path.join(save_dir, mid_save_name)
		apex_save_path = os.path.join(save_dir, apex_save_name)
		if os.path.exists(global_save_path) and not recalculate:
			if os.path.exists(base_save_path):
				if os.path.exists(mid_save_path):
					if os.path.exists(apex_save_path):
						print(f'{global_save_path} already exists, skipping!')
						return
	else:
		print(f'ERROR label must be [rv, ra, lv, la], got {label}')
		return

	result = calculate_3dhist(ds, param, label, ref_filter_flag=ref_filter_flag, ref_savgol_window=ref_savgol_window,
														ref_savgol_poly=ref_savgol_poly, nbins=nbins, perc_hi=99, verbose=verbose)

	if label == 'ra' or label == 'la':
		mag, mag_edges, _ = result
		total_plotter(ds, param, label, mag, mag_edges, global_save_path, segment='global', waveform_data=waveform_data,
									sampling_rate=sampling_rate, show_sysdia=show_sysdia, cc_method=cc_method,
								 cc_smooth_fraction=cc_smooth_fraction, cc_pad_len=cc_pad_len, rr_sys_ratio=rr_sys_ratio,
								 show_img=show_img, recalculate=recalculate, verbose=verbose)
		return
	elif label == 'rv' or label == 'lv':
		segment_list = ['global', 'base', 'mid', 'apex']
		save_path_list = [global_save_path, base_save_path, mid_save_path, apex_save_path]
		for i in range(len(segment_list)):
			mag, mag_edges, _ = result[segment_list[i]]
			total_plotter(ds, param, label, mag, mag_edges, save_path_list[i], segment=segment_list[i], waveform_data=waveform_data,
									sampling_rate=sampling_rate, show_sysdia=show_sysdia, cc_method=cc_method,
								 cc_smooth_fraction=cc_smooth_fraction, cc_pad_len=cc_pad_len, rr_sys_ratio=rr_sys_ratio,
								 show_img=show_img, recalculate=recalculate, verbose=verbose)
		return
	else:
		print(f'ERROR! cc_method must be [area, angle, ecg, metadata, arterial] not {cc_method}')
		return

#RADIAL LONGITUDINAL PLOTS
def calc_bidirectional_hist(mag_arr_flat_list, nframes, perc_lo=1, perc_hi=99, nbins=1000, verbose=False):
	mag_max = np.max([np.max(i) for i in mag_arr_flat_list])
	mag_min = np.min([np.min(i) for i in mag_arr_flat_list])

	mag_edges = []
	perc_hi_list = []
	perc_low_list = []
	mag_freq_list = []

	if verbose:
		print('Calculating 3d histogram data...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		flat = mag_arr_flat_list[i]
		if len(flat) == 0:
			print(f'ERROR len(flat_nonzero) is 0 for frame {i}')
			flat = [0]*5

		perc_hi_list.append(np.percentile(flat, perc_hi))
		perc_low_list.append(np.percentile(flat, perc_lo))
		freq, mag_edges = np.histogram(flat, bins=nbins, range=(mag_min, mag_max))
		mag_freq_list.append(freq+1) #prevent frequency of 0 for lognorm

	hi_arr = np.asarray(perc_hi_list)
	low_arr = np.asarray(perc_low_list)
	mag_freq_arr = np.stack(mag_freq_list)
	return mag_freq_arr, mag_edges[:-1], hi_arr, low_arr

def calc_bidirectional_hist_ventricle(mag_arr, nframes, vertex_list, perc_lo=1, perc_hi=99, nbins=1000, verbose=False):
	tot_arr_list = []
	base_arr_list = []
	mid_arr_list = []
	apex_arr_list = []
	if verbose:
		print('Separating regional optical flow vectors...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		frame = mag_arr[i,...]
		vertex = vertex_list[i]
		data = vectorized_distance(frame, vertex)
		df = pl.DataFrame(data, schema=['mag', 'distance'], orient='row')
		max_dist = 0
		if len(df['distance'].to_list()) != 0:
			max_dist = df.select(pl.col('distance').max()).item()
		apex_df = df.filter(pl.col('distance').is_between(0, max_dist/3.0))
		mid_df = df.filter(pl.col('distance').is_between(max_dist/3.0, 2*max_dist/3.0))
		base_df = df.filter(pl.col('distance').is_between(2*max_dist/3.0, max_dist))

		if len(df['mag'].to_list()) == 0:
			print(f'ERROR no pixels in frame {i}')
			tot_arr_list.append([0]*5)
		else:
			tot_arr_list.append(df['mag'].to_list())
		if len(apex_df['mag'].to_list()) == 0:
			print(f'ERROR no apex pixels in frame {i}')
			apex_arr_list.append([0]*5)
		else:
			apex_arr_list.append(apex_df['mag'].to_list())
		if len(mid_df['mag'].to_list()) == 0:
			print(f'ERROR no mid pixels in frame {i}')
			mid_arr_list.append([0]*5)
		else:
			mid_arr_list.append(mid_df['mag'].to_list())
		if len(base_df['mag'].to_list()) == 0:
			print(f'ERROR no base pixels in frame {i}')
			base_arr_list.append([0]*5)
		else:
			base_arr_list.append(base_df['mag'].to_list())

	tot_result = calc_bidirectional_hist(tot_arr_list, nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins)
	base_result = calc_bidirectional_hist(base_arr_list, nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins)
	mid_result = calc_bidirectional_hist(mid_arr_list, nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins)
	apex_result = calc_bidirectional_hist(apex_arr_list, nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins)

	return {'global':tot_result, 'base':base_result, 'mid':mid_result, 'apex':apex_result}

def calc_bidirectional_hist_atria(mag_arr, nframes, perc_lo=1, perc_hi=99, nbins=1000, verbose=False, flip=False):
	if flip == True:
		mag_arr *= -1
	mag_max = np.max(mag_arr)
	mag_min = np.min(mag_arr)
	mag_edges = []
	perc_hi_list = []
	perc_low_list = []
	mag_freq_list = []
	if verbose:
		print('Calculating 3d histogram data...')
	for i in tqdm(range(nframes), disable=(not verbose)):
		mag_frame = mag_arr[i,:,:]
		flat = np.ravel(mag_frame)
		flat_nonzero = flat[flat != 0]
		if len(flat_nonzero) == 0:
			print(f'ERROR len(flat_nonzero) is 0 for frame {i}')
			flat_nonzero = [0]*5 #zeros as filler
		perc_hi_list.append(np.percentile(flat_nonzero, perc_hi))
		perc_low_list.append(np.percentile(flat_nonzero, perc_lo))
		freq, mag_edges = np.histogram(flat_nonzero, bins=nbins, range=(mag_min, mag_max))
		mag_freq_list.append(freq+1) #prevent frequency of 0 for lognorm

	hi_arr = np.asarray(perc_hi_list)
	low_arr = np.asarray(perc_low_list)
	mag_freq_arr = np.stack(mag_freq_list)
	return mag_freq_arr, mag_edges[:-1], hi_arr, low_arr

#ref_filter_flag is for savgol filtering for centroid and vertex calculations
def calculate_3dhist_radlong(ds, param, label, nbins=1000, perc_lo=1, perc_hi=99,
												ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
												verbose=False):
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return

	param_arr = ds.get_masked_arr(param, label)

	if label == 'rv' or label == 'lv':
		inner_masks = ds.get_mask(label + '_inner')
		centroid_list = calc_centroids(inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		vertex_list = calc_vertices(inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	 savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, vertex_list, centroid_list, verbose=verbose)
		if verbose:
			print('Calculating radial global and regional 3d histogram...')
		rad_result_dict = calc_bidirectional_hist_ventricle(rad_arr, ds.nframes, vertex_list, perc_lo=perc_lo,
																												perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		if verbose:
			print('Calculating long global and regional 3d histogram...')
		long_result_dict = calc_bidirectional_hist_ventricle(long_arr, ds.nframes, vertex_list, perc_lo=perc_lo,
																												perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		data_dict = {}
		data_dict['radial'] = rad_result_dict
		data_dict['longitudinal'] = long_result_dict
		return data_dict
	elif label == 'ra':
		ra_inner_masks = ds.get_mask('ra_inner')
		rv_inner_masks = ds.get_mask('rv_inner')
		ra_centroid_list = calc_centroids(ra_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rv_centroid_list = calc_centroids(rv_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, rv_centroid_list, ra_centroid_list, verbose=verbose)
		rad_result = calc_bidirectional_hist_atria(rad_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose, flip=True) #flip magnitude so lateral/rightward motion is negative
		long_result = calc_bidirectional_hist_atria(long_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		data_dict = {}
		data_dict['radial'] = rad_result
		data_dict['longitudinal'] = long_result
		return data_dict
	elif label == 'la':
		la_inner_masks = ds.get_mask('la_inner')
		lv_inner_masks = ds.get_mask('lv_inner')
		la_centroid_list = calc_centroids(la_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		lv_centroid_list = calc_centroids(lv_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, lv_centroid_list, la_centroid_list, verbose=verbose)
		rad_result = calc_bidirectional_hist_atria(rad_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose, flip=True) 
		long_result = calc_bidirectional_hist_atria(long_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		data_dict = {}
		data_dict['radial'] = rad_result 
		data_dict['longitudinal'] = long_result
		return data_dict
	else:
		print(f'ERROR label must be [ra, rv, la, lv], got {label}')
		return

def radlong_plotter(ds, rad_mag_freq_arr, long_mag_freq_arr, rad_mag_edges, long_mag_edges,
										save_path, param, label, true_sys, true_dia,
										segment='global', show_img=False, verbose=False,
										invert_rad_yaxis=False, invert_long_yaxis=False,
												 waveform_data=None, sampling_rate=None,
												 show_sysdia=False, cc_method='metadata'):

	rad_norm = LogNorm(vmin=np.min(rad_mag_freq_arr), vmax=np.max(rad_mag_freq_arr))
	long_norm = LogNorm(vmin=np.min(long_mag_freq_arr), vmax=np.max(long_mag_freq_arr))

	if np.any(waveform_data == None):
		waveform_exists = False
	else:
		waveform_exists = True
	if waveform_exists and sampling_rate==None:
		print('ERROR, must specify sampling rate if waveform data is provided!')
		return

	if waveform_exists and show_sysdia:
		if 'ecg' in cc_method:
			waveform_data = fix_ecg(waveform_data, sampling_rate=sampling_rate)
		fig, (ax1, ax2, ax_t) = plt.subplots(nrows=3,ncols=1, sharex=True, sharey=False, figsize=(8,9), layout='constrained',
																 gridspec_kw={'height_ratios': [4, 4, 1]})
		wave_times = np.arange(waveform_data.size)*(1000/sampling_rate)
		ax_t.plot(wave_times, waveform_data)
		x = np.arange(ds.nframes)*(1000/ds.frame_rate)
		if len(true_sys) > 0:
			counter = 0
			for start, stop in true_sys:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5, label='Systole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5)
				counter += 1

		if len(true_dia) > 0:
			counter = 0
			for start, stop in true_dia:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25, label='Diastole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25)
				counter += 1
		ax_t.legend(loc='lower right')
		ax_t.set_xlabel('Time (ms)')
	elif show_sysdia and not waveform_exists:
		fig, (ax1, ax2, ax_t) = plt.subplots(nrows=3,ncols=1, sharex=True, sharey=False, figsize=(8,9), layout='constrained',
																 gridspec_kw={'height_ratios': [4, 4, 0.5]})
		x = np.arange(ds.nframes)*(1000/ds.frame_rate)
		if len(true_sys) > 0:
			counter = 0
			for start, stop in true_sys:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5, label='Systole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.5)
				counter += 1

		if len(true_dia) > 0:
			counter = 0
			for start, stop in true_dia:
				if stop >= ds.nframes:
					stop = ds.nframes - 1 #sanity check
				if counter == 0:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25, label='Diastole')
				else:
					ax_t.axvspan(x[start], x[stop], facecolor='0.8', alpha=0.25)
				counter += 1
		ax_t.legend(loc='lower right')
		ax_t.set_xlabel('Time (ms)')
	else:
		fig, (ax1, ax2) = plt.subplots(nrows=2,ncols=1, sharex=True, sharey=False, figsize=(8,6))
		ax2.set_xlabel('Time (ms)')
	xgrid = np.arange(ds.nframes)*(1000/ds.frame_rate)
	ygrid_rad = rad_mag_edges
	ygrid_long = long_mag_edges
	plt1 = ax1.pcolormesh(xgrid, ygrid_rad, rad_mag_freq_arr.T, norm=rad_norm, cmap='hot')
	ax1.set_ylabel(param.capitalize() + ' (' + ds._param_unit(param) + ')')
	ax1.set_title('Radial ' + segment.capitalize() + ' ' + label.upper() + ' ' + param.capitalize() + ' vs Time (ms)')
	plt2 = ax2.pcolormesh(xgrid, ygrid_long, long_mag_freq_arr.T, norm=long_norm, cmap='hot')
	ax2.set_ylabel(param.capitalize() + ' (' + ds._param_unit(param) + ')')
	ax2.set_title('Longitudinal ' + segment.capitalize() + ' ' + label.upper() + ' ' + param.capitalize() + ' vs Time (ms)')
	if invert_rad_yaxis:
		ax1.invert_yaxis()
	if invert_long_yaxis:
		ax2.invert_yaxis()
	fig.colorbar(plt1, ax=ax1, label='log(freq)')
	fig.colorbar(plt2, ax=ax2, label='log(freq)')
	fig.savefig(save_path)
	if not show_img:
		plt.close(fig)
	else:
		plt.show()

def plot_radlong_heatmap(ds, param, label, save_dir, nbins=1000,
												 ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
												 show_img=False, recalculate=True, verbose=False, invert_rad_yaxis=False, invert_long_yaxis=False,
												 waveform_data=None, sampling_rate=None,
												 show_sysdia=False, cc_method='metadata', cc_smooth_fraction=0.2,
												 cc_pad_len=20, rr_sys_ratio=0.45):
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return

	safe_makedir(save_dir)
	if label == 'ra' or label == 'la': #flip sign to be consistent with convention negative=contraction
		if show_sysdia:
			global_save_name = ds.filename + '_global_' + label + '_' + param + '_' + cc_method +'_radlong_3dhist.png'
		else:
			global_save_name = ds.filename + '_global_' + label + '_' + param +'_radlong_3dhist.png'
		global_save_path = os.path.join(save_dir, global_save_name)
		if os.path.exists(global_save_path) and not recalculate:
			print(f'{global_save_path} already exists, skipping!')
			return
	elif label == 'rv' or label == 'lv':
		if show_sysdia:
			global_save_name = ds.filename + '_global_' + label + '_' + param + '_' + cc_method +'_radlong_3dhist.png'
			base_save_name = ds.filename + '_base_' + label + '_' + param + '_' + cc_method +'_radlong_3dhist.png'
			mid_save_name = ds.filename + '_mid_' + label + '_' + param + '_' + cc_method +'_radlong_3dhist.png'
			apex_save_name = ds.filename + '_apex_' + label + '_' + param + '_' + cc_method +'_radlong_3dhist.png'
		else:
			global_save_name = ds.filename + '_global_' + label + '_' + param +'_radlong_3dhist.png'
			base_save_name = ds.filename + '_base_' + label + '_' + param +'_radlong_3dhist.png'
			mid_save_name = ds.filename + '_mid_' + label + '_' + param +'_radlong_3dhist.png'
			apex_save_name = ds.filename + '_apex_' + label + '_' + param +'_radlong_3dhist.png'
		global_save_path = os.path.join(save_dir, global_save_name)
		base_save_path = os.path.join(save_dir, base_save_name)
		mid_save_path = os.path.join(save_dir, mid_save_name)
		apex_save_path = os.path.join(save_dir, apex_save_name)
		if os.path.exists(global_save_path) and not recalculate:
			if os.path.exists(base_save_path):
				if os.path.exists(mid_save_path):
					if os.path.exists(apex_save_path):
						print(f'{global_save_path} already exists, skipping!')
						return
	else:
		print(f'ERROR label must be [rv, ra, lv, la], got {label}')
		return

	if show_sysdia:
		if not ds.CARDIACCYCLE_CALCULATED or recalculate:
			if cc_method == 'metadata':
				sysdia_frames_by_RTime(ds, recalculate=recalculate, verbose=verbose, rr_sys_ratio=rr_sys_ratio)
			elif cc_method == 'ecg_lazy':
				sysdia_frames_by_ecg_lazy(ds, waveform_data, sampling_rate=sampling_rate, smooth_fraction=cc_smooth_fraction,
																	pad_len=cc_pad_len, recalculate=recalculate,
																	verbose=verbose, rr_sys_ratio=rr_sys_ratio)
			else:
				print(f'ERROR! cc_method must be [ecg_lazy, metadata] not {cc_method}')
				return

	true_dia = ds.dia_frames
	true_sys = ds.sys_frames
	data_dict = calculate_3dhist_radlong(ds, param, label, nbins=nbins, perc_lo=1, perc_hi=99,
												ref_filter_flag=ref_filter_flag, ref_savgol_window=ref_savgol_window, ref_savgol_poly=ref_savgol_poly,
												verbose=verbose)

	if label == 'ra' or label == 'la': 
		rad_mag_freq_arr, rad_mag_edges, _, _ = data_dict['radial']
		long_mag_freq_arr, long_mag_edges, _, _ = data_dict['longitudinal']
		radlong_plotter(ds, rad_mag_freq_arr, long_mag_freq_arr, rad_mag_edges, long_mag_edges, global_save_path,
										param, label, true_sys, true_dia,
										segment='global', show_img=show_img, verbose=verbose, invert_rad_yaxis=invert_rad_yaxis,
										invert_long_yaxis=invert_long_yaxis, waveform_data=waveform_data,
										sampling_rate=sampling_rate, show_sysdia=show_sysdia, cc_method=cc_method)
		return
	elif label == 'rv' or label == 'lv':
		segment_list = ['global', 'base', 'mid', 'apex']
		save_path_list = [global_save_path, base_save_path, mid_save_path, apex_save_path]
		for i in range(len(segment_list)):
			rad_mag_freq_arr, rad_mag_edges, _, _ = data_dict['radial'][segment_list[i]]
			long_mag_freq_arr, long_mag_edges, _, _ = data_dict['longitudinal'][segment_list[i]]
			radlong_plotter(ds, rad_mag_freq_arr, long_mag_freq_arr, rad_mag_edges, long_mag_edges,
											save_path_list[i], param, label, true_sys, true_dia,
											segment=segment_list[i], show_img=show_img, verbose=verbose, invert_rad_yaxis=invert_rad_yaxis,
										invert_long_yaxis=invert_long_yaxis, waveform_data=waveform_data,
										sampling_rate=sampling_rate, show_sysdia=show_sysdia, cc_method=cc_method)
		return
	else:
		print(f'ERROR label must be [rv, ra, lv, la], got {label}')
		return

def visualize(ds, param, label, save_dir, resize_factor=0.25,
							speed_factor=0.5, alpha=0.5, verbose=False, recalculate=False):
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return
	if not ds._validate_label(label):
		print(f'ERROR {label} not a valid key. Choose from {ds.accepted_labels}')
		return

	safe_makedir(save_dir)
	save_name = ds.filename + '_' + label + '_' + param + '_overlay.mp4'
	save_path = os.path.join(save_dir, save_name)
	if os.path.exists(save_path) and not recalculate:
		if verbose:
			print(f'{save_path} already exists! Skipping!')
		return

	if verbose:
		print('Retrieving masked param arr and echo pixel arr...')
	param_arr = ds.get_masked_arr(param, label) #retrieve masked array of parameter
	pixel_arr = gray2rgb(ds.get_echo())
	pixel_list = np.split(pixel_arr, pixel_arr.shape[0], axis=0)
	param_mag = np.linalg.norm(param_arr, axis=3)
	mag_list = np.split(param_mag, param_mag.shape[0], axis=0) #(N, H, W, C)
	mag_list_sqz = [np.squeeze(mag_arr) for mag_arr in mag_list]
	param_minval = np.min(param_mag)
	param_maxval = np.max(param_mag)

	del param_mag
	del pixel_arr
	del mag_list
	gc.collect()

	norm = matplotlib.colors.Normalize(vmin=param_minval, vmax=param_maxval)
	mag_rgb_list = []
	if verbose:
		print("Converting to colormap...")

	alpha = 0.5
	beta = 1 - alpha
	final_frames = []
	for i in tqdm(range(ds.nframes), disable=(not verbose)):
		norm_mag_arr = norm(mag_list_sqz[i])
		mag_rgb = plt.cm.hot(norm_mag_arr)[:,:,0:3]

		#overlayed = cv2.addWeighted(img_as_ubyte(mag_rgb), alpha, img_as_ubyte(np.squeeze(pixel_list[i])), beta, 0)
		final_frames.append(overlay_resize_img(mag_rgb, pixel_list[i], resize_factor=resize_factor, alpha=alpha))

	iio.imwrite(save_path, final_frames, extension='.mp4', fps=np.floor(ds.frame_rate*speed_factor))

def overlay3_resize(dcm_arr, rad_arr, long_arr, nframes, resize_factor=0.25, alpha=0.5, verbose=False):
	dcm_arr = dcm_arr[0:nframes, ...]
	rad_arr = rad_arr[0:nframes, ...]
	long_arr = long_arr[0:nframes, ...]
	x1 = np.concatenate([dcm_arr, dcm_arr], axis=2)
	x2 = np.concatenate([rad_arr, long_arr], axis=2)
	if verbose:
		print('Shapes on concat:', rad_arr.shape, '->', x2.shape)

	final_frames = []
	for i in range(nframes):
		final_frames.append(overlay_resize_img(x1[i], x2[i], resize_factor=resize_factor, alpha=alpha))

	return np.asarray(final_frames)

def visualize_radlong(ds, param, label, save_dir, resize_factor=0.5, speed_factor=0.5, alpha=0.5, log=True, linthresh=2,
											verbose=False, show_points=False, ref_filter_flag=True,
											ref_savgol_window=10, ref_savgol_poly=4):
	if not ds._validate_param(param):
		print(f'ERROR! {param} is not a valid optical flow parameter, choose from {ds.accepted_params}')
		return
	if verbose:
		print('Retrieving masked param arr and echo pixel arr...')

	param_arr = ds.get_masked_arr(param, label)
	inner_masks = ds.get_mask(label + '_inner')
	pixel_arr = gray2rgb(ds.get_echo())
	centroid_list = calc_centroids(inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
	if label == 'rv' or label == 'lv':
		vertex_list = calc_vertices(inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	 savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, vertex_list, centroid_list, verbose=verbose)

		if show_points:
			if verbose:
				print('Annotating frames with centroid and vertex!')
			annoted_frames = []
			int_vertex_list = [[int(i[0]), int(i[1])] for i in vertex_list]
			for i in range(ds.nframes):
				frame = img_as_ubyte(np.squeeze(pixel_arr[i]))
				cv2.circle(frame, (int(centroid_list[i][1]), int(centroid_list[i][0])), radius=5, color=(0,255,0), thickness=-1)
				cv2.circle(frame, (int(vertex_list[i][1]), int(vertex_list[i][0])), radius=5, color=(0,255,0), thickness=-1)
				cv2.arrowedLine(frame, (int(centroid_list[i][1]), int(centroid_list[i][0])),
				 (int(vertex_list[i][1]), int(vertex_list[i][0])), (255,255,0), 3)
				annoted_frames.append(frame)
			pixel_arr = np.asarray(annoted_frames)
	elif label == 'ra':
		ra_inner_masks = ds.get_mask('ra_inner')
		rv_inner_masks = ds.get_mask('rv_inner')
		ra_centroid_list = calc_centroids(ra_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rv_centroid_list = calc_centroids(rv_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, rv_centroid_list, ra_centroid_list, verbose=verbose)
		if show_points:
			if verbose:
				print('Annotating frames with centroid!')
			annoted_frames = []
			for i in range(ds.nframes):
				frame = img_as_ubyte(np.squeeze(pixel_arr[i]))
				cv2.circle(frame, (int(centroid_list[i][1]), int(centroid_list[i][0])), radius=5, color=(0,255,0), thickness=-1)
				annoted_frames.append(frame)
			pixel_arr = np.asarray(annoted_frames)
	elif label == 'la':
		la_inner_masks = ds.get_mask('la_inner')
		lv_inner_masks = ds.get_mask('lv_inner')
		la_centroid_list = calc_centroids(la_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		lv_centroid_list = calc_centroids(lv_inner_masks, ds.nframes, filter=ref_filter_flag, savgol_window=ref_savgol_window,
																	savgol_poly=ref_savgol_poly, verbose=verbose)
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, lv_centroid_list, la_centroid_list, verbose=verbose)
		rad_arr *= -1 #flip so leftward motion (toward septum) is negative
		if show_points:
			if verbose:
				print('Annotating frames with centroid!')
			annoted_frames = []
			for i in range(ds.nframes):
				frame = img_as_ubyte(np.squeeze(pixel_arr[i]))
				cv2.circle(frame, (int(centroid_list[i][1]), int(centroid_list[i][0])), radius=5, color=(0,255,0), thickness=-1)
				annoted_frames.append(frame)
			pixel_arr = np.asarray(annoted_frames)
	else:
		print(f'ERROR label must be [ra, rv, la, lv], got {label}')
		return

	rad_list = np.split(rad_arr, rad_arr.shape[0])
	long_list = np.split(long_arr, long_arr.shape[0])
	rad_arr_sqz= [np.squeeze(rad_arr) for rad_arr in rad_list]
	long_arr_sqz = [np.squeeze(long_arr) for long_arr in long_list]
	rad_min = np.min(rad_arr)
	rad_max = np.max(rad_arr)
	long_min = np.min(long_arr)
	long_max = np.max(long_arr)

	if log:
		rad_norm_func = matplotlib.colors.SymLogNorm(linthresh=linthresh, vmin=rad_min, vmax=rad_max)
		long_norm_func = matplotlib.colors.SymLogNorm(linthresh=linthresh, vmin=long_min, vmax=long_max)
	else:
		rad_norm_func = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=rad_min, vmax=rad_max)
		long_norm_func = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=long_min, vmax=long_max)

	rad_norm_list = []
	long_norm_list = []
	if verbose:
		print('Converting to colormap...')
	for rad_frame,long_frame in zip(rad_arr_sqz, long_arr_sqz):
		rad_norm = rad_norm_func(rad_frame)
		long_norm = long_norm_func(long_frame)
		rad_rgb = plt.cm.bwr(rad_norm)
		long_rgb = plt.cm.BrBG(long_norm)
		rad_norm_list.append(rad_rgb[:,:,0:3])
		long_norm_list.append(long_rgb[:,:,0:3])

	rad_rgb_arr = np.stack(rad_norm_list)
	long_rgb_arr = np.stack(long_norm_list)
	del rad_norm_list
	del long_norm_list
	del rad_list
	del long_list
	del rad_arr
	del long_arr
	del rad_arr_sqz
	del long_arr_sqz
	del rad_norm_func
	del long_norm_func
	gc.collect()

	if verbose:
		print('Overlaying colormaps and greyscale imgs...')

	overlay_arr = overlay3_resize(pixel_arr, rad_rgb_arr, long_rgb_arr, ds.nframes, resize_factor=resize_factor, alpha=alpha, verbose=verbose)
	del pixel_arr
	del rad_rgb_arr
	del long_rgb_arr
	gc.collect()

	safe_makedir(save_dir)
	save_name = ds.filename + '_' + param + '_' + label + '_radlong_overlay.gif'
	save_path = os.path.join(save_dir, save_name)
	iio.imwrite(save_path, overlay_arr, extension='.gif', fps=np.floor(ds.frame_rate*speed_factor))

#CARDIAC CYCLES
#same gating as sysdia_frames_by_RTime, but drops intervals containing no frames instead of raising,
#and flags cycles whose R-R interval lies completely inside the video (needed for closed loops)
def cardiac_cycles_by_RTime(ds, rr_sys_ratio=0.333, verbose=False):
	if not ds.RTimePresent:
		print('ERROR no R Wave Time Vector metadata present for automatic cardiac cycle calculation!')
		return []
	r_times = np.atleast_1d(np.asarray(ds.RWaveTimes, dtype=np.float64))
	if r_times.size < 2:
		print('ERROR not enough R waves recorded to determine at least 1 cardiac cycle!')
		return []
	frame_times = np.arange(ds.nframes)*(1000/ds.frame_rate)

	def interval_frames(start, stop):
		idx = np.atleast_1d(np.squeeze(np.argwhere(np.logical_and(frame_times >= start, frame_times <= stop))))
		if idx.size == 0:
			return None
		return [int(idx[0]), int(idx[-1])]

	cycles = []
	for i in range(r_times.size-1):
		r1 = r_times[i]
		r2 = r_times[i+1]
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

#PERCENTILE CURVES (velocity only, reference points computed once per label)
def compute_reference_points(ds, label, ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4, verbose=False):
	kwargs = dict(filter=ref_filter_flag, savgol_window=ref_savgol_window, savgol_poly=ref_savgol_poly, verbose=verbose)
	if label == 'rv' or label == 'lv':
		inner_masks = ds.get_mask(label + '_inner')
		return {'centroid': calc_centroids(inner_masks, ds.nframes, **kwargs),
						'vertex': calc_vertices(inner_masks, ds.nframes, **kwargs)}
	elif label == 'ra' or label == 'la':
		ref_label = 'rv' if label == 'ra' else 'lv'
		return {'centroid': calc_centroids(ds.get_mask(label + '_inner'), ds.nframes, **kwargs),
						'ref_centroid': calc_centroids(ds.get_mask(ref_label + '_inner'), ds.nframes, **kwargs)}
	else:
		raise ValueError(f'label must be [ra, rv, la, lv], got {label}')

#returns {segment: {'tot': p99, 'rad': (p99, p1), 'long': (p99, p1), 'hist': {comp: (freq, edges)}}}
#of raw (unsmoothed) percentile curves and the per-frame histograms used for heatmaps
def compute_percentile_curves(ds, label, refs, perc_lo=1, perc_hi=99, nbins=1000, verbose=False):
	param_arr = ds.get_masked_arr('velocity', label)
	mag_list = []
	for i in range(ds.nframes):
		flow = np.squeeze(param_arr[i,:,:,:])
		mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
		mag_list.append(mag)
	mag_arr = np.stack(mag_list)
	del mag_list

	curves = {}
	if label == 'rv' or label == 'lv':
		vertex_list = refs['vertex']
		tot_dict = calc_3d_hist_data_ventricle(mag_arr, ds.nframes, vertex_list, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		del mag_arr
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, vertex_list, refs['centroid'], verbose=verbose)
		del param_arr
		rad_dict = calc_bidirectional_hist_ventricle(rad_arr, ds.nframes, vertex_list, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		long_dict = calc_bidirectional_hist_ventricle(long_arr, ds.nframes, vertex_list, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		for segment in ['global', 'base', 'mid', 'apex']:
			curves[segment] = {'tot': tot_dict[segment][2],
												 'rad': (rad_dict[segment][2], rad_dict[segment][3]),
												 'long': (long_dict[segment][2], long_dict[segment][3]),
												 'hist': {'tot': (tot_dict[segment][0], tot_dict[segment][1]),
																	'rad': (rad_dict[segment][0], rad_dict[segment][1]),
																	'long': (long_dict[segment][0], long_dict[segment][1])}}
	else:
		tot_freq, tot_edges, tot_hi = calc_3d_hist_data_atria(mag_arr, ds.nframes, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		del mag_arr
		rad_arr, long_arr = calculate_apex_comp_magnitude(param_arr, refs['ref_centroid'], refs['centroid'], verbose=verbose)
		del param_arr
		rad_freq, rad_edges, rad_hi, rad_lo = calc_bidirectional_hist_atria(rad_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose, flip=True)
		long_freq, long_edges, long_hi, long_lo = calc_bidirectional_hist_atria(long_arr, ds.nframes, perc_lo=perc_lo, perc_hi=perc_hi, nbins=nbins, verbose=verbose)
		curves['global'] = {'tot': tot_hi, 'rad': (rad_hi, rad_lo), 'long': (long_hi, long_lo),
												'hist': {'tot': (tot_freq, tot_edges), 'rad': (rad_freq, rad_edges), 'long': (long_freq, long_edges)}}
	del rad_arr, long_arr
	gc.collect()
	return curves

#CURVE DERIVATION
def spectral_smooth(arr, smooth_fraction, pad_len):
	smoother = SpectralSmoother(smooth_fraction=smooth_fraction, pad_len=pad_len)
	smoother.smooth(np.asarray(arr, dtype=np.float64))
	return np.squeeze(smoother.smooth_data[0])

#vel: curve smoothed with vel_sf (velocity metrics, v3-compatible)
#v_der: curve smoothed with deriv_sf and multiplied by sign, then differentiated
#sign=-1 is used for p1 (systolic, negative) component curves so positive acceleration = contraction speeding up
def derive_curves(raw_arr, frame_rate, vel_sf=0.5, deriv_sf=0.25, pad_len=20, sign=1):
	vel = spectral_smooth(raw_arr, vel_sf, pad_len)
	v_der = sign * spectral_smooth(raw_arr, deriv_sf, pad_len)
	accel = np.gradient(v_der, 1.0/frame_rate)
	pwr = v_der * accel
	return {'vel': vel, 'v_der': v_der, 'accel': accel, 'pwr': pwr}

#smooth_fraction is the fraction of rfft coefficients kept (0 to Nyquist), so a fixed value gives a cutoff that varies
#with frame rate and heart rate. With deriv_harmonics set, the cutoff is deriv_harmonics * heart rate for every clip.
def resolve_deriv_sf(ds, deriv_sf=0.25, deriv_harmonics=None, min_sf=0.02, max_sf=0.95):
	if deriv_harmonics is None or not ds.units_converted_flag or not ds.RTimePresent:
		return deriv_sf
	r_times = np.atleast_1d(np.asarray(ds.RWaveTimes, dtype=np.float64))
	if r_times.size < 2:
		return deriv_sf
	hr_hz = 1000.0/np.mean(np.diff(r_times))
	return float(np.clip(deriv_harmonics * hr_hz / (ds.frame_rate/2), min_sf, max_sf))

#PEAK PICKING
PEAK_KEYS = ['s', 'e', 'a']
COMPONENTS = ['tot', 'rad', 'long']
DERIVED_METRICS = ['accel_pos', 'accel_neg', 'pwr_pos', 'pwr_neg']

def _window_peak(curve, peaks_i, start, stop, fallback):
	n = len(curve)
	candidate_i = [int(k) for k in peaks_i if start <= k <= stop]
	if len(candidate_i) > 0:
		return candidate_i[int(np.argmax(curve[candidate_i]))]
	lo = int(min(max(start, 0), n-1))
	hi = int(min(stop, n))
	if hi <= lo:
		return lo
	return int(fallback(curve[lo:hi]) + lo)

#velocity peak selection as in v3 assemble_report/calculate_radlong_peaks, but diastole is split into the first 2/3 (e) and last 1/3 (a).
#sys_sign=1 picks the systolic maximum of filt_sys (total), sys_sign=-1 picks the minimum (p1 component curve)
def pick_cycle_peaks(filt_sys, filt_dia, cycles, peak_thres=0.1, min_dist=2, sys_sign=1):
	sys_signed = sys_sign * filt_sys
	sys_peaks_i = peakutils.peak.indexes(sys_signed, thres=peak_thres, min_dist=min_dist)
	dia_peaks_i = peakutils.peak.indexes(filt_dia, thres=peak_thres, min_dist=min_dist)
	cycle_peaks = []
	for cycle in cycles:
		s_start, s_stop = cycle['sys']
		d_start, d_stop = cycle['dia']
		two_thirds = int(np.floor((d_stop - d_start) * 2 / 3))
		e_start, e_stop = d_start, d_start + two_thirds
		a_start = e_stop + 1
		a_stop = d_stop + 1
		cycle_peaks.append({'R_start': int(s_start),
												's': _window_peak(sys_signed, sys_peaks_i, s_start, s_stop, np.argmax),
												'e': _window_peak(filt_dia, dia_peaks_i, e_start, e_stop, np.argmin),
												'a': _window_peak(filt_dia, dia_peaks_i, a_start, a_stop, np.argmin),
												'R_end': int(d_stop)})
	return cycle_peaks

#atria fill during ventricular systole, so their normalized area rate peaks are the opposite of the ventricles
def pick_area_rate_peaks(rate, cycles, atrial, peak_thres=0.1, min_dist=2):
	if not atrial:
		return pick_cycle_peaks(rate, rate, cycles, peak_thres=peak_thres, min_dist=min_dist, sys_sign=-1)
	pos_peaks_i = peakutils.peak.indexes(rate, thres=peak_thres, min_dist=min_dist)
	neg_curve = -np.asarray(rate)
	neg_peaks_i = peakutils.peak.indexes(neg_curve, thres=peak_thres, min_dist=min_dist)
	cycle_peaks = []
	for cycle in cycles:
		s_start, s_stop = cycle['sys']
		d_start, d_stop = cycle['dia']
		two_thirds = int(np.floor((d_stop - d_start) * 2 / 3))
		e_start, e_stop = d_start, d_start + two_thirds
		a_start = e_stop + 1
		a_stop = d_stop + 1
		cycle_peaks.append({'R_start': int(s_start),
												's': _window_peak(rate, pos_peaks_i, s_start, s_stop, np.argmax),
												'e': _window_peak(neg_curve, neg_peaks_i, e_start, e_stop, np.argmax),
												'a': _window_peak(neg_curve, neg_peaks_i, a_start, a_stop, np.argmax),
												'R_end': int(d_stop)})
	return cycle_peaks

def _window_extreme(arr, lo, hi, use_max):
	n = len(arr)
	lo = int(max(0, min(lo, n-1)))
	hi = int(max(0, min(hi, n-1)))
	if hi < lo:
		hi = lo
	window = arr[lo:hi+1]
	idx = lo + int(np.argmax(window) if use_max else np.argmin(window))
	return idx, float(arr[idx])

def _minima_indices(curve, peak_thres, min_dist):
	try:
		return peakutils.peak.indexes(-np.asarray(curve, dtype=np.float64), thres=peak_thres, min_dist=min_dist)
	except Exception:
		return []

#nearest local minimum strictly after max_idx and no later than neg_hi; otherwise the lowest value in that span
def _nearest_minimum_after(curve, minima_i, max_idx, neg_hi):
	lo = int(max_idx) + 1
	hi = int(neg_hi)
	candidates = [int(k) for k in minima_i if lo <= k <= hi]
	if len(candidates) > 0:
		idx = min(candidates)
		return idx, float(curve[idx])
	if lo > hi or lo >= len(curve):
		idx = int(max(0, min(max_idx, len(curve)-1)))
		return idx, float(curve[idx])
	return _window_extreme(curve, lo, hi, use_max=False)

#anchors per cycle: [R_start, S, e', a', R_end]
#positive peak of peak k: max over (anchor[k-1], anchor[k]] (speeding up), S includes R_start
#negative peak: first local minimum after that maximum, ending at the next velocity peak (a' includes R_end)
def anchored_derived_peaks(cycle_peaks, der_sys, der_dia, peak_thres=0.1, min_dist=2):
	def detect(der):
		return {name: _minima_indices(der[name], peak_thres, min_dist) for name in ['accel', 'pwr']}
	minima_sys = detect(der_sys)
	minima_dia = minima_sys if der_dia is der_sys else detect(der_dia)
	values = {f'{key}_{metric}': [] for key in PEAK_KEYS for metric in DERIVED_METRICS}
	indices = {f'{key}_{metric}': [] for key in PEAK_KEYS for metric in DERIVED_METRICS}
	for cp in cycle_peaks:
		anchors = [cp['R_start']] + [cp[key] for key in PEAK_KEYS] + [cp['R_end']]
		for k, key in enumerate(PEAK_KEYS, start=1):
			der = der_sys if key == 's' else der_dia
			minima = minima_sys if key == 's' else minima_dia
			pos_lo = anchors[k-1] if k == 1 else anchors[k-1] + 1
			pos_hi = anchors[k]
			neg_hi = anchors[k+1] if k == len(PEAK_KEYS) else anchors[k+1] - 1
			for name in ['accel', 'pwr']:
				idx, val = _window_extreme(der[name], pos_lo, pos_hi, use_max=True)
				values[f'{key}_{name}_pos'].append(val)
				indices[f'{key}_{name}_pos'].append(idx)
				idx, val = _nearest_minimum_after(der[name], minima[name], idx, neg_hi)
				values[f'{key}_{name}_neg'].append(val)
				indices[f'{key}_{name}_neg'].append(idx)
	return values, indices

#peak = value with the largest magnitude across cycles, mean = mean across cycles, median = median across cycles
def aggregate_cycles(vals, use_abs=False):
	vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
	if vals.size == 0:
		return np.nan, np.nan, np.nan
	if use_abs:
		vals = np.abs(vals)
	return float(vals[np.argmax(np.abs(vals))]), float(np.mean(vals)), float(np.median(vals))

def segment_column_names(label, segment):
	cols = []
	for comp in COMPONENTS:
		for key in PEAK_KEYS:
			cols.append(f'{label}_{segment}_{comp}_median_{key}_velocity')
		for metric in DERIVED_METRICS:
			for key in PEAK_KEYS:
				cols.append(f'{label}_{segment}_{comp}_peak_{key}_{metric}')
				cols.append(f'{label}_{segment}_{comp}_mean_{key}_{metric}')
				cols.append(f'{label}_{segment}_{comp}_median_{key}_{metric}')
		cols.append(f'{label}_{segment}_{comp}_n_cycles')
	for key in PEAK_KEYS:
		cols.append(f'{label}_{segment}_rl_ratio_mean_{key}')
		cols.append(f'{label}_{segment}_rl_ratio_median_{key}')
	return cols

def loop_column_names(label):
	cols = []
	for comp in COMPONENTS:
		cols += [f'{label}_global_{comp}_loop_area_mean', f'{label}_global_{comp}_loop_area_max',
						 f'{label}_global_{comp}_loop_area_median', f'{label}_global_{comp}_n_loops']
	cols += [f'{label}_global_area_max_mean', f'{label}_global_area_max_max', f'{label}_global_area_max_median',
					 f'{label}_global_area_min_mean', f'{label}_global_area_min_min', f'{label}_global_area_min_median',
					 f'{label}_global_area_n_cycles']
	return cols

def area_rate_column_names(label):
	cols = []
	for key in PEAK_KEYS:
		for stat in ('peak', 'mean', 'median'):
			cols.append(f'{label}_area_rate_norm_{stat}_{key}')
	return cols

#analyzes one component of one segment. comp_curves is the p99 array for 'tot' or (p99, p1) for 'rad'/'long'
def analyze_component(ds, comp, comp_curves, cycles, vel_sf=0.5, deriv_sf=0.25, pad_len=20, peak_thres=0.1, min_dist=2):
	if comp == 'tot':
		der_dia = derive_curves(comp_curves, ds.frame_rate, vel_sf=vel_sf, deriv_sf=deriv_sf, pad_len=pad_len, sign=1)
		der_sys = der_dia
		sys_sign = 1
	else:
		hi_arr, lo_arr = comp_curves
		der_dia = derive_curves(hi_arr, ds.frame_rate, vel_sf=vel_sf, deriv_sf=deriv_sf, pad_len=pad_len, sign=1)
		der_sys = derive_curves(lo_arr, ds.frame_rate, vel_sf=vel_sf, deriv_sf=deriv_sf, pad_len=pad_len, sign=-1)
		sys_sign = -1

	cycle_peaks = pick_cycle_peaks(der_sys['vel'], der_dia['vel'], cycles, peak_thres=peak_thres, min_dist=min_dist, sys_sign=sys_sign)
	vel_values = {key: [] for key in PEAK_KEYS}
	for cp in cycle_peaks:
		vel_values['s'].append(der_sys['vel'][cp['s']])
		for key in PEAK_KEYS[1:]:
			vel_values[key].append(der_dia['vel'][cp[key]])
	der_values, der_indices = anchored_derived_peaks(cycle_peaks, der_sys, der_dia, peak_thres=peak_thres, min_dist=min_dist)

	metrics = {}
	for key in PEAK_KEYS:
		_, _, median = aggregate_cycles(vel_values[key], use_abs=(comp != 'tot'))
		metrics[f'median_{key}_velocity'] = median
		for metric in DERIVED_METRICS:
			peak, mean, median = aggregate_cycles(der_values[f'{key}_{metric}'])
			metrics[f'peak_{key}_{metric}'] = peak
			metrics[f'mean_{key}_{metric}'] = mean
			metrics[f'median_{key}_{metric}'] = median
	metrics['n_cycles'] = len(cycle_peaks)
	# rad/long samples are stored as magnitudes, matching aggregate_cycles(use_abs=True).
	# tot is the p99 velocity and is already non-negative.
	cycle_velocity = {}
	for key in PEAK_KEYS:
		samples = np.asarray(vel_values[key], dtype=np.float64)
		if comp != 'tot':
			samples = np.abs(samples)
		cycle_velocity[key] = [float(v) for v in samples]
	plot_data = {'der_sys': der_sys, 'der_dia': der_dia, 'cycle_peaks': cycle_peaks,
							 'der_indices': der_indices, 'sys_sign': sys_sign, 'cycle_velocity': cycle_velocity}
	return metrics, plot_data

def _shade_cycles(ax, x, cycles, nframes, legend=False):
	for i, cycle in enumerate(cycles):
		s_start, s_stop = cycle['sys']
		d_start, d_stop = cycle['dia']
		ax.axvspan(x[s_start], x[min(s_stop, nframes-1)], facecolor='0.8', alpha=0.5, label='Systole' if (legend and i == 0) else None)
		ax.axvspan(x[d_start], x[min(d_stop, nframes-1)], facecolor='0.8', alpha=0.25, label='Diastole' if (legend and i == 0) else None)

def plot_segment_derived(ds, label, segment, comp_plot_data, cycles, save_path, show_img=False):
	x = np.arange(ds.nframes)*(1000/ds.frame_rate)
	comps = [c for c in COMPONENTS if c in comp_plot_data]
	#velocity overlaid; acceleration and PWR each split into a p99 panel and a p1 panel
	row_info = [('vel', 'velocity', None), ('accel', 'acceleration', 'p99'), ('accel', 'acceleration', 'p1'),
							('pwr', 'PWR', 'p99'), ('pwr', 'PWR', 'p1')]
	fig, axes = plt.subplots(nrows=len(row_info), ncols=len(comps), sharex=True, figsize=(5*len(comps), 14), squeeze=False)
	dia_keys = [key for key in PEAK_KEYS if key != 's']
	for j, comp in enumerate(comps):
		pdata = comp_plot_data[comp]
		der_sys, der_dia, cps, der_idx = pdata['der_sys'], pdata['der_dia'], pdata['cycle_peaks'], pdata['der_indices']
		for r, (name, param, source) in enumerate(row_info):
			ax = axes[r][j]
			_shade_cycles(ax, x, cycles, ds.nframes, legend=(r == 0 and j == 0))
			if name == 'vel':
				ax.plot(x, der_dia['vel'], 'k-', label='p99')
				ax.plot(x, abs(pdata['sys_sign']) * der_dia['v_der'], 'k:', lw=0.8, label='p99 (deriv smoothing)')
				if comp != 'tot':
					ax.plot(x, der_sys['vel'], 'm-', label='p1')
					ax.plot(x, pdata['sys_sign'] * der_sys['v_der'], 'm:', lw=0.8, label='p1 (deriv smoothing)')
				s_idx = [cp['s'] for cp in cps]
				ax.plot(x[s_idx], der_sys['vel'][s_idx], 'r+', ms=10)
				for key in dia_keys:
					k_idx = [cp[key] for cp in cps]
					ax.plot(x[k_idx], der_dia['vel'][k_idx], 'b+', ms=10)
				ax.legend(loc='upper right', fontsize=6)
			elif source == 'p99' or comp == 'tot':
				if source == 'p99':
					ax.plot(x, der_dia[name], 'k-', label='p99')
					ax.axhline(0, color='0.5', lw=0.5)
					mark_keys = PEAK_KEYS if comp == 'tot' else dia_keys
					for key in mark_keys:
						der = der_dia
						pos_idx = der_idx[f'{key}_{name}_pos']
						neg_idx = der_idx[f'{key}_{name}_neg']
						ax.plot(x[pos_idx], der[name][pos_idx], 'r^', ms=5)
						ax.plot(x[neg_idx], der[name][neg_idx], 'bv', ms=5)
					if j == 0:
						ax.legend(loc='upper right', fontsize=6)
				else:
					ax.set_ylim(axes[r-1][j].get_ylim())
			else:
				ax.plot(x, der_sys[name], 'm-', label='-p1')
				ax.axhline(0, color='0.5', lw=0.5)
				pos_idx = der_idx[f's_{name}_pos']
				neg_idx = der_idx[f's_{name}_neg']
				ax.plot(x[pos_idx], der_sys[name][pos_idx], 'r^', ms=5)
				ax.plot(x[neg_idx], der_sys[name][neg_idx], 'bv', ms=5)
				if j == 1:
					ax.legend(loc='upper right', fontsize=6)
			unit = ds._param_unit(param)
			ax.set_ylabel(f'{param} ({unit})' if source is None else f'{param} {source} ({unit})')
			if r == 0:
				ax.set_title(f'{segment.capitalize()} {label.upper()} {comp}')
			if r == len(row_info) - 1:
				ax.set_xlabel('Time (ms)')
	fig.tight_layout()
	fig.savefig(save_path)
	if show_img:
		plt.show()
	plt.close(fig)

#LOOPS
#absolute area enclosed by a closed curve; every lobe of a self-intersecting (figure-eight) loop counts positively
def enclosed_loop_area(xs, ys):
	coords = [(float(a), float(b)) for a, b in zip(xs, ys) if np.isfinite(a) and np.isfinite(b)]
	if len(coords) < 3:
		return np.nan
	ring = LineString(coords + [coords[0]])
	return float(sum(poly.area for poly in polygonize(unary_union(ring))))

#composite signed curve: p1 on systolic frames, p99 elsewhere
def composite_sysdia_curve(hi_filt, lo_filt, cycles):
	comp = np.array(hi_filt, dtype=np.float64, copy=True)
	for cycle in cycles:
		s_start, s_stop = cycle['sys']
		comp[s_start:s_stop+1] = lo_filt[s_start:s_stop+1]
	return comp

#loops use the derivative-smoothed curves (v_der, sign restored) and an area curve smoothed with the same deriv_sf
def compute_loops(ds, label, global_plot_data, cycles, deriv_sf=0.25, pad_len=20):
	area = spectral_smooth(ds.get_chamber_area(label), deriv_sf, pad_len)
	y_curves = {}
	for comp in COMPONENTS:
		if comp not in global_plot_data:
			continue
		pdata = global_plot_data[comp]
		if comp == 'tot':
			y = pdata['der_dia']['v_der']
			y_curves[comp] = composite_sysdia_curve(y, -y, cycles)
		else:
			y_curves[comp] = composite_sysdia_curve(pdata['der_dia']['v_der'], pdata['sys_sign'] * pdata['der_sys']['v_der'], cycles)

	complete_cycles = [c for c in cycles if c['complete']]
	loop_metrics = {}
	cycle_areas = {}
	for comp, y in y_curves.items():
		areas = [enclosed_loop_area(area[c['sys'][0]:c['dia'][1]+1], y[c['sys'][0]:c['dia'][1]+1]) for c in complete_cycles]
		cycle_areas[comp] = areas
		finite = [a for a in areas if np.isfinite(a)]
		loop_metrics[comp] = {'loop_area_mean': float(np.mean(finite)) if finite else np.nan,
													'loop_area_max': float(np.max(finite)) if finite else np.nan,
													'loop_area_median': float(np.median(finite)) if finite else np.nan,
													'n_loops': len(finite)}

	cycle_area_extremes = {'max': [float(np.max(area[c['sys'][0]:c['dia'][1]+1])) for c in complete_cycles],
												 'min': [float(np.min(area[c['sys'][0]:c['dia'][1]+1])) for c in complete_cycles]}
	n_area_cycles = len(complete_cycles)
	area_metrics = {'area_max_mean': float(np.mean(cycle_area_extremes['max'])) if n_area_cycles else np.nan,
									'area_max_max': float(np.max(cycle_area_extremes['max'])) if n_area_cycles else np.nan,
									'area_max_median': float(np.median(cycle_area_extremes['max'])) if n_area_cycles else np.nan,
									'area_min_mean': float(np.mean(cycle_area_extremes['min'])) if n_area_cycles else np.nan,
									'area_min_min': float(np.min(cycle_area_extremes['min'])) if n_area_cycles else np.nan,
									'area_min_median': float(np.median(cycle_area_extremes['min'])) if n_area_cycles else np.nan,
									'area_n_cycles': n_area_cycles}
	return loop_metrics, cycle_areas, area, y_curves, complete_cycles, area_metrics, cycle_area_extremes

def plot_loops(ds, label, area, y_curves, complete_cycles, cycle_areas, save_path, cycle_area_extremes=None, show_img=False):
	comps = list(y_curves.keys())
	fig, axes = plt.subplots(nrows=1, ncols=len(comps), figsize=(5*len(comps), 4.5), squeeze=False)
	colors = plt.cm.viridis(np.linspace(0, 1, max(len(complete_cycles), 1)))
	area_unit = 'cm2' if ds.units_converted_flag else 'pixel2'
	for j, comp in enumerate(comps):
		ax = axes[0][j]
		y = y_curves[comp]
		for i, c in enumerate(complete_cycles):
			sl = slice(c['sys'][0], c['dia'][1]+1)
			xs = np.append(area[sl], area[c['sys'][0]])
			ys = np.append(y[sl], y[c['sys'][0]])
			ax.plot(xs, ys, '-', color=colors[i], label=f'cycle {i+1}: {cycle_areas[comp][i]:.2f}')
			ax.plot(area[c['sys'][0]], y[c['sys'][0]], 'o', color=colors[i], ms=4)
			if cycle_area_extremes is not None:
				ax.axvline(cycle_area_extremes['max'][i], color=colors[i], ls='--', lw=0.8)
				ax.axvline(cycle_area_extremes['min'][i], color=colors[i], ls='--', lw=0.8)
		ax.axhline(0, color='0.5', lw=0.5)
		ax.set_xlabel(f'{label.upper()} inner area ({area_unit})')
		ax.set_ylabel(f'{comp} velocity ({ds._param_unit("velocity")})')
		ax.set_title(f'Global {label.upper()} {comp} velocity vs area')
		if len(complete_cycles) > 0:
			ax.legend(loc='best', fontsize=6, title='enclosed area', title_fontsize=6)
	fig.tight_layout()
	fig.savefig(save_path)
	if show_img:
		plt.show()
	plt.close(fig)

#HEATMAPS
#reuses the histograms from compute_percentile_curves; requires ds cardiac cycles already set (cardiac_cycles_by_RTime)
def plot_segment_heatmaps(ds, label, segment, hist, plot_dir, show_img=False, verbose=False):
	tot_freq, tot_edges = hist['tot']
	rad_freq, rad_edges = hist['rad']
	long_freq, long_edges = hist['long']
	base_name = f'{ds.filename}_{segment}_{label}_velocity_metadata'
	total_plotter(ds, 'velocity', label, tot_freq, tot_edges, os.path.join(plot_dir, base_name + '_total_3dhist.png'),
								segment=segment, show_sysdia=True, cc_method='metadata', show_img=show_img, recalculate=False, verbose=verbose)
	radlong_plotter(ds, rad_freq, long_freq, rad_edges, long_edges, os.path.join(plot_dir, base_name + '_radlong_3dhist.png'),
									'velocity', label, ds.sys_frames, ds.dia_frames, segment=segment, show_img=show_img, verbose=verbose,
									show_sysdia=True, cc_method='metadata')

#GENERALIZED CONTRAST-TO-NOISE RATIO
#Rodriguez-Molares: gCNR = 1 - overlap of the two echo-brightness histograms
GCNR_BINS = 256
GCNR_MIN_PIXELS = 20

def gcnr_from_samples(a, b, bins=GCNR_BINS):
	"""gCNR of two echo-brightness samples. NaN when either region is too small."""
	a = np.asarray(a, dtype=np.float32).ravel()
	b = np.asarray(b, dtype=np.float32).ravel()
	if a.size < GCNR_MIN_PIXELS or b.size < GCNR_MIN_PIXELS:
		return np.nan
	lo = float(min(a.min(), b.min()))
	hi = float(max(a.max(), b.max()))
	if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
		return 0.0
	hist_a, edges = np.histogram(a, bins=bins, range=(lo, hi), density=True)
	hist_b, _ = np.histogram(b, bins=edges, density=True)
	bin_width = float(edges[1] - edges[0])
	overlap = float(np.minimum(hist_a, hist_b).sum() * bin_width)
	return float(np.clip(1.0 - overlap, 0.0, 1.0))

def chamber_gcnr(ds, label):
	"""Echo gCNR between a chamber mask and its inner mask.

	Pixels in both masks are left out of both histograms. Returns the mean and
	median of the per-frame gCNR, one gCNR from all kept frames pooled together,
	and the per-frame series (NaN on skipped frames).
	"""
	empty = (np.nan, np.nan, np.nan, None)
	inner_label = label + '_inner'
	if not ds._validate_label(label) or not ds._validate_label(inner_label):
		print(f'ERROR {label}/{inner_label} not a valid key. Choose from {ds.accepted_labels}')
		return empty
	n = int(ds.nframes)
	echo = np.asarray(ds.get_echo()[:n], dtype=np.float32)
	wall = _as_mask_3d(ds.get_mask(label)[:n])
	cavity = _as_mask_3d(ds.get_mask(inner_label)[:n])
	wall_only = wall & ~cavity
	cavity_only = cavity & ~wall
	per_frame = np.full(n, np.nan, dtype=np.float64)
	pooled_wall = []
	pooled_cavity = []
	for i in range(n):
		wall_px = echo[i][wall_only[i]]
		cavity_px = echo[i][cavity_only[i]]
		if wall_px.size < GCNR_MIN_PIXELS or cavity_px.size < GCNR_MIN_PIXELS:
			continue
		per_frame[i] = gcnr_from_samples(wall_px, cavity_px)
		pooled_wall.append(wall_px)
		pooled_cavity.append(cavity_px)
	finite = per_frame[np.isfinite(per_frame)]
	if finite.size == 0:
		return (np.nan, np.nan, np.nan, per_frame)
	pooled = gcnr_from_samples(np.concatenate(pooled_wall), np.concatenate(pooled_cavity))
	return float(np.mean(finite)), float(np.median(finite)), pooled, per_frame

BKGD_VELOCITY_KEYS = (
	'bkgd_velocity_mag_mean',
	'bkgd_velocity_mag_median',
	'bkgd_velocity_mag_min',
	'bkgd_velocity_mag_max',
)

def background_velocity_stats(ds):
	"""Mean, median, min, and max velocity magnitude inside the background mask.

	Magnitudes are pooled over the first ds.nframes frames. The result is cached
	on the dataset so each chamber of one clip is not measured again.
	"""
	cached = getattr(ds, '_bkgd_vel_stats', None)
	if cached is not None:
		return cached
	empty = {key: np.nan for key in BKGD_VELOCITY_KEYS}
	if not ds._validate_label('bkgd'):
		print(f'ERROR bkgd not a valid key. Choose from {ds.accepted_labels}')
		ds._bkgd_vel_stats = empty
		return empty
	n = int(ds.nframes)
	flow = ds.vel_array[:n]
	mask = np.asarray(ds.get_mask('bkgd')[:n])
	if mask.ndim == 4:
		mask = mask[..., 0]
	n = min(n, flow.shape[0], mask.shape[0])
	flow = flow[:n]
	mask = mask[:n]
	selected = np.asarray(mask, dtype=bool)
	if not selected.any():
		ds._bkgd_vel_stats = empty
		return empty
	magnitude = np.hypot(flow[..., 0][selected], flow[..., 1][selected])
	stats = {
		'bkgd_velocity_mag_mean': float(np.mean(magnitude)),
		'bkgd_velocity_mag_median': float(np.median(magnitude)),
		'bkgd_velocity_mag_min': float(np.min(magnitude)),
		'bkgd_velocity_mag_max': float(np.max(magnitude)),
	}
	ds._bkgd_vel_stats = stats
	return stats

#RATIOS
#velocity and area only; acceleration and PWR are not ratioed
RATIO_DENOM_MIN = 1e-8
COUPLING_PAIRS = (('rv', 'ra'), ('lv', 'la'))

def safe_ratio(num, den):
	"""Elementwise num/den. A non-finite input or a tiny denominator becomes NaN."""
	num = np.asarray(num, dtype=np.float64)
	den = np.asarray(den, dtype=np.float64)
	try:
		num, den = np.broadcast_arrays(num, den)
	except ValueError:
		return np.full(np.atleast_1d(np.asarray(num)).shape, np.nan, dtype=np.float64)
	out = np.full(num.shape, np.nan, dtype=np.float64)
	ok = np.isfinite(num) & np.isfinite(den) & (np.abs(den) >= RATIO_DENOM_MIN)
	np.divide(num, den, out=out, where=ok)
	return out

def paired_ratio(num, den):
	"""safe_ratio after aligning two sequences to the shorter length."""
	num = np.asarray(list(num), dtype=np.float64).ravel()
	den = np.asarray(list(den), dtype=np.float64).ravel()
	n = min(int(num.size), int(den.size))
	if n == 0:
		return np.full(0, np.nan, dtype=np.float64)
	return safe_ratio(num[:n], den[:n])

def mean_median(vals):
	"""Mean and median of the finite values. Both are NaN when none are finite."""
	vals = np.asarray(vals, dtype=np.float64).ravel()
	vals = vals[np.isfinite(vals)]
	if vals.size == 0:
		return np.nan, np.nan
	return float(np.mean(vals)), float(np.median(vals))

def rl_ratio_columns(label, segment, rad_velocity, long_velocity):
	"""Per-cycle |rad| / |long| at each component's own s/e/a peak, then mean and median."""
	cols = {}
	for key in PEAK_KEYS:
		ratios = paired_ratio(rad_velocity.get(key, []), long_velocity.get(key, []))
		mean, median = mean_median(ratios)
		cols[f'{label}_{segment}_rl_ratio_mean_{key}'] = mean
		cols[f'{label}_{segment}_rl_ratio_median_{key}'] = median
	return cols

def normalized_area_rate(area, frame_rate):
	"""dA/dt divided by the chamber's maximum area. NaN when that maximum is unusable."""
	area = np.asarray(area, dtype=np.float64)
	if area.size == 0 or not np.isfinite(area).any():
		return np.full(area.shape, np.nan, dtype=np.float64)
	amax = float(np.nanmax(area))
	if not np.isfinite(amax) or abs(amax) < RATIO_DENOM_MIN:
		return np.full(area.shape, np.nan, dtype=np.float64)
	return np.gradient(area, 1.0 / float(frame_rate)) / amax

def plot_area_rate(frame_rate, rate, cycles, cycle_peaks, save_path, title, show_img=False):
	rate = np.asarray(rate, dtype=np.float64)
	nframes = int(rate.size)
	x = np.arange(nframes) * (1000.0 / frame_rate if frame_rate else 1.0)
	fig, ax = plt.subplots(figsize=(8, 4))
	_shade_cycles(ax, x, cycles, nframes, legend=True)
	ax.plot(x, rate, 'k-')
	ax.axhline(0.0, color='0.5', lw=0.5)
	colors = {'s': 'r', 'e': 'b', 'a': 'g'}
	for key in PEAK_KEYS:
		idx = [int(cp[key]) for cp in cycle_peaks if 0 <= int(cp[key]) < nframes]
		if len(idx) == 0:
			continue
		ax.plot(x[idx], rate[idx], colors[key] + '+', ms=10, label=key)
	ax.set_ylabel('dA/dt / Amax (1/s)')
	ax.set_xlabel('Time (ms)')
	ax.set_title(title)
	ax.legend(loc='best', fontsize=6)
	fig.tight_layout()
	fig.savefig(save_path)
	if show_img:
		plt.show()
	plt.close(fig)

def _details_of(result):
	if not isinstance(result, dict):
		return {}
	details = result.get('_details')
	return details if isinstance(details, dict) else {}

def coupling_column_names(pair):
	cols = []
	for comp in COMPONENTS:
		for key in PEAK_KEYS:
			cols += [f'{pair}_{comp}_vel_ratio_mean_{key}', f'{pair}_{comp}_vel_ratio_median_{key}']
	cols += [f'{pair}_area_max_ratio_mean', f'{pair}_area_max_ratio_median']
	return cols

def coupling_pair_metrics(num_details, den_details, pair):
	"""Ventricle-over-atrium s/e/a velocity ratios and the max-area ratio for one pair."""
	num_details = num_details or {}
	den_details = den_details or {}
	result = {col: np.nan for col in coupling_column_names(pair)}
	num_vel = (num_details.get('cycle_velocity') or {}).get('global') or {}
	den_vel = (den_details.get('cycle_velocity') or {}).get('global') or {}
	for comp in COMPONENTS:
		if comp not in num_vel or comp not in den_vel:
			continue
		for key in PEAK_KEYS:
			mean, median = mean_median(paired_ratio(num_vel[comp].get(key, []), den_vel[comp].get(key, [])))
			result[f'{pair}_{comp}_vel_ratio_mean_{key}'] = mean
			result[f'{pair}_{comp}_vel_ratio_median_{key}'] = median
	num_area = (num_details.get('cycle_area_extremes') or {}).get('max')
	den_area = (den_details.get('cycle_area_extremes') or {}).get('max')
	if num_area is not None and den_area is not None:
		mean, median = mean_median(paired_ratio(num_area, den_area))
		result[f'{pair}_area_max_ratio_mean'] = mean
		result[f'{pair}_area_max_ratio_median'] = median
	return result

#FULL LABEL ANALYSIS
#raises if the shared computations (reference points, percentile curves) fail so the file is retried on the next run;
#failures inside a single segment or the loop analysis are recorded as NaN
def analyze_label(ds, label, cycles, plot_dir, vel_sf=0.5, deriv_sf=0.25, deriv_harmonics=6, pad_len=20, peak_thres=0.1, min_dist=2,
									perc_lo=1, perc_hi=99, ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
									save_plots=True, save_heatmap=True, show_img=False, verbose=False):
	deriv_sf = resolve_deriv_sf(ds, deriv_sf=deriv_sf, deriv_harmonics=deriv_harmonics)
	if verbose:
		print(f'Derivative smoothing fraction: {deriv_sf:.3f}')
	refs = compute_reference_points(ds, label, ref_filter_flag=ref_filter_flag, ref_savgol_window=ref_savgol_window,
																	ref_savgol_poly=ref_savgol_poly, verbose=verbose)
	curves = compute_percentile_curves(ds, label, refs, perc_lo=perc_lo, perc_hi=perc_hi, verbose=verbose)

	result = {f'{label}_deriv_sf': deriv_sf}
	details = {'cycles': cycles, 'frame_rate': float(ds.frame_rate), 'nframes': int(ds.nframes)}
	try:
		frame_mean, frame_median, pooled, per_frame = chamber_gcnr(ds, label)
	except Exception:
		traceback.print_exc()
		print(f'ERROR computing {label} gCNR, filling with NaN')
		frame_mean = frame_median = pooled = np.nan
		per_frame = None
	result[f'{label}_gcnr_frame_mean'] = frame_mean
	result[f'{label}_gcnr_frame_median'] = frame_median
	result[f'{label}_gcnr_pooled'] = pooled
	details['gcnr_per_frame'] = per_frame
	try:
		bkgd_stats = background_velocity_stats(ds)
	except Exception:
		traceback.print_exc()
		print('ERROR computing background velocity magnitude, filling with NaN')
		bkgd_stats = {key: np.nan for key in BKGD_VELOCITY_KEYS}
	result.update(bkgd_stats)
	global_plot_data = {}
	for segment, seg_curves in curves.items():
		if save_heatmap:
			try:
				plot_segment_heatmaps(ds, label, segment, seg_curves['hist'], plot_dir, show_img=show_img, verbose=verbose)
			except Exception:
				traceback.print_exc()
				print(f'ERROR plotting {label} {segment} heatmaps')
		seg_plot_data = {}
		try:
			seg_result = {}
			for comp in COMPONENTS:
				metrics, plot_data = analyze_component(ds, comp, seg_curves[comp], cycles, vel_sf=vel_sf, deriv_sf=deriv_sf,
																							 pad_len=pad_len, peak_thres=peak_thres, min_dist=min_dist)
				seg_plot_data[comp] = plot_data
				for k, v in metrics.items():
					seg_result[f'{label}_{segment}_{comp}_{k}'] = v
			if 'rad' in seg_plot_data and 'long' in seg_plot_data:
				seg_result.update(rl_ratio_columns(label, segment, seg_plot_data['rad']['cycle_velocity'],
																					 seg_plot_data['long']['cycle_velocity']))
			result.update(seg_result)
			if segment == 'global':
				global_plot_data = seg_plot_data
			details.setdefault('cycle_velocity', {})[segment] = {
				comp: seg_plot_data[comp]['cycle_velocity'] for comp in seg_plot_data}
		except Exception:
			traceback.print_exc()
			print(f'ERROR analyzing {label} {segment}, filling with NaN')
			result.update({col: np.nan for col in segment_column_names(label, segment)})
			continue
		if save_plots:
			try:
				save_path = os.path.join(plot_dir, f'{ds.filename}_{segment}_{label}_derived.png')
				plot_segment_derived(ds, label, segment, seg_plot_data, cycles, save_path, show_img=show_img)
			except Exception:
				traceback.print_exc()
				print(f'ERROR plotting {label} {segment}')

	try:
		if len(global_plot_data) == 0:
			raise RuntimeError('global segment analysis failed, cannot build loops')
		(loop_metrics, cycle_areas, area, y_curves, complete_cycles,
		 area_metrics, cycle_area_extremes) = compute_loops(ds, label, global_plot_data, cycles, deriv_sf=deriv_sf, pad_len=pad_len)
		for comp, m in loop_metrics.items():
			for k, v in m.items():
				result[f'{label}_global_{comp}_{k}'] = v
		for k, v in area_metrics.items():
			result[f'{label}_global_{k}'] = v
		details['loop_cycle_areas'] = cycle_areas
		details['cycle_area_extremes'] = cycle_area_extremes
		details['area_curve'] = area
		details['loop_y_curves'] = y_curves
		try:
			rate = normalized_area_rate(area, ds.frame_rate)
			details['area_rate_norm'] = rate
			rate_peaks = pick_area_rate_peaks(rate, cycles, label in ('ra', 'la'), peak_thres, min_dist)
			for key in PEAK_KEYS:
				samples = [float(rate[int(cp[key])]) for cp in rate_peaks]
				peak, mean, median = aggregate_cycles(samples)
				result[f'{label}_area_rate_norm_peak_{key}'] = peak
				result[f'{label}_area_rate_norm_mean_{key}'] = mean
				result[f'{label}_area_rate_norm_median_{key}'] = median
			if save_plots:
				save_path = os.path.join(plot_dir, f'{ds.filename}_{label}_area_rate_norm.png')
				plot_area_rate(ds.frame_rate, rate, cycles, rate_peaks, save_path,
											 f'{label.upper()} dA/dt normalized to max area', show_img=show_img)
		except Exception:
			traceback.print_exc()
			print(f'ERROR computing {label} normalized area rate, filling with NaN')
			for col in area_rate_column_names(label):
				result.setdefault(col, np.nan)
		if save_plots:
			save_path = os.path.join(plot_dir, f'{ds.filename}_global_{label}_flow_area_loops.png')
			plot_loops(ds, label, area, y_curves, complete_cycles, cycle_areas, save_path,
								 cycle_area_extremes=cycle_area_extremes, show_img=show_img)
	except Exception:
		traceback.print_exc()
		print(f'ERROR computing {label} flow-area loops, filling with NaN')
		for col in loop_column_names(label):
			result.setdefault(col, np.nan)
		for col in area_rate_column_names(label):
			result.setdefault(col, np.nan)
	return result, details

#DRIVER
def _atomic_pkl_dump(obj, path):
	tmp_path = path + '.tmp'
	with open(tmp_path, 'wb') as f:
		pkl.dump(obj, f)
	os.replace(tmp_path, path)

def list_hdf5_files(hdf5_folder):
	file_list = []
	folders = hdf5_folder if isinstance(hdf5_folder, (list, tuple)) else [hdf5_folder]
	for folder in folders:
		for filename in sorted(os.listdir(folder)):
			if filename.endswith('.hdf5') and not filename.startswith('._'):
				file_list.append(os.path.join(folder, filename))
	return file_list

def analyze_hdf5_folder(hdf5_folder, save_dir, label_list, nchunks=1, chunk_index=0,
												recalculate=False, subset_list=None, rr_sys_ratio=0.333,
												vel_sf=0.5, deriv_sf=0.25, deriv_harmonics=6, pad_len=20, peak_thres=0.1, min_dist=2,
												perc_lo=1, perc_hi=99, ref_filter_flag=True, ref_savgol_window=10, ref_savgol_poly=4,
												save_plots=True, save_heatmap=True, verbose=True):
	file_list = list(subset_list) if subset_list is not None else list_hdf5_files(hdf5_folder)
	if nchunks < 1:
		print(f'ERROR nchunks must be >= 1, got {nchunks}')
		return
	if chunk_index < 0 or chunk_index >= nchunks:
		print(f'ERROR chunk_index {chunk_index} is outside 0..{nchunks - 1}')
		return
	chunk = [str(p) for p in np.array_split(np.asarray(file_list, dtype=object), nchunks)[chunk_index]]
	if len(chunk) == 0:
		print(f'Chunk {chunk_index} of {nchunks} is empty')
		return

	error_list = []
	no_rtime_list = []
	for i, filepath in enumerate(tqdm(chunk, disable=verbose)):
		filename = os.path.basename(filepath)
		if verbose:
			print(f'Processing file {i+1}/{len(chunk)}: {filepath}')
		ds = None
		cycles = None
		label_results = {}
		abort_file = False
		try:
			for label in label_list:
				save_subdir = os.path.join(save_dir, label + '_velocity_derived')
				pkl_dir = os.path.join(save_subdir, 'pkl_files')
				plot_dir = os.path.join(save_subdir, 'plots')
				safe_makedir(pkl_dir)
				safe_makedir(plot_dir)
				save_path = os.path.join(pkl_dir, filename[:-5] + '_' + label + '_velocity_derived_data.pkl')
				if os.path.exists(save_path) and not recalculate:
					if verbose:
						print(f'{save_path} already exists, skipping!')
					loaded = _load_result_pkl(save_path)
					if loaded is not None:
						label_results[label] = loaded
					continue
				try:
					if ds is None:
						ds = OpticalFlowDataset(filepath)
						if ds.RTimePresent:
							cycles = cardiac_cycles_by_RTime(ds, rr_sys_ratio=rr_sys_ratio, verbose=verbose)
					if not ds.RTimePresent:
						print('ERROR no R time metadata present! Skipping')
						no_rtime_list.append(filepath)
						abort_file = True
						break
					if len(cycles) == 0:
						print('ERROR no cardiac cycles found! Skipping')
						if filepath not in error_list:
							error_list.append(filepath)
						abort_file = True
						break
					if verbose:
						print(f'Analyzing {label}...')
					result, details = analyze_label(ds, label, cycles, plot_dir, vel_sf=vel_sf, deriv_sf=deriv_sf,
																					deriv_harmonics=deriv_harmonics, pad_len=pad_len,
																					peak_thres=peak_thres, min_dist=min_dist, perc_lo=perc_lo, perc_hi=perc_hi,
																					ref_filter_flag=ref_filter_flag, ref_savgol_window=ref_savgol_window,
																					ref_savgol_poly=ref_savgol_poly, save_plots=save_plots,
																					save_heatmap=save_heatmap, verbose=verbose)
					result['Filename'] = filename
					result['_details'] = details
					_atomic_pkl_dump(result, save_path)
					label_results[label] = result
					if verbose:
						print(f'Saved {len(result)-2} values to {save_path}')
				except Exception:
					traceback.print_exc()
					print(f'An error occurred processing {label} of {filepath}, will retry on next run')
					if filepath not in error_list:
						error_list.append(filepath)
				gc.collect()
			if not abort_file:
				try:
					save_file_coupling(save_dir, filename, label_results, label_list,
														 recalculate=recalculate, verbose=verbose)
				except Exception:
					traceback.print_exc()
					print(f'ERROR computing coupling for {filepath}')
		except Exception:
			traceback.print_exc()
			print(f'An error occurs processing this hdf5 file: {filepath}')
			if filepath not in error_list:
				error_list.append(filepath)
		finally:
			if ds is not None:
				ds.close()
			del ds
			gc.collect()

	error_dir = os.path.join(save_dir, 'errors')
	safe_makedir(error_dir)
	if nchunks > 1:
		error_name = f'error_filelist_velocity_chunk{chunk_index}.pkl'
		rtime_name = f'no_rtime_velocity_chunk{chunk_index}.pkl'
	else:
		error_name = 'error_filelist_velocity.pkl'
		rtime_name = 'no_rtime_velocity.pkl'
	_atomic_pkl_dump(error_list, os.path.join(error_dir, error_name))
	_atomic_pkl_dump(no_rtime_list, os.path.join(error_dir, rtime_name))
	print(f'Total files unable to be processed: {len(error_list)}')
	print(f'Files unable to be processed: {error_list}')
	print(f'Total files skipped for missing R wave times: {len(no_rtime_list)}')

def _load_result_pkl(path):
	try:
		with open(path, 'rb') as f:
			data = pkl.load(f)
	except Exception:
		print(f'ERROR could not read {path}')
		return None
	return data if isinstance(data, dict) else None

def _rows_from_pkl_dir(pkl_dir):
	rows = []
	for filename in sorted(os.listdir(pkl_dir)):
		if not filename.endswith('.pkl') or filename.startswith('._'):
			continue
		data = _load_result_pkl(os.path.join(pkl_dir, filename))
		if data is None:
			continue
		rows.append({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
								 for k, v in data.items() if not str(k).startswith('_')})
	return rows

def save_file_coupling(save_dir, filename, label_results, label_list, recalculate=False, verbose=True):
	"""Write one coupling pickle for the pairs present in label_list."""
	pairs = [(num, den) for num, den in COUPLING_PAIRS if num in label_list and den in label_list]
	if len(pairs) == 0:
		return
	stem = filename[:-5] if filename.lower().endswith('.hdf5') else os.path.splitext(filename)[0]
	pkl_dir = os.path.join(save_dir, 'coupling_derived', 'pkl_files')
	safe_makedir(pkl_dir)
	save_path = os.path.join(pkl_dir, stem + '_coupling.pkl')
	if os.path.exists(save_path) and not recalculate:
		if verbose:
			print(f'{save_path} already exists, skipping!')
		return
	result = {'Filename': filename}
	for num, den in pairs:
		pair = f'{num}_{den}'
		num_details = _details_of(label_results.get(num))
		den_details = _details_of(label_results.get(den))
		result.update(coupling_pair_metrics(num_details, den_details, pair))
	_atomic_pkl_dump(result, save_path)
	if verbose:
		print(f'Saved coupling metrics to {save_path}')

#keys starting with '_' (per-cycle details) are kept in the pkl files only
def aggregate_pkl(label_list, save_dir):
	for label in label_list:
		save_subdir = os.path.join(save_dir, label + '_velocity_derived')
		pkl_dir = os.path.join(save_subdir, 'pkl_files')
		csv_dir = os.path.join(save_subdir, 'csv')
		if not os.path.isdir(pkl_dir):
			print(f'No pkl directory for {label}, skipping')
			continue
		safe_makedir(csv_dir)
		data_list = _rows_from_pkl_dir(pkl_dir)
		if len(data_list) == 0:
			print(f'No data for {label}')
			continue
		df = pl.from_dicts(data_list, infer_schema_length=None)
		df = df.select(['Filename'] + [c for c in df.columns if c != 'Filename'])
		csv_path = os.path.join(csv_dir, label + '_velocity_derived_data.csv')
		print(f'Saving csv file as {csv_path} ({df.height} rows, {df.width} columns)')
		df.write_csv(csv_path)

def aggregate_coupling(save_dir):
	pkl_dir = os.path.join(save_dir, 'coupling_derived', 'pkl_files')
	csv_dir = os.path.join(save_dir, 'coupling_derived', 'csv')
	if not os.path.isdir(pkl_dir):
		print('No coupling pkl directory, skipping')
		return
	safe_makedir(csv_dir)
	data_list = _rows_from_pkl_dir(pkl_dir)
	if len(data_list) == 0:
		print('No coupling data')
		return
	df = pl.from_dicts(data_list, infer_schema_length=None)
	df = df.select(['Filename'] + [c for c in df.columns if c != 'Filename'])
	csv_path = os.path.join(csv_dir, 'coupling_derived_data.csv')
	print(f'Saving csv file as {csv_path} ({df.height} rows, {df.width} columns)')
	df.write_csv(csv_path)

def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description='Analyze optical-flow velocity from autostrain or RVENet HDF5 files.')
	parser.add_argument('--output-folder', required=True,
						help='Root that contains hdf5_files/ and receives analysis outputs')
	parser.add_argument('--hdf5-folder', default=None,
						help='Override HDF5 directory; default is output-folder/hdf5_files')
	parser.add_argument('--labels', nargs='+', default=['rv', 'lv', 'ra', 'la'],
						help='Chambers to analyze')
	parser.add_argument('--recalculate', action='store_true')
	parser.add_argument('--rr-sys-ratio', type=float, default=0.333)
	parser.add_argument('--vel-sf', type=float, default=0.5)
	parser.add_argument('--deriv-sf', type=float, default=0.25)
	parser.add_argument('--deriv-harmonics', type=int, default=6)
	parser.add_argument('--pad-len', type=int, default=20)
	parser.add_argument('--peak-thres', type=float, default=0.1)
	parser.add_argument('--min-dist', type=int, default=2)
	parser.add_argument('--perc-lo', type=float, default=1)
	parser.add_argument('--perc-hi', type=float, default=99)
	parser.add_argument('--no-plots', action='store_true')
	parser.add_argument('--no-heatmap', action='store_true')
	parser.add_argument('--quiet', action='store_true')
	parser.add_argument('--nchunks', type=int, default=1, help='Split the HDF5 list into this many chunks')
	parser.add_argument('--chunk-index', type=int, default=0, help='Chunk to process, from 0 to nchunks-1')
	parser.add_argument('--aggregate-only', action='store_true',
						help='Rebuild velocity and coupling CSVs from existing pickles')
	return parser.parse_args(argv)


if __name__ == '__main__':
	args = parse_args()
	if args.aggregate_only:
		aggregate_pkl(args.labels, args.output_folder)
		aggregate_coupling(args.output_folder)
	else:
		hdf5_folder = args.hdf5_folder or os.path.join(args.output_folder, 'hdf5_files')
		analyze_hdf5_folder(
			hdf5_folder,
			args.output_folder,
			args.labels,
			nchunks=args.nchunks,
			chunk_index=args.chunk_index,
			recalculate=args.recalculate,
			rr_sys_ratio=args.rr_sys_ratio,
			vel_sf=args.vel_sf,
			deriv_sf=args.deriv_sf,
			deriv_harmonics=args.deriv_harmonics,
			pad_len=args.pad_len,
			peak_thres=args.peak_thres,
			min_dist=args.min_dist,
			perc_lo=args.perc_lo,
			perc_hi=args.perc_hi,
			save_plots=not args.no_plots,
			save_heatmap=not args.no_heatmap,
			verbose=not args.quiet,
		)
		if args.nchunks == 1:
			aggregate_pkl(args.labels, args.output_folder)
			aggregate_coupling(args.output_folder)

