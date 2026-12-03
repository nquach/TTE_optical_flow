# TTE optical flow

This folder turns transthoracic echo clips into chamber motion measurements. [`calculate_OF.py`](calculate_OF.py) segments each DICOM with a prompt-free TinyViT SAM and writes DeepFlow displacements to HDF5. [`OF_analysis_v6_WASE.py`](OF_analysis_v6_WASE.py) reads those files and writes per-chamber velocity, acceleration, power, flow–area loop, and echo gCNR metrics.

```mermaid
flowchart LR
  dicom[DICOM folder] --> calc[calculate_OF.py]
  weights[checkpoint_best.pth] --> calc
  calc --> hdf5[HDF5 clips]
  hdf5 --> analysis[OF_analysis_v6_WASE.py]
  analysis --> pkl[per-label pickle]
  analysis --> plots[plots and heatmaps]
  analysis --> csv[aggregated CSV]
```

The usual view is an apical four-chamber (`A4C`) clip. Segmentation also accepts `RVIO_2class` and `MouseRV_A4C`. The analysis script measures `rv`, `lv`, `ra`, and `la`, and each of those labels needs a matching `{label}_inner` mask. `A4C` writes all four chambers. `MouseRV_A4C` writes `rv` and `rv_inner`, so an `rv`-only analysis can run on those files. `RVIO_2class` writes `rv` and `av` and has no inner mask, so the chamber measurements below have nothing to anchor to.

## Folder layout

| Path | Role |
| --- | --- |
| [`calculate_OF.py`](calculate_OF.py) | Segment DICOMs and write optical-flow HDF5 files |
| [`calculate_of_config.example.json`](calculate_of_config.example.json) | Example config for that script |
| [`OF_analysis_v6_WASE.py`](OF_analysis_v6_WASE.py) | Derive chamber metrics, plots, and a CSV |
| [`analysis_config.example.json`](analysis_config.example.json) | Example config for the analysis script |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| `2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass/` | `args.json` for the WASE150 TinyViT SAM, and the place to put `checkpoint_best.pth` |
| `models/sam/` | SAM implementation loaded by `load_segmentor` |
| `deepflow_pytorch/src/` | Optional local DeepFlow checkout. If this directory exists, it is imported ahead of the installed package |

`models/` also contains other network definitions. These two scripts load the segmentor from `models/sam` only.

The example configs contain absolute paths from one machine. Copy each example, then edit the paths before running. Both scripts load the config with `json.load`, so the file has to be strict JSON. A `//` comment makes the script exit before it opens any data.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

`deepflow-pytorch` is installed from `git+https://github.com/nquach/deepflow_pytorch`. On a TPU VM, also install a `torch_xla` build that matches the installed `torch`. The script uses a TPU only when `torch_xla` reports `device_type() == "TPU"`.

`calculate_OF.py` looks for the weights here, next to `args.json`:

```text
2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass/checkpoint_best.pth
```

That file is not in this tree. The command always loads it from that directory. To point at another directory, call `load_segmentor(checkpoint_dir=...)` from Python.

Device selection is automatic, in this order: CUDA, then Apple MPS, then a TPU, then CPU. The first line of a run reports which one was chosen (`Segmentor on ...`).

`requirements.txt` installs `opencv-python`, which is what the analysis script imports. Setting `flow_backend` to `"opencv"` in `calculate_OF.py` needs `cv2.optflow.createOptFlow_DeepFlow` from `opencv-contrib-python`. Those two wheels conflict, so install `opencv-contrib-python` in place of `opencv-python` for that backend. `requirements.txt` also lists `fast_qrs_detector` and `pytesseract`. Neither entry-point script imports them.

## Quick start

```bash
cp calculate_of_config.example.json calculate_of_config.json
# edit dcm_folder and save_folder
python calculate_OF.py --config calculate_of_config.json

cp analysis_config.example.json analysis_config.json
# point hdf5_folder_list at save_folder, and set save_dir
python OF_analysis_v6_WASE.py --config analysis_config.json
```

Unknown keys, missing required keys, and values of the wrong type raise `SystemExit` with an `ERROR` message.

## calculate_OF.py

```bash
python calculate_OF.py --config calculate_of_config.json
```

The script builds the `vit_t` SAM from `args.json` (`num_cls` 9, prompt-free) and calls `process_folder`. Every name in `dcm_folder` whose last three characters are `dcm` (any case) is a clip. Each successful clip is written to `save_folder` with the same stem and a `.hdf5` extension (`study.dcm` becomes `study.hdf5`). The file is written to `*.hdf5.tmp` and renamed into place.

An unreadable DICOM, a segmentation or flow failure, or any other exception is printed and that file is skipped. Existing outputs are left in place when `recalculate` is false.

### Required keys

| Key | Meaning |
| --- | --- |
| `dcm_folder` | Directory of `.dcm` files |
| `save_folder` | Directory for `.hdf5` files. Created if it is missing |

### Processing keys

Defaults are the values used when a key is omitted. The example file sets some of them explicitly.

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `"A4C"` | Label set. One of `A4C`, `RVIO_2class`, `MouseRV_A4C` |
| `bkgd_comp` | `"none"` | `"none"` leaves the flow unchanged. `"avg"` subtracts the mean nonzero background vector on each pair |
| `flow_backend` | `"pytorch"` | `"pytorch"` uses deepflow-pytorch. `"opencv"` uses `cv2.optflow.createOptFlow_DeepFlow` |
| `deepflow_compile` | `true` | Compile the PyTorch DeepFlow solver. A compiled failure that is not an out-of-memory error falls back to eager mode for the rest of the run |
| `flipLR` | `false` | Flip each RGB frame left–right before segmentation and flow |
| `downsample` | `1` | Spatial downsample factor. Must be `>= 1`. `1` keeps the original size. Echo frames are area-averaged and masks are nearest-neighbor sampled. Pixel spacing is multiplied by `original_width / new_width` so the saved flow stays in physical units |
| `seg_batch` | `4` | Frames per segmentation batch. Halved and retried after an out-of-memory error |
| `flow_batch` | `2` | Frame-pairs per DeepFlow batch. Halved and retried after an out-of-memory error. Ignored by the OpenCV backend, which solves one pair at a time |
| `compression` | `4` | gzip level for every HDF5 dataset. `0` stores them uncompressed |
| `nchunks` | `10` | Split the directory listing into this many contiguous index chunks. Must be `>= 1` |
| `chunk_index` | `0` | Which chunk this process handles, in `0 .. nchunks-1`. The listing order is `os.listdir` |
| `recalculate` | `false` | `false` skips an output that already exists |
| `verbose` | `true` | Print per-file and per-batch progress |
| `process_subset` | `false` | When `true`, keep only names that appear in `file_subset_list` |
| `file_subset_list` | `null` | DICOM basenames, such as `["clip_a.dcm"]`. Required to be a non-empty list when `process_subset` is `true`. A list left at `null` is an error in that case |
| `save_mask_subset` | `null` | Mask names to store. `null` stores every mask, including `bkgd` |
| `include_waveforms` | `false` | Load companion `.npy` traces and store them in the HDF5 file |
| `waveform_folder` | `null` | Directory of those traces. Required when `include_waveforms` is `true` |

### Segmentation labels

Each class mask is kept where a 4-frame moving average exceeds 0.49, then holes are filled and objects smaller than 500 pixels are removed. `bkgd` is every pixel outside the union of those classes.

| `mode` | Masks |
| --- | --- |
| `A4C` | `lv_inner`, `lv`, `la_inner`, `la`, `rv_inner`, `ra_inner`, `rv`, `ra`, `bkgd` |
| `RVIO_2class` | `rv`, `av`, `bkgd` |
| `MouseRV_A4C` | `rv`, `rv_inner`, `bkgd` |

`save_mask_subset` filters this list by name. The names that were actually written are stored on the `flow` dataset as the `labels` attribute.

### What one clip does

1. Read pixels with pydicom and convert a YBR photometric interpretation to RGB when pydicom says to.
2. Read pixel spacing, frame rate, and `RWaveTimeVector`.
   - Spacing is `PhysicalDeltaX` when that tag is present (already cm/pixel), otherwise `PixelSpacing` in mm divided by 10.
   - Frame rate is `CineRate`, otherwise `1000 / FrameTime`, otherwise `1000 / FrameTimeVector[1]`.
   - A missing spacing or frame rate is reported and the flow is left in pixel/frame.
3. Optionally flip left–right, then segment the full-resolution RGB movie.
4. Convert to grayscale, optionally downsample the grayscale image and the masks, then run DeepFlow on consecutive grayscale frames. The displacement of the last frame is a copy of the previous pair.
5. When both spacing and frame rate exist, multiply the flow by `pixel_spacing * frame_rate`. The stored vectors are then cm/s. `units_converted` records whether that happened.
6. Optionally attach waveforms, then write the HDF5 file.

Patient id is `PatientID` when the tag exists, otherwise the filename stem up to the first `_`. Heart rate is `HeartRate` when the tag exists, otherwise `0`.

### Waveforms

With `include_waveforms` true, traces are loaded from `{dicom_stem}_{name}.npy` in `waveform_folder`. The stem is the DICOM filename without its last four characters, so `study.dcm` looks for `study_II.npy`.

| File | HDF5 dataset | Sampling rate stored on the dataset |
| --- | --- | --- |
| `{stem}_II.npy` | `ecg` | 500 Hz |
| `{stem}_ART.npy`, or `{stem}_ABP.npy` when ART is missing or flat | `art` | 125 Hz |
| `{stem}_PAP.npy` | `pap` | 125 Hz |
| `{stem}_CVP.npy` | `cvp` | 125 Hz |

`II` is required. If it is missing, the clip is still saved and `waveforms_present` is false. PAP and CVP traces that fail the range checks in `_load_waveforms` (flat PAP, PAP mean outside 0–100 mmHg, CVP mean outside −10–50 mmHg) are omitted. A flat ART trace is replaced by ABP when that file exists.

ECG and pressure traces that pass these checks are stored on the HDF5 file. The analysis command gates cardiac cycles from the DICOM `RWaveTime` dataset.

### Calling it from Python

```python
from calculate_OF import load_of_config, load_segmentor, process_folder, process_video

cfg = load_of_config("calculate_of_config.json")
segmentor, device = load_segmentor()
process_folder(segmentor=segmentor, device=device, **cfg)
```

`process_video(dcm_path, save_path, segmentor, device, **options)` runs a single file. `options` are the same fields as the config, except the folder, chunk, and subset keys.

## HDF5 layout

`OF_analysis_v6_WASE.py` reads this layout through `OpticalFlowDataset`.

| Dataset | Shape and dtype | Contents |
| --- | --- | --- |
| `echo` | float16 `(N, H, W)` | Grayscale clip. After downsampling, `H` and `W` are the reduced size |
| `flow` | float16 `(N, H, W, 2)` | Pixel displacement per frame, in cm/s when `units_converted` is true, otherwise pixel/frame. The last frame repeats the previous pair |
| one dataset per mask | bool `(N, H, W, 2)` | Both channels hold the same mask |
| `RWaveTime` | float64 vector | DICOM `RWaveTimeVector`, in milliseconds. Absent when the tag is missing or empty |
| `ecg`, `art`, `pap`, `cvp` | float16 vectors | Present only for traces that passed the waveform checks. Each has a `sampling_rate` attribute |

Attributes on `flow`:

| Attribute | Meaning |
| --- | --- |
| `frame_rate` | Frames per second, or missing from the conversion when the DICOM had no rate |
| `nframes` | Frame count of the DICOM movie |
| `pixel_spacing` | cm/pixel after any downsample scaling |
| `ID` | Patient id string |
| `HR` | Heart rate from the DICOM, or `0` |
| `mode` | Segmentation mode |
| `units_converted` | True when flow was scaled to cm/s |
| `waveforms_present` | True when at least one waveform dataset was written |
| `downsample_factor` | Factor from the config |
| `labels` | Mask names written into the file |

`OpticalFlowDataset` sets its working length to `nframes - 2`. Curves, masks, areas, gCNR, and background velocity all use that shorter length. If `units_converted` is false, the dataset treats frame rate and pixel spacing as `1`, so later numbers are in pixel/frame and pixel².

## OF_analysis_v6_WASE.py

```bash
python OF_analysis_v6_WASE.py --config analysis_config.json
```

The command runs `analyze_hdf5_folder`, then `aggregate_pkl`. Aggregation rewrites one CSV per label from every readable pickle under `save_dir`, including pickles written by other chunk workers that have already finished.

### Required keys

| Key | Meaning |
| --- | --- |
| `hdf5_folder_list` | Non-empty list of directories. Each directory is scanned in sorted filename order for `*.hdf5`, skipping names that start with `._` |
| `save_dir` | Root for pickles, plots, CSVs, and error lists |
| `label_list` | Non-empty list drawn from `rv`, `lv`, `ra`, `la` |

Any other label raises `ValueError` inside reference-point calculation. Each label needs its `{label}_inner` mask in the file. `ra` also needs `rv_inner`, and `la` also needs `lv_inner`, because the atrial long axis runs from the atrial centroid toward the same-side ventricular centroid.

### Analysis keys

| Key | Default | Meaning |
| --- | --- | --- |
| `nchunks` | `1` | Split the file list into this many chunks |
| `chunk_index` | `0` | Chunk handled by this process, in `0 .. nchunks-1` |
| `recalculate` | `false` | `false` skips a label whose pickle already exists |
| `subset_list` | `null` | Full HDF5 paths. When set, this list replaces the folder scan. `hdf5_folder_list` is still required by the schema |
| `rr_sys_ratio` | `0.333` | Fraction of each R–R interval treated as systole. The rest is diastole |
| `vel_sf` | `0.5` | Spectral smoothing fraction for the velocity curves used to pick peaks |
| `deriv_sf` | `0.25` | Fallback smoothing fraction for derivatives, chamber area, and flow–area loops |
| `deriv_harmonics` | `6` | When units are converted and at least two R times exist, the derivative cutoff is this many harmonics of the heart rate. The resulting fraction is clipped to `[0.02, 0.95]`. Otherwise `deriv_sf` is used as written |
| `pad_len` | `20` | Pad length for `SpectralSmoother` |
| `peak_thres` | `0.1` | `peakutils` threshold for velocity and derived-curve peaks |
| `min_dist` | `2` | Minimum distance, in frames, between detected peaks |
| `perc_lo` | `1` | Low percentile for the radial and longitudinal curves |
| `perc_hi` | `99` | High percentile for total, radial, and longitudinal curves |
| `ref_filter_flag` | `true` | Savitzky–Golay smooth the centroid and apex tracks |
| `ref_savgol_window` | `10` | Window length of that filter. The track must be at least this long |
| `ref_savgol_poly` | `4` | Polynomial order of that filter |
| `save_plots` | `true` | Write the derived-curve figure and the flow–area loop figure |
| `save_heatmap` | `true` | Write velocity histogram heatmaps |
| `verbose` | `true` | Print per-file progress. A progress bar is shown when this is `false` |

### Cardiac cycles

Cycles come from `RWaveTime`. A file with no `RWaveTime` dataset is appended to `save_dir/errors/no_rtime_chunk{chunk_index}.pkl` and skipped. Fewer than two R times, or no R–R interval that contains frames, is recorded in `save_dir/errors/error_filelist_chunk{chunk_index}.pkl`.

Frame times are `frame_index * (1000 / frame_rate)` milliseconds, over the working length (`nframes - 2`). For each consecutive pair of R times `R1`, `R2`:

- systole runs from `R1` to `R1 + rr_sys_ratio * (R2 - R1)`
- diastole runs from that instant to `R2`
- an interval that contains no frame is dropped
- a cycle is `complete` when both R times fall inside the video time span

Flow–area loops use complete cycles only. Peak metrics use every cycle that kept both a systolic and a diastolic frame range.

### What is measured

Reference points come from the inner mask. The centroid is the centroid of the largest connected component. The vertex is that component's topmost pixel (smallest row index), which is the apex when the apex is at the top of the frame. Both tracks are Savitzky–Golay smoothed when `ref_filter_flag` is true. For a ventricle the long axis is the unit vector from that vertex toward the centroid. For an atrium the same vector runs from the same-side ventricular centroid (`rv` for `ra`, `lv` for `la`) toward the atrial centroid, and the radial projection is then multiplied by −1 so the sign convention matches the ventricles. Radial is the in-plane direction perpendicular to the long axis.

Velocity inside the chamber mask is summarized per frame:

- `tot` is the magnitude percentile `perc_hi`
- `rad` and `long` are signed projections, summarized by `perc_hi` and `perc_lo`

Ventricles are also split into `base`, `mid`, and `apex`: pixels whose distance from the apex vertex is in the outer, middle, or inner third of the maximum distance that frame. Atria are `global` only.

Those percentile curves are smoothed and differentiated.

- Velocity peaks use a curve smoothed with `vel_sf`.
- Acceleration is the time derivative of a curve smoothed with the derivative fraction. Power is that signed velocity times acceleration.
- For `tot`, systole is the maximum of the high-percentile curve. For `rad` and `long`, systole is taken on the low-percentile curve with the sign flipped, so a negative projection is a positive systolic peak. Cycle aggregates of radial and longitudinal velocity are absolute values.
- Within systole the code picks `s`. Diastole is split into the first two thirds (`e`) and the last third (`a`).
- On the acceleration and power traces, the positive peak in each of those windows is the maximum from the previous anchor up to that velocity peak. The negative peak is the first local minimum after that maximum, ending at the next velocity peak.

Across cycles, each number is stored three ways: the value with the largest magnitude (`peak`), the mean, and the median.

Chamber area is the inner-mask pixel count times `pixel_spacing` squared (cm² when units were converted). The global loop figure plots that area against a composite velocity curve (low percentile during systole, high percentile otherwise) and records the absolute enclosed area of each complete cycle, counting every lobe of a self-intersecting loop. Area max and area min are the extremes of the smoothed area curve on those same cycles.

gCNR is `1` minus the overlap of the echo-brightness histograms of the wall and the cavity (Rodriguez-Molares). Wall pixels are the chamber mask outside the inner mask. Cavity pixels are the inner mask outside the chamber mask. A frame with fewer than 20 pixels in either region is skipped. The CSV gets the mean and median of the per-frame values and one pooled value. The per-frame series stays in the pickle.

Background velocity is the magnitude of `flow` inside `bkgd`, pooled over the working frames. The CSV gets the mean, median, min, and max. The same four numbers are written onto every label of a clip.

A failure while computing reference points or percentile curves leaves the pickle unwritten, so the next run tries that label again. A failure inside one segment, the gCNR, the background stats, or the loop analysis fills the affected columns with NaN and still writes the pickle. Those NaNs stay in place until `recalculate` is true.

### Outputs

For each label, files land under `save_dir/{label}_derived/`.

```text
save_dir/
  rv_derived/
    pkl_files/{stem}_rv_derived_data.pkl
    plots/{stem}_{segment}_rv_derived.png
    plots/{stem}_global_rv_flow_area_loops.png
    plots/{stem}_{segment}_rv_velocity_metadata_total_3dhist.png
    plots/{stem}_{segment}_rv_velocity_metadata_radlong_3dhist.png
    csv/rv_derived_data.csv
  errors/
    error_filelist_chunk0.pkl
    no_rtime_chunk0.pkl
```

`{segment}` is `global`, `base`, `mid`, or `apex` for a ventricle, and `global` for an atrium. Heatmaps are written only when `save_heatmap` is true, and the derived and loop figures only when `save_plots` is true.

The pickle holds every scalar column plus a `_details` dict: the cycle frame ranges, per-frame gCNR, per-cycle loop areas, and the area and velocity curves used for the loops. Keys that start with `_` stay in the pickle. The CSV is one row per file, with `Filename` first, and does not include `_details`.

Scalar columns follow these patterns:

| Pattern | Meaning |
| --- | --- |
| `{label}_deriv_sf` | Derivative smoothing fraction actually used |
| `{label}_{segment}_{comp}_{peak\|mean\|median}_{s\|e\|a}_{metric}` | Cycle aggregate. `comp` is `tot`, `rad`, or `long`. `metric` is `velocity`, `accel_pos`, `accel_neg`, `pwr_pos`, or `pwr_neg` |
| `{label}_{segment}_{comp}_n_cycles` | Cardiac cycles included in that peak summary |
| `{label}_global_{comp}_loop_area_{mean\|max\|median}` | Enclosed flow–area loop area of complete cycles |
| `{label}_global_{comp}_n_loops` | Complete cycles with a finite loop area |
| `{label}_global_area_max_{mean\|max\|median}` | Max inner area on each complete cycle |
| `{label}_global_area_min_{mean\|min\|median}` | Min inner area on each complete cycle |
| `{label}_global_area_n_cycles` | Complete cycles used for area |
| `{label}_gcnr_frame_mean`, `{label}_gcnr_frame_median`, `{label}_gcnr_pooled` | Echo gCNR of wall versus cavity |
| `bkgd_velocity_mag_{mean\|median\|min\|max}` | Background velocity magnitude |

Velocity units follow `units_converted`: cm/s, cm/s², and cm²/s³ when the HDF5 flow was scaled, otherwise pixel/frame and the matching pixel units. Loop area is in (cm²)·(cm/s) when units were converted.

### Calling it from Python

```python
from OF_analysis_v6_WASE import aggregate_pkl, analyze_hdf5_folder, load_analysis_config

cfg = load_analysis_config("analysis_config.json")
analyze_hdf5_folder(**cfg)
aggregate_pkl(cfg["label_list"], cfg["save_dir"])
```

`OpticalFlowDataset(path)` opens one HDF5 file. Call `close()` when finished. `get_echo()`, `get_mask(label)`, and `get_velocity(label)` return arrays. `get_chamber_area(label)` returns the inner area per working frame.

## Parallel runs

Both scripts split one list with `numpy.array_split` and run a single `chunk_index`.

1. Set `nchunks` to the number of workers.
2. Start one process per chunk, each with the same config except `chunk_index` (`0` through `nchunks - 1`).
3. For `calculate_OF.py`, the chunks are slices of `os.listdir(dcm_folder)` after the optional basename filter.
4. For the analysis script, the chunks are slices of the sorted HDF5 paths, or of `subset_list` when that key is set.

Each analysis process also calls `aggregate_pkl` when it exits, so a CSV written by an early worker only contains the pickles that exist at that moment. After every chunk has finished, run the analysis command once more with `recalculate` false. Existing pickles are skipped, and the CSV is rewritten from the full pickle directory. `error_filelist_chunk{index}.pkl` and `no_rtime_chunk{index}.pkl` are per chunk, so keep the chunk index in mind when collecting failures.
