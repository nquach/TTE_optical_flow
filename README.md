# Spatial-gradient strain rate

This folder estimates chamber strain rate from echo DICOM cines. Strain rate is the clinical spatial gradient of myocardial velocity (1/s), using dense trajectories and raw DeepFlow. A separate velocity analysis can be run on the same HDF5 files.

Run order:

1. [`calculate_sr.py`](calculate_sr.py) writes HDF5 from DICOM
2. [`sr_analysis.py`](sr_analysis.py) writes strain-rate pickles, plots, and `master_strain_rate.csv`
3. [`OF_analysis.py`](OF_analysis.py) writes velocity results beside those files
4. [`add_trajectories.py`](add_trajectories.py) adds `traj/*` to HDF5 files that do not already have tracks

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

Install DeepFlow if it is not already present:

```bash
pip install deepflow-pytorch @ git+https://github.com/nquach/deepflow_pytorch
```

Dense trajectory extraction uses the local [`idt_echo`](idt_echo/) package in this folder.

`calculate_sr.py` selects CUDA, then MPS, then CPU.

The WASE150 TinyViT SAM weights default to the checkpoint directory in this folder:

```text
2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass/checkpoint_best.pth
```

Override that directory with `--checkpoint`.

## calculate_sr.py

```bash
python calculate_sr.py --dcm-folder DIR --output-folder OUT [--clahe] [--flipLR] [--recalculate] [--nchunks 1] [--chunk-index 0] [--timing]
```

Each `.dcm` file must contain pixel spacing, frame rate, and `RWaveTimeVector`. Missing any of those fields flags the file, records it under `OUT/skipped/skipped_dicoms.txt`, and skips HDF5 writing.

- Pixel spacing: `PhysicalDeltaX` (cm/pixel), otherwise `PixelSpacing` in mm divided by 10
- Frame rate: `CineRate`, otherwise `1000/FrameTime`, otherwise `FrameTimeVector`
- Cardiac gating: `RWaveTimeVector` in milliseconds

`--clahe` applies 3D CLAHE to the whole grayscale stack (`clip_limit=0.01`) so contrast stays continuous in time. Saved `echo` is the raw grayscale clip unless CLAHE is enabled, in which case the CLAHE frames are saved. `--flipLR` flips frames left-right before processing. Existing HDF5 files are skipped unless `--recalculate` is set.

`--nchunks` (default 1) splits the sorted DICOM list into that many chunks, and `--chunk-index` (default 0) selects which chunk this run processes. A normal run with the defaults processes every file.

Dense trajectory extraction solves raw DeepFlow pairs in batches of `--flow-batch` (default 4), then walks those fields through the tracker one frame at a time. `flow_raw` is still written for every pair.

`--timing` prints one line after each processed cine with average time per frame for segmentation, optical flow, trajectory extraction, and total computation. Segmentation time covers RGB conversion of the grayscale clip, SAM inference, and mask cleaning. Total computation starts after the DICOM pixel array is read and metadata checks pass, and stops after trajectories return. It includes grayscale conversion, optional CLAHE and left-right flip, segmentation, optical flow, and trajectories. DICOM read and HDF5 write are excluded. Segmentation, flow, trajectory, and total times all divide by the cine frame count.

Other flags: `--checkpoint`, `--seg-batch` (default 4), `--flow-batch` (default 4), `--compression` (gzip level, default 4; 0 disables compression), `--no-compile-flow`, `--quiet`, `--timing`.

Outputs land in `OUT/hdf5_files/{stem}.hdf5`:

| Dataset | Contents |
| --- | --- |
| `echo` | `(N, H, W)` grayscale, stored as float16 |
| `flow_raw` | `(N-1, H, W, 2)` raw DeepFlow in cm/s, stored as float16 |
| `traj/offsets` | CSR offsets into the concatenated track coordinates |
| `traj/xy` | Track coordinates |
| `traj/start_frame` | First frame of each track |
| `traj/scale` | Track scale |
| `traj/flags` | Track flags; `0` is kept |
| chamber masks | `lv`, `lv_inner`, `la`, `la_inner`, `rv`, `rv_inner`, `ra`, `ra_inner`, `bkgd` |
| `RWaveTime` | R-wave times in ms |

`flow_raw` attributes include `frame_rate`, `nframes`, `pixel_spacing`, `ID`, `HR`, `mode`, `units_converted`, `clahe`, `n_tracks`, and `labels`.

## sr_analysis.py

```bash
python sr_analysis.py --output-folder OUT --labels rv lv ra la [--recalculate] [--nchunks 1] [--chunk-index 0]
```

`--hdf5-folder` overrides the default `OUT/hdf5_files`. Existing `{label}_derived` pickles are skipped unless `--recalculate` is set. `--nchunks` (default 1) and `--chunk-index` (default 0) select one slice of the sorted HDF5 list. When `nchunks` is greater than 1, the run skips `master_strain_rate.csv` and the strain coupling CSV, and writes `errors/error_filelist_chunk{index}.pkl` and `errors/no_rtime_chunk{index}.pkl`. After every chunk finishes, rebuild those CSVs with:

```bash
python sr_analysis.py --output-folder OUT --labels rv lv ra la --aggregate-only
```

The analysis keeps trajectories with `flags == 0` whose origin lies in the named chamber mask (`rv`, `ra`, `lv`, `la`). Inner masks supply apex and centroid reference points. Loaders prefer `flow_raw` and fall back to `flow` when `flow_raw` is absent.

Longitudinal and radial axes: ventricles use apex-to-centroid, atria use the same-side ventricular centroid to the atrial centroid.

Strain rate at each kept tracked point comes from the 2D strain-rate tensor of raw DeepFlow:

- `SRR_xx = du/dx`, `SRR_yy = dv/dy`, `SRR_xy = 0.5 (du/dy + dv/dx)`
- longitudinal SR = `e_L · SRR · e_L`
- radial SR = `e_R · SRR · e_R`
- total SR = principal strain-rate magnitude, signed by local dilatation or shortening

Each frame is summarized by the mean tracked-point strain rate. Empty frames carry forward the previous mean. The mean curve is bidirectional EMA smoothed. EMA span is adaptive: one seventeenth of the mean R-R interval in frames, using `RWaveTime` and frame rate. `--ema-span` default `5` is used only when adaptive span cannot be computed.

Ventricular systolic shortening is negative for total and longitudinal strain rate, so `s` is the systolic minimum and `e`/`a` are diastolic maxima. Ventricular radial strain rate is positive in systole and negative in diastole, so radial `s` is the positive systolic peak and radial `e`/`a` are negative. Peaks `s`, `e`, and `a` are taken from the mean curve after R-wave gating (`--rr-sys-ratio` default `0.333`; diastole split into first 2/3 = `e` and last 1/3 = `a`). Strain-rate `s` is searched from systole start through 3 frames after systole end, clipped to the cycle end. Ventricles are also split into base, mid, and apex by distance from the apex. Atrial total and longitudinal peak picking is inverted relative to the ventricles: `s` is the positive reservoir peak in ventricular systole, and `e`/`a` are the negative conduit and booster peaks. Atrial radial peaks are inverted relative to atrial total and longitudinal peaks: radial `s` is negative in ventricular systole, and radial `e`/`a` are positive.

Strain is the time integral of each smoothed strain-rate curve over one cardiac cycle. Strain is reset to 0 at the cycle start and stored as a fraction. Every chamber and component then uses the same `s`/`e`/`a` strain distances: `s` is the reservoir analog, `e` is the conduit analog, and `a` is the contractile analog.

Positive-peak strain applies to atrial total and longitudinal curves and to ventricular radial curves. The cycle minimum is the most negative strain in the cardiac cycle. The `s` peak is the most positive strain from systole start through the first half of diastole. `s` is that peak minus the cycle minimum. `a` is the median of the flattest 50 ms window in the second half of diastole, minus the cycle minimum. `e` is `s` minus `a`.

Negative-peak strain applies to atrial radial curves and to ventricular total and longitudinal curves. The cycle maximum is the most positive strain in the cardiac cycle. The `s` peak is the most negative strain from systole start through the first half of diastole. `s` is that peak minus the cycle maximum. `a` is the same late-diastolic plateau minus the cycle maximum. `e` is `s` minus `a`.

Peak, mean, and median `s`, `e`, and `a` strain are saved over cardiac cycles for every chamber, segment, and component. Strain plots mark these measurements with dashed lines at the cycle reference, `s` peak, and `a` plateau, and with arrows from the cycle reference to the `s` peak and `a` plateau. Existing `{label}_derived` pickles are skipped unless `--recalculate` is set.

Each chamber and segment also stores `rl` ratios: `|radial| / |longitudinal|` at that component’s own `s`/`e`/`a` peak, then mean and median over cycles. Ratios use magnitudes. The same `rl` measurement is saved for strain-rate peaks and for strain `s`/`e`/`a` distances.

Coupling ratios are `|ventricle| / |atrium|` for `rv/ra` and `lv/la`, using the global-segment `s`/`e`/`a` values of each component. Strain-rate coupling and strain coupling are both saved, per cycle, then mean and median. Area-rate and other area metrics are not computed.

Plots are `{stem}_{segment}_{label}_strain_rate.png`. Each figure has two rows: strain rate on top and strain on the bottom, with total, radial, and longitudinal columns. Titles use those whole words and omit `mean`. The master CSV has one row per file, label, segment, and component, with columns:

`Filename`, `label`, `method`, `curve_summary`, `segment`, `component`, `n_cycles`, `peak`/`mean`/`median` of `s`/`e`/`a` strain rate, `peak`/`mean`/`median` of `s`/`e`/`a` strain, and mean/median `rl` ratios for strain rate and strain. The segment `rl` values are repeated on each component row for that segment.

Outputs:

```text
OUT/
  hdf5_files/
  {label}_derived/pkl_files/
  {label}_derived/plots/
  master_strain_rate.csv
  sr_coupling_derived/pkl_files/
  sr_coupling_derived/csv/sr_coupling_derived_data.csv
```

## OF_analysis.py

```bash
python OF_analysis.py --output-folder OUT --labels rv lv ra la [--recalculate] [--nchunks 1] [--chunk-index 0]
```

This analyzes dense `flow_raw` inside the chamber masks, or `flow` when `flow_raw` is absent. Working length is the flow array's first dimension. Masks may be 3D or 4D. Existing `{label}_velocity_derived` pickles are skipped unless `--recalculate` is set. `--nchunks` (default 1) and `--chunk-index` (default 0) select one slice of the HDF5 list. When `nchunks` is greater than 1, the run skips the velocity and coupling CSVs and writes `errors/error_filelist_velocity_chunk{index}.pkl` and `errors/no_rtime_velocity_chunk{index}.pkl`. After every chunk finishes, rebuild those CSVs with:

```bash
python OF_analysis.py --output-folder OUT --labels rv lv ra la --aggregate-only
```

The velocity pipeline uses R-wave gating (`--rr-sys-ratio` default `0.333`), the same apex/centroid long-rad split, p99/p1 curves (`--perc-hi` 99, `--perc-lo` 1), `s`/`e`/`a` velocity, acceleration, and power peaks, normalized area rate, flow-area loops, gCNR, background velocity, and `rv/ra` plus `lv/la` coupling. Coupling ratios are ventricle over atrium, per cycle, then mean and median. Saved cycle velocities are the median across cycles.

Defaults: `--vel-sf 0.5`, `--deriv-sf 0.25`, `--deriv-harmonics 6`. `--deriv-harmonics` sets the derivative cutoff to that many times the heart rate. Velocity curves use `--vel-sf`. Total velocity peaks take the systolic maximum. Radial and longitudinal systolic peaks take the minimum of the p1 curve.

Atrial normalized area-rate peaks are inverted: `s` is the most positive peak in ventricular systole, and `e`/`a` are the negative peaks in early and late diastole.

Outputs are written separately so the strain-rate results stay in place:

```text
OUT/
  {label}_velocity_derived/pkl_files/
  {label}_velocity_derived/plots/
  {label}_velocity_derived/csv/{label}_velocity_derived_data.csv
  coupling_derived/pkl_files/
  coupling_derived/csv/coupling_derived_data.csv
```

## add_trajectories.py

```bash
python add_trajectories.py --hdf5-folder /Volumes/DockSSD/research/RVENet/hdf5_files/merged
```

This reads saved `echo` frames, computes dense trajectories, and writes `traj/*` back into each HDF5 file. Existing `echo`, `flow`/`flow_raw`, masks, and `RWaveTime` are preserved. When saved flow matches the echo clip, `flow_raw` is preferred and `flow` is used when `flow_raw` is absent. Those fields are converted from cm/s to pixels with `pixel_spacing` and `frame_rate` when `units_converted` is true, then tracked one frame at a time. Legacy `flow` with shape `(N, H, W, 2)` uses the first `N-1` fields. DeepFlow is recomputed when saved flow is missing or unusable. `--recompute-flow` ignores saved flow and always recomputes DeepFlow. Files that already contain `traj` are skipped unless `--recalculate` is set. Logs go to a sibling `traj_update/` folder, or to `--log-dir`. `--device` defaults to `auto`. `--flow-batch` (default 4) solves DeepFlow pairs in batches on the recompute path; tracking still advances one frame at a time. `--nchunks` (default 1) and `--chunk-index` (default 0) select one slice of the sorted HDF5 list. When `nchunks` is greater than 1, the chunk summary is written to `summary_chunk{index}.txt`.
