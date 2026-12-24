# Spatial-gradient strain rate

Two-script pipeline that estimates chamber strain rate from echo DICOM cines. Strain rate is the clinical spatial gradient of myocardial velocity (1/s), using dense trajectories and raw DeepFlow.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
pip install -e /Volumes/DockSSD/research/IDT
```

Install DeepFlow before IDT if it is not already present:

```bash
pip install deepflow-pytorch @ git+https://github.com/nquach/deepflow_pytorch
```

The WASE150 TinyViT SAM weights default to:

```text
/Volumes/DockSSD/research/TTE_optical_flow/2D-SAM_vitT_encoderdecoder_vanilla_noprompt_WASE150multiclass/checkpoint_best.pth
```

Override that directory with `--checkpoint`.

## Part 1: calculate_sr.py

```bash
python calculate_sr.py --dcm-folder DIR --output-folder OUT [--clahe] [--flipLR] [--recalculate]
```

Each `.dcm` file must contain pixel spacing, frame rate, and `RWaveTimeVector`. Missing any of those fields flags the file, records it under `OUT/skipped/skipped_dicoms.txt`, and skips HDF5 writing.

- Pixel spacing: `PhysicalDeltaX` (cm/pixel), otherwise `PixelSpacing` in mm divided by 10
- Frame rate: `CineRate`, otherwise `1000/FrameTime`, otherwise `FrameTimeVector`
- Cardiac gating: `RWaveTimeVector` in milliseconds

`--clahe` applies 3D CLAHE to the whole grayscale stack (`clip_limit=0.01`) so contrast stays continuous in time. Saved `echo` is the raw grayscale clip unless CLAHE is enabled, in which case the CLAHE frames are saved.

Outputs land in `OUT/hdf5_files/{stem}.hdf5`:

| Dataset | Contents |
| --- | --- |
| `echo` | `(N, H, W)` grayscale, raw or CLAHE |
| `flow_raw` | `(N-1, H, W, 2)` raw DeepFlow in cm/s |
| `traj/*` | CSR dense trajectories |
| chamber masks | `lv`, `lv_inner`, `la`, `la_inner`, `rv`, `rv_inner`, `ra`, `ra_inner`, `bkgd` |
| `RWaveTime` | R-wave times in ms |

## Part 2: sr_analysis.py

```bash
python sr_analysis.py --output-folder OUT --labels rv lv ra la
```

The analysis keeps flow vectors and trajectories that originate in the named chamber mask (`rv`, `ra`, `lv`, `la`), not the `*_inner` cavity masks. Inner masks supply apex and centroid reference points. Tracks are kept if they pass IDT validity checks; camera-motion rejection is not applied. Loaders prefer `flow_raw` and fall back to `flow` when `flow_raw` is absent.

Longitudinal and radial axes follow `OF_analysis_v6_WASE.py`: ventricles use apex-to-centroid, atria use the same-side ventricular centroid to the atrial centroid.

Strain rate at each kept tracked point comes from the 2D strain-rate tensor of raw DeepFlow:

- `SRR_xx = du/dx`, `SRR_yy = dv/dy`, `SRR_xy = 0.5 (du/dy + dv/dx)`
- longitudinal SR = `e_L · SRR · e_L`
- radial SR = `e_R · SRR · e_R`
- total SR = principal strain-rate magnitude, signed by local dilatation or shortening

Each frame is summarized by the mean tracked-point strain rate. Empty frames carry forward the previous mean. The mean curve is spectrally smoothed with `--vel-sf` default `0.25`, then Savitzky-Golay smoothed with `--savgol-window` default `11` and `--savgol-poly` default `4`.

Ventricular systolic shortening is negative for total, radial, and longitudinal strain rate. Peaks `s`, `e`, and `a` are taken from the mean curve after R-wave gating (systole = first 1/3 of RR, diastole split into first 2/3 = `e` and last 1/3 = `a`). Ventricles are also split into base, mid, and apex. Atrial peak picking is inverted relative to the ventricles: `s` is the positive reservoir peak in ventricular systole, and `e`/`a` are the negative conduit and booster peaks.

Outputs:

```text
OUT/
  hdf5_files/
  {label}_derived/pkl_files/
  {label}_derived/plots/
  master_strain_rate.csv
```

## Raw-flow velocity analysis: OF_analysis.py

```bash
python OF_analysis.py --output-folder OUT --labels rv lv ra la
```

This ports `OF_analysis_v6_WASE.py` onto the autostrain HDF5 files. It analyzes dense `flow_raw` inside the chamber masks rather than tracked points, or `flow` when `flow_raw` is absent. Working length is the flow array's first dimension. Masks may be 3D or 4D.

The analysis keeps the original velocity pipeline: R-wave gating, apex/centroid long-rad split, p99/p1 curves, `s`/`e`/`a` velocity, acceleration, and power peaks, normalized area rate, flow-area loops, gCNR, background velocity, and `rv/ra` plus `lv/la` coupling. Saved cycle velocities are the median across cycles. Atrial velocity peaks use the original optical-flow convention.

Outputs are written separately so the strain-rate results stay in place:

```text
OUT/
  {label}_velocity_derived/pkl_files/
  {label}_velocity_derived/plots/
  {label}_velocity_derived/csv/{label}_velocity_derived_data.csv
  coupling_derived/pkl_files/
  coupling_derived/csv/coupling_derived_data.csv
```

## Add trajectories to existing HDF5 files: add_trajectories.py

```bash
python add_trajectories.py --hdf5-folder /Volumes/DockSSD/research/RVENet/hdf5_files/merged
```

This reads saved `echo` frames, computes dense trajectories, and writes `traj/*` back into each HDF5 file. Existing `echo`, `flow`, masks, and `RWaveTime` are preserved. Files that already contain `traj` are skipped unless `--recalculate` is set. Logs go to a sibling `traj_update/` folder.
