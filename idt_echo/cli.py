"""Command-line interface for extraction and GIF visualization."""

from __future__ import annotations

import argparse
from pathlib import Path

from idt_echo.config import IDTConfig
from idt_echo.extract import extract_trajectories
from idt_echo.io import load_trajectories, save_trajectories
from idt_echo.viz import visualize_gifs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="idt-echo")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Extract improved dense trajectories from a DICOM cine")
    extract.add_argument("dicom")
    extract.add_argument("-o", "--output", required=True)
    extract.add_argument("--device", default="auto")
    extract.add_argument("--start", type=int, default=0)
    extract.add_argument("--end", type=int, default=None)
    extract.add_argument("--length", type=int, default=15)
    extract.add_argument("--stride", type=int, default=5)
    extract.add_argument("--keep-flow", action="store_true")
    extract.add_argument("--compile-flow", action="store_true")
    extract.add_argument("--flow-batch", type=int, default=4)

    viz = sub.add_parser("viz", help="Write trajectory and flow GIFs")
    viz.add_argument("tracks")
    viz.add_argument("dicom")
    viz.add_argument("--gif-dir", required=True)
    viz.add_argument("--stride", type=int, default=10)
    viz.add_argument("--max-frames", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "extract":
        config = IDTConfig(
            start_frame=args.start,
            end_frame=args.end,
            track_length=args.length,
            min_distance=args.stride,
            keep_flow=args.keep_flow,
        )
        tracks = extract_trajectories(
            args.dicom,
            device=args.device,
            config=config,
            compile_flow=args.compile_flow,
            progress=True,
            flow_batch=args.flow_batch,
        )
        save_trajectories(tracks, args.output, save_flow=args.keep_flow)
        print(f"wrote {args.output} with {tracks.n_tracks} tracks on {tracks.attrs.get('device')}")
        return

    tracks = load_trajectories(args.tracks)
    paths = visualize_gifs(
        tracks,
        args.dicom,
        Path(args.gif_dir),
        stride=args.stride,
        max_frames=args.max_frames,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
