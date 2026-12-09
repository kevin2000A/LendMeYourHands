"""Fit body22 recordings to SKEL and attach the arm labels to WAM episodes."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("fit", help="Fit a recording on its 30 Hz training clock")
    fit.add_argument("input", type=Path, help="A body MCAP or a prepared body22 NPZ")
    fit.add_argument("--source", required=True, choices=("egopro", "egostandard-body"))
    fit.add_argument(
        "--model-dir", type=Path, required=True, help="Directory containing skel_male.pkl and skel_female.pkl"
    )
    fit.add_argument("--output", type=Path, required=True, help="New fit NPZ")
    fit.add_argument("--device", default="cuda:0")
    fit.add_argument("--batch-frames", type=int, default=4096)
    fit.add_argument("--adam-steps", type=int, default=800)
    fit.add_argument("--lbfgs-steps", type=int, default=200)
    fit.add_argument(
        "--allow-missing-lower-bones",
        action="store_true",
        help="Omit wholly unobserved lower-body bones during shape calibration (enabled for EgoStandard-body)",
    )

    label = commands.add_parser("label", help="Write a labeled Parquet episode and its valid training starts")
    label.add_argument("--fit", type=Path, required=True, help="Output of the fit command")
    label.add_argument("--episode", type=Path, required=True, help="Input per-episode EEF Parquet")
    label.add_argument(
        "--output", type=Path, required=True, help="New episode_NNNNNN.parquet in the prepared dataset"
    )
    align = label.add_mutually_exclusive_group()
    align.add_argument(
        "--first-frame", type=int, default=0, help="Recording carrier index of episode row zero (default 0)"
    )
    align.add_argument(
        "--frame-column", help="Integer column of recording-wide 30 Hz carrier indices, one per episode row"
    )
    label.add_argument(
        "--base-filter",
        type=Path,
        help="Existing frame_filter.jsonl whose retained episode windows must also be respected",
    )
    args = parser.parse_args()

    if args.command == "label":
        from wam.preprocessing.skel.labels import write_episode

        write_episode(
            args.fit, args.episode, args.output, args.first_frame, args.frame_column, args.base_filter
        )
        return

    from wam.preprocessing.skel.body import read_mcap
    from wam.preprocessing.skel.fitting import fit_recording

    if args.output.exists():
        raise FileExistsError(args.output)
    allow_missing = args.source == "egostandard-body" or args.allow_missing_lower_bones
    if args.input.suffix.lower() == ".mcap":
        native = read_mcap(args.input, args.source, allow_missing_lower_bones=allow_missing)
    elif args.input.suffix.lower() == ".npz":
        keys = (
            "world_joint_positions_m",
            "world_from_joint_rotation",
            "body_joint_valid",
            "native_parent_frame_bone_offsets_m",
            "source_frame_index",
            "timestamp_ns",
        )
        with np.load(args.input, allow_pickle=False) as record:
            native = {key: record[key] for key in keys}
    else:
        parser.error("fit expects a .mcap recording or a .npz body22 recording")
    fitted = fit_recording(
        native,
        args.model_dir,
        allow_missing_lower_bones=allow_missing,
        device=args.device,
        batch_frames=args.batch_frames,
        adam_steps=args.adam_steps,
        lbfgs_steps=args.lbfgs_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **fitted)
    print(f"Wrote {args.output} ({len(fitted['q'])} frames, {fitted['model_branch'].item()} model)")


if __name__ == "__main__":
    main()
