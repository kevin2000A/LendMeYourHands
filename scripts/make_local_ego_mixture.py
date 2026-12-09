"""Write a single-source mixture for the documented local LeRobot v2.1 layout."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from render_mixture import write_mixture


def use_skel_filters(root, source, validation, *, required):
    sidecars = sorted((root / "data").glob("chunk-*/episode_*.skel.json"))
    if not sidecars:
        if required:
            raise FileNotFoundError(f"No episode_*.skel.json filters under {root / 'data'}")
        return
    with (root / "meta/episodes.jsonl").open() as stream:
        episodes = {row["episode_index"] for row in map(json.loads, stream)}
    rows = [json.loads(path.read_text()) for path in sidecars]
    by_episode = {row["episode_index"]: row for row in rows}
    if set(by_episode) != episodes or len(by_episode) != len(rows):
        raise ValueError("Expected one SKEL filter per episode in meta/episodes.jsonl")
    for sample in validation:
        starts = by_episode[sample["episode_index"]]["valid_start_ranges"]
        if not starts:
            raise ValueError(f"Validation episode {sample['episode_index']} has no admissible SKEL window")
        sample["frame_index"] = starts[0][0]
    index = root / "meta/skel_index"
    index.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=index, delete=False) as staged:
        for episode in sorted(by_episode):
            staged.write(json.dumps(by_episode[episode], separators=(",", ":")) + "\n")
    Path(staged.name).replace(index / "frame_filter.jsonl")
    source.update(path_index_dir=str(index), require_frame_filter=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing meta, data, videos, text_cache and stats.json")
    parser.add_argument("output", type=Path, help="New mixture JSON path")
    parser.add_argument("--validation-episodes", type=int, nargs="+", required=True,
                        help="Episode indices to hold out, with one validation window per episode")
    parser.add_argument("--skel", action="store_true", help="Read the SKEL columns and apply the episode filters produced by prepare_skel.py")
    parser.add_argument("--skel-filtered", action="store_true", help="Load SKEL labels and require a filter from prepare_skel.py for every episode")
    args = parser.parse_args()
    root = args.root.resolve()
    template = Path(__file__).resolve().parents[1] / "configs/pretrain/ego_mixture.json"
    mixture = json.loads(template.read_text())
    wrist = next(item for item in mixture["datasets"] if item["name"] == "egodex")
    source = {key: wrist[key] for key in (
        "format_version", "embodiment", "control_schema", "modalities", "canonical_adapter",
        "prompt_template", "text_embedding_cache_naming", "context_len", "text_encoder_id",
        "slow_motion_factor", "action_gripper_loss_weight", "action_loss_normalization",
    )}
    source.update(name="local", source_name="local", remote_root=str(root),
                  stats_group="local", local_text_embedding_cache_dir=str(root / "text_cache"))
    validation = [{"dataset": "local", "episode_index": ep, "frame_index": 0} for ep in args.validation_episodes]
    if args.skel or args.skel_filtered:
        use_skel_filters(root, source, validation, required=args.skel_filtered)
        source["canonical_adapter"]["stored_joint_chunks"] = {
            "action_key": "action.skel_joint_position", "action_validity_key": "action.skel_joint_mask",
            "state_key": "observation.skel_joint_position", "state_validity_key": "observation.skel_joint_mask",
        }
    mixture["datasets"] = [source]
    mixture["stats"].update(path=str(root / "stats.json"), groups=["local"])
    mixture["mixture"]["eval_subset"] = {
        "exclude_from_training": "episode",
        "fixed_samples": validation,
    }
    write_mixture(args.output, mixture)


if __name__ == "__main__":
    main()
