# Data

## Egocentric corpus

`configs/pretrain/ego_mixture.json` has one entry per subset, named after its source. A source in the paper
can span several entries.

| Entries | Source in the paper | Processed hours |
| --- | --- | ---: |
| `EgoStandard`, `EgoStandard-body` | EgoStandard | 7,375.7 |
| `egoverse_aria`, `egoverse_scale`, `egoverse_lightwheel`, `egoverse_mecka`, `egoverse_microagi` | EgoVerse | 4,047.0 |
| `genhumanego` | Gen-HumanEgo | 1,659.0 |
| `openaoe_30hz_video512` | OpenAoE | 1,494.4 |
| `egocentric10k` | Egocentric-10K | 1,085.4 |
| `egodex` | EgoDex | 772.2 |
| `egopro_body156_joint_eef` | EgoPro | 702.5 |
| `ego4d` | Ego4D | 364.2 |

Hours are per source after filtering, 17,500.3 in total. We do not split them across entries, since that split
depends on how each source is released.

All sources supply wrist and gripper targets. `EgoStandard-body` and `egopro_body156_joint_eef` also carry arm
joint angles through `canonical_adapter.stored_joint_chunks`. Valid absolute angles in radians supervise the
32 future action targets, and the current left and right arm angles enter the 80-dimensional proprioceptive
state at indices 0 to 6 and 40 to 46. Missing angles are masked per joint.

The released sources store only future angles. With 30 Hz rows and 60 Hz targets, the second target of the
preceding row falls at the current time, so the reader uses it as the current angle within the same clean
segment. At an episode boundary the current angles stay masked while valid future targets still supervise
the action. To store current labels explicitly, set `state_key` and `state_validity_key` in
`stored_joint_chunks`.

### Video-only sources

Ego4D and Egocentric-10K are released as plain video. We segment the hands with SAM3, reconstruct world-space
MANO hands and camera trajectories with HaWoR, undistort the frames to a pinhole camera with a 100 degree
horizontal field of view and cut the result into 25.6 second windows. A window is dropped if a wrist moves
faster than 3 m/s or if the two hand boxes overlap by at least half of the smaller box. Subtasks are labeled
with a vision-language model. Of 13.7k raw hours, 8.1k are reconstructed and 1.45k are kept, about a tenth of
the retention of the other sources. After this step they go through the same adapter and action frame as
every other source.

## Released annotations

Due to upstream dataset licensing terms, our public Hugging Face dataset
[`kevin0002/LendMeYourHands-data`](https://huggingface.co/datasets/kevin0002/LendMeYourHands-data)
currently provides processed annotations for **OpenAoE** (`openaoe/`) and **Gen-HumanEgo** (`genhumanego/`).
We sincerely thank the **InclusionAI / OpenAoE team** and the **GenRobot / Gen-HumanEgo team** for openly
sharing their egocentric datasets under licenses that permit derived annotations. Processed annotations for the
remaining egocentric sources in the mixture are pending upstream license confirmation.

No raw videos, MCAP containers, depth streams, or MANO meshes are redistributed. Each subset stores compact
per-frame state (`observation.state [20]`, `observation.state_mask`), camera trajectories (`world_from_camera`,
`camera_valid`), exact upstream frame alignment keys, per-recording camera calibration, sanitized subtask metadata
(`episodes.jsonl`, `tasks.jsonl`), quality filters (`frame_filter.jsonl`), and normalization statistics
(`stats.json`), under its own subdirectory `LICENSE`.

| Subset | `ego_mixture.json` entry | Upstream media source | Subset license |
| --- | --- | --- | --- |
| `openaoe/` | `openaoe_30hz_video512` | [`inclusionAI/OpenAoE-2000h`](https://huggingface.co/datasets/inclusionAI/OpenAoE-2000h) (v1 + v2) | Open-AoE Dataset License v1.0 |
| `genhumanego/` | `genhumanego` | [`genrobot2025/Gen-HumanEgo`](https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo) (`camera2`) | CC BY-SA 4.0 |

Download the annotations package (or a single subset via `--include`) and materialize training directories with
`scripts/materialize_annotations.py`, which reconstructs bit-exact 60 Hz H32 frozen-camera action chunks via
`FrozenEgoTrajectory`, embeds `camera_intrinsics` Parquet schema metadata, and deterministically aligns and
renders the training videos from your local download of each official upstream dataset.

```bash
hf download kevin0002/LendMeYourHands-data \
  --repo-type dataset --local-dir data/ego_annotations

# OpenAoE (512x288 aspect-preserving letterboxed 30 Hz H.264 + 12-06 wrist-outlier filter)
python scripts/materialize_annotations.py openaoe \
  --annotations-dir data/ego_annotations/openaoe \
  --upstream-dir <UPSTREAM_OPENAOE_2000H_DIR> \
  --output-dir data/ego/openaoe_30hz_video512 \
  --workers 8

# Gen-HumanEgo (100-deg 512x416 pinhole rectified from camera2 MCAP H.264; requires `pip install mcap mcap-protobuf-support`)
python scripts/materialize_annotations.py genhumanego \
  --annotations-dir data/ego_annotations/genhumanego \
  --upstream-dir <UPSTREAM_GENHUMANEGO_DIR> \
  --output-dir data/ego/genhumanego \
  --workers 8
```

Pass `--annotations-only` instead of `--upstream-dir` to reconstruct only the expanded Parquets, `meta/`, and
`path_index/` without decoding upstream videos. Generate `text_cache/` embeddings for `meta/tasks.jsonl` (see
**Text embeddings** below) and merge each subset's `stats.json` group into `data/ego/stats.json` before rendering
a mixture with `scripts/render_mixture.py`.

## Paths

For the eight-source recipe, put each of the 13 entries in its own directory named exactly as in the table,
with the joint, camera and normalization metadata for the data you prepared. One entry looks like this.

```text
data/ego/
  stats.json                        # normalization groups for all selected entries
  egopro_body156_joint_eef/
    meta/                           # info.json, episodes.jsonl, tasks.jsonl
    data/                           # LeRobot episode Parquet files
    videos/                         # videos used by these episodes
    text_cache/                     # task embeddings
    path_index/                     # path_index.jsonl and frame_filter.jsonl
```

Use dataset-relative Parquet and video paths in `path_index.jsonl`. The two EgoStandard entries use
`meta/camera_intrinsics_overlay.json`. Entries with their own statistics name the file in the mixture
template, and the group names in the top-level `stats.json` match `stats.groups` in that template. Render the
mixture against your directory.

```bash
python scripts/render_mixture.py configs/pretrain/ego_mixture.json data/ego/mixture.json --data-root data/ego
```

For object storage, keep videos and episode data under `$WAM_EGO_REMOTE/<entry>/` and the companion files
under `$WAM_EGO_LOCAL/<entry>/`. Set `WAM_PETREL_CONF` and `WAM_PETREL_CONF_EGOSTANDARD` to your client
configurations, which may be the same file, and run the same command without `--data-root`.

The released mixture holds out 1,000 validation windows by source. In new runs the sampler reserves whole
recordings for validation before it picks training windows. Clips belong to the same recording when they share
a source locator. When the index has no locator, the dataset root and source episode ID are used instead.

## Preparing your own data

The local example uses 30 Hz egocentric RGB, per-frame wrist poses and gripper opening, camera calibration and
task instructions. Put each recording in its own episode and use the same absolute dataset path on every node.

```text
my_ego/
  meta/info.json
  meta/tasks.jsonl
  meta/episodes.jsonl
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.rgb/episode_000000.mp4
  text_cache/task_000000.t5_len128.wan22ti2v5b.pt
  stats.json
```

**Metadata.** Use LeRobot v2.1. `tasks.jsonl` lists `task_index` and `task`, and `episodes.jsonl` lists
`episode_index`, `length` and `tasks`. Give clips from one recording the same stable `source_locator`.
`info.json` declares `fps: 30`, the features and their shapes, and the RGB feature with `dtype: video`,
height, width and channels. It also needs the action grid below.

```json
"relative_chunk_contract": {
  "horizon": 32, "source_fps": 30, "action_fps": 60, "values_normalized": false,
  "action_semantics": "wam.frozen_ego_chunk_start/v1", "reference": "current_ego_camera_frozen_at_chunk_start"
}
```

**Parquet rows.** Each row matches one MP4 frame. Shapes exclude the row axis.

| Field | Shape and meaning |
| --- | --- |
| `frame_index`, `timestamp`, `task_index` | frame index from zero, time in seconds, instruction ID |
| `observation.state`, `observation.state_mask` | `[20]` floats and booleans. Left then right hand, each with XYZ in metres in that frame's camera, the first two rotation matrix columns and gripper opening |
| `world_from_camera`, `camera_valid` | row-major 4×4 camera-to-world pose and a per-frame boolean |
| `action`, `action_mask` | `[32,14]` floats and booleans. For each future 60 Hz step and each hand, XYZ offset and rotation vector in the chunk-start camera, then the future gripper value |
| `ego_coordinate_semantics` | the string `wam.frozen_ego_chunk_start/v1` |
| optional SKEL columns for `--skel` | `observation.skel_joint_position` and `observation.skel_joint_mask` of shape `[14]`, `action.skel_joint_position` and `action.skel_joint_mask` of shape `[32,14]`. Absolute angles in radians, left arm first |

Store the pinhole intrinsics of the MP4 pixels in the Parquet schema metadata under `camera_intrinsics`, as JSON
keyed by `observation.images.rgb`. The entry holds `K` as nine row-major numbers, `width`, `height`,
`pixel_domain: observation.images.rgb` and `matrix_order: row_major`.

**Action chunks.** Build them one episode at a time with `FrozenEgoTrajectory(state, state_mask,
world_from_camera, camera_valid, source_fps=30).chunks(anchors)` from `src/wam/datasets/frozen_ego_action.py`.
Pass the exclusive segment ends if an episode has cuts. The training adapter computes the final per-frame
camera wrist targets from the retimed states and keeps the stored gripper and joint targets.

**Text embeddings.** Build a WAM with `cfg.model.load_text_encoder = True` and encode each distinct task with
the Wan tokenizer and T5 encoder. The code below writes the file for task ID zero.

```python
prompt = f"A video recorded from a human's point of view executing the following instruction: {task}"
context, mask = model.encode_prompt(prompt)
torch.save({"context": context[0].cpu(), "mask": mask[0].cpu()},
           root / "text_cache" / "task_000000.t5_len128.wan22ti2v5b.pt")
```

Name each file with the six-digit task ID. The embedding is `[128,4096]` and the mask is `[128]`. Create
`text_cache/` before writing.

**Statistics.** Pick the validation episodes first. Then fit statistics on valid training cells after the
loader's coordinate transform, leaving out every clip of each held-out recording.
`relative_stat_windows` in `src/wam/datasets/per_frame_ego_action.py` returns the exact state, action and
validity tensors. Write `stats.json` with `normalization_contract: wam.camera_chunk_affine/v1`,
`action_semantics: wam.per_frame_ego_chunk_start/v1` and `groups.local`. Its `state` and `action` objects
each hold `affine_scale` and `affine_offset` for `normalized = value * scale + offset`, with shape `[80]` for
state and `[32,80]` for action. Scales must be positive. Use scale 1 and offset 0 for masked dimensions.
Validation uses the same training statistics.

**Mixture.** With episode 3 held out and at least one other training episode, build the mixture and read one
window to check it.

```bash
python scripts/make_local_ego_mixture.py data/my_ego data/ego/mixture.json --validation-episodes 3
python -m wam.datasets.petrel_direct_lerobot_loader --dataset-config data/ego/mixture.json --index 0 --with-video
```

To generate the joint columns from a body recording, follow [skel.md](skel.md) and pass `--skel-filtered`, which
requires a filter for every episode. Pass `--skel` for joint columns you computed yourself.
