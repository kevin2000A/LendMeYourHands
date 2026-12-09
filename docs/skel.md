# SKEL arm labels

These steps fit the 22 body joints of one EgoPro or EgoStandard-body recording and attach its arm angles to each
matching end-effector episode. Every Parquet row gets the current angles and 32 future targets, and an episode
filter tells the sampler which start frames it may use.

## Set up the fitter

Register for the [official SKEL download](https://skel.is.tue.mpg.de/download), accept its license and put the
v1.1 male and female parameter files directly in `checkpoints/skel/`.

```text
checkpoints/skel/
  skel_male.pkl
  skel_female.pkl
```

Then install the upstream SKEL code from the repository root.

```bash
git clone https://github.com/MarilynKeller/SKEL.git third_party/SKEL
git -C third_party/SKEL checkout c32cf16581295bff19399379efe5b776d707cd95
python -m pip install 'numpy==1.26.4' 'scipy==1.15.3' pyarrow mcap==1.7.0 mcap-protobuf-support==0.6.0
export PYTHONPATH="$PWD/src:$PWD/third_party/SKEL${PYTHONPATH:+:$PYTHONPATH}"
```

## Fit a recording

Download a body MCAP from [EgoPro](https://huggingface.co/datasets/LightwheelAI/EgoPro) or
[EgoStandard](https://huggingface.co/datasets/LightwheelAI/EgoStandard). Fit each complete recording once, so
all of its clips share the same shape, alignment and angle initialization.

```bash
python scripts/prepare_skel.py fit data/raw/recording.mcap \
  --source egopro --model-dir checkpoints/skel --output outputs/skel/recording.npz
```

Use `--source egostandard-body` for EgoStandard-body. For that source, recordings below 45 fps keep all frames
with timestamps scaled to a nominal 30 Hz clock, 60 fps recordings keep the even camera frames, and recordings
from 45 up to 60 fps are excluded. EgoPro keeps the original head-camera frame IDs and timestamps. Source quality
flags decide which observations are fitted. If an EgoPro recording has no valid lower-body bones, pass
`--allow-missing-lower-bones` to calibrate from the observed bones. EgoStandard-body always uses this setting.

The fitter calibrates ten shape coefficients and an alignment for both model branches and keeps the branch with
the lower rest-position error. It then fits 46 pose coordinates and the root translation in batches of up to
4,096 frames, with 800 Adam steps and up to 200 L-BFGS iterations. `--device` picks the device and defaults to
`cuda:0`.

For your own capture, pass a body22 `.npz` on the 30 Hz training clock instead of the MCAP. Use native joint
frames throughout. The joint order and parent indices are in
[body.py](../src/wam/preprocessing/skel/body.py).

| NPZ field | Shape | Meaning |
| --- | --- | --- |
| `world_joint_positions_m` | `[T,22,3]` | joint centers in meters in one world frame |
| `world_from_joint_rotation` | `[T,22,3,3]` | rotations from native joint coordinates to world coordinates |
| `body_joint_valid` | `[T,22]` | boolean observation mask |
| `native_parent_frame_bone_offsets_m` | `[22,3]` | median parent-to-child vector in the parent frame over frames where both ends are valid, zero for the root |
| `source_frame_index` | `[T]` | strictly increasing frame IDs on the recording's 30 Hz clock |
| `timestamp_ns` | `[T]` | strictly increasing timestamps in nanoseconds |

## Attach labels to an episode

Start from the per-episode Parquet and video described in [data.md](data.md#preparing-your-own-data). Run the
command once per episode and write the result to a new dataset tree with the same episode numbers, videos,
camera information and tasks. In this example episode 3 starts at frame 120 of the fitted recording.

```bash
python scripts/prepare_skel.py label --fit outputs/skel/recording.npz \
  --episode data/ego_eef/data/chunk-000/episode_000003.parquet \
  --first-frame 120 \
  --output data/my_ego/data/chunk-000/episode_000003.parquet
```

`--first-frame` defaults to 0 for an untrimmed recording. If the episode has dropped or nonconsecutive frames,
pass `--frame-column COLUMN` holding the recording-wide 30 Hz indices. For a 60 Hz EgoStandard-body source,
original frame 240 is frame 120 on this clock. The fit and the episode must come from the same recording. Pass
`--base-filter frame_filter.jsonl` to keep an existing end-effector window selection.

| New column | Shape per row | Content |
| --- | --- | --- |
| `observation.skel_joint_position`, `observation.skel_joint_mask` | `[14]` | current absolute angles in radians and their validity |
| `action.skel_joint_position`, `action.skel_joint_mask` | `[32,14]` | future absolute angles at 60 Hz and their validity |

The left arm comes first. Future slot zero is half a 30 Hz frame after the current observation, and masked slots
hold zero. An arm is valid only when the shoulder, elbow and wrist position residuals are at most 50, 30 and
20 mm and the wrist orientation error is at most 5°. The labeler wraps angles to the principal branch, masks
wrist flexion outside ±π/2, and drops windows that cross a branch cut, a timing gap or an adjacent supervised
step above 25°.

Keep the generated `episode_000003.skel.json` next to its Parquet. After labeling every episode, fit
normalization statistics on the retained training windows as in [data.md](data.md#preparing-your-own-data),
then build the mixture. It reads every episode filter and picks a valid validation start.

```bash
python scripts/make_local_ego_mixture.py data/my_ego data/ego/mixture.json \
  --skel-filtered --validation-episodes 3
python -m wam.datasets.petrel_direct_lerobot_loader \
  --dataset-config data/ego/mixture.json --index 0 --with-video
```
