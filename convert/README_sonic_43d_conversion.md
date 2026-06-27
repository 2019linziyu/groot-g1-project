# 43D LeRobot to SONIC Token Conversion

This directory contains an offline relabeling pipeline for:

```text
43D G1 LeRobot data
  -> SONIC encoder observation, G1 mode
  -> SONIC encoder / FSQ quantizer
  -> 64D motion token
  -> 64D token + 7D left hand + 7D right hand = 78D SONIC action
```

## Source Dataset Check

Run:

```bash
python convert/inspect_43d_lerobot.py \
  --dataset-dir datasets/processed/g1_fruit_pick_43d_lerobot \
  --out-json /tmp/g1_43d_inspect.json
```

Current dataset observations:

- The dataset is LeRobot v2.1 style.
- It has 1094 parquet episodes under `data/chunk-000`.
- It has 1094 videos under `videos/chunk-000/observation.images.ego_view`.
- `observation.state` and `action` are both 43D.
- `meta/info.json` has stale metadata: `total_videos` says 129 but actual videos are 1094, and `splits.train` only covers `0:311`.

The converter scans parquet files directly and rewrites output metadata, so it does not rely on the stale split.

## Conversion Principle

SONIC does not encode a single 43D action.  The released encoder consumes a flattened deploy encoder observation with shape:

```text
model_encoder.onnx input  : [1, 1762]
model_encoder.onnx output : [1, 64]
```

For G1 mode, the meaningful fields are:

```text
encoder_mode_4                                4D, first value = 0 for G1
motion_joint_positions_10frame_step5       290D = 10 * 29 body joints
motion_joint_velocities_10frame_step5      290D = 10 * 29 body joint velocities
motion_root_z_position_10frame_step5        10D, approximated as zeros
motion_root_z_position                       1D, approximated as zero
motion_anchor_orientation                    6D, approximated as identity rot6d
motion_anchor_orientation_10frame_step5      60D = 10 * identity rot6d
```

The remaining teleop and SMPL slots are zero-filled, matching SONIC deploy mode filtering.

The 43D source layout is:

```text
0:6    left_leg
6:12   right_leg
12:15  waist
15:22  left_arm
22:29  left_hand
29:36  right_arm
36:43  right_hand
```

The 29D SONIC body vector is:

```python
body_29 = concat(q43[0:22], q43[29:36])
```

Hands are not encoded into the motion token.  They are appended separately:

```text
source hand order : index0, index1, middle0, middle1, thumb0, thumb1, thumb2
SONIC hand order  : thumb0, thumb1, thumb2, index0, index1, middle0, middle1
```

So each hand is reordered with:

```python
hand_sonic = hand43[[4, 5, 6, 0, 1, 2, 3]]
```

The final 78D action is:

```python
action_78 = concat(action.motion_token[64], left_hand_joints[7], right_hand_joints[7])
```

## Important Approximation

The existing 43D dataset does not contain measured root/base orientation, root height, or projected gravity.  The converter therefore uses:

```text
root orientation       = identity quaternion [1, 0, 0, 0]
anchor orientation     = identity rot6d
projected gravity      = [0, 0, -1]
root z                 = 0
```

This is enough to produce shape-correct SONIC token data, but it is an approximation.  Validate in simulation before deploying to a real robot.

## Run Conversion

The real conversion requires `onnxruntime` in the Python environment.

```bash
python -m pip install onnxruntime
```

Then run:

```bash
python convert/convert_43d_lerobot_to_sonic_tokens.py \
  --input-dir datasets/processed/g1_fruit_pick_43d_lerobot \
  --output-dir datasets/processed/g1_fruit_pick_43d_sonic_lerobot \
  --encoder-model repos/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_encoder.onnx \
  --token-source action \
  --video-mode symlink \
  --overwrite
```

Use `--video-mode copy` if you need a fully standalone dataset directory.

For a quick shape-only test without `onnxruntime`, use:

```bash
python convert/convert_43d_lerobot_to_sonic_tokens.py \
  --input-dir datasets/processed/g1_fruit_pick_43d_lerobot \
  --output-dir /tmp/g1_fruit_pick_43d_sonic_dryrun \
  --max-episodes 1 \
  --dry-run \
  --overwrite
```

`--dry-run` writes zero tokens and is only for checking I/O and metadata.

## Output Fields

The converted parquet files add:

```text
action.motion_token              [64]
teleop.left_hand_joints          [7]
teleop.right_hand_joints         [7]
action.sonic_78                  [78], token + hands, for inspection/export
action.wbc                       [43], original 43D action copied for traceability
observation.projected_gravity    [3]
observation.root_orientation     [4]
observation.cpp_rotation_offset  [4]
observation.init_base_quat       [4]
observation.eef_state            [14], zeros because source data lacks FK/eef state
teleop.delta_heading             [1], zero
```

The SONIC workflow should consume the action through `meta/modality.json`:

```text
action.motion_token
teleop.left_hand_joints
teleop.right_hand_joints
```

## GR00T / SONIC Training

Use the converted dataset with the SONIC embodiment tag:

```bash
cd repos/Isaac-GR00T

python gr00t/experiment/launch_finetune.py \
  --base_model_path nvidia/GR00T-N1.7-3B \
  --dataset_path /inspire/hdd/project/embodied-intelligent-robot-system/linziyu-253108590245/groot_g1_project/datasets/processed/g1_fruit_pick_43d_sonic_lerobot \
  --embodiment_tag unitree_g1_sonic \
  --num_gpus 1 \
  --output_dir /inspire/hdd/project/embodied-intelligent-robot-system/linziyu-253108590245/groot_g1_project/checkpoints/gr00t_n17_g1_sonic/g1_fruit_43d_tokens
```

For deployment, the VLA should output:

```text
motion_token       [64]
left_hand_joints   [7]
right_hand_joints  [7]
```

The SONIC runtime then sends `motion_token` as `token_state` and sends hands separately, matching `gear_sonic/scripts/run_vla_inference.py`.
