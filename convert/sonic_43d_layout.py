"""Shared layout helpers for converting 43D G1 LeRobot data to SONIC tokens.

The released SONIC encoder used by the deploy stack consumes the flattened
encoder observation layout from
``gear_sonic_deploy/policy/release/observation_config.yaml``.  The dimensions
below sum to 1762, matching the local ``model_encoder.onnx``.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


SRC_43D_SLICES = {
    "left_leg": (0, 6),
    "right_leg": (6, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "left_hand": (22, 29),
    "right_arm": (29, 36),
    "right_hand": (36, 43),
}

# SONIC body action uses 29 non-hand joints in IsaacLab order:
# left leg, right leg, waist, left arm, right arm.
BODY_29_FROM_43 = np.array(
    list(range(0, 22)) + list(range(29, 36)),
    dtype=np.int64,
)

# Source hand order:
# index0, index1, middle0, middle1, thumb0, thumb1, thumb2
# SONIC hand order:
# thumb0, thumb1, thumb2, index0, index1, middle0, middle1
HAND_7_TO_SONIC = np.array([4, 5, 6, 0, 1, 2, 3], dtype=np.int64)

LEFT_HAND_43 = np.arange(22, 29, dtype=np.int64)
RIGHT_HAND_43 = np.arange(36, 43, dtype=np.int64)


ENCODER_LAYOUT = OrderedDict(
    [
        ("encoder_mode_4", 4),
        ("motion_joint_positions_10frame_step5", 290),
        ("motion_joint_velocities_10frame_step5", 290),
        ("motion_root_z_position_10frame_step5", 10),
        ("motion_root_z_position", 1),
        ("motion_anchor_orientation", 6),
        ("motion_anchor_orientation_10frame_step5", 60),
        ("motion_joint_positions_lowerbody_10frame_step5", 120),
        ("motion_joint_velocities_lowerbody_10frame_step5", 120),
        ("vr_3point_local_target", 9),
        ("vr_3point_local_orn_target", 12),
        ("smpl_joints_10frame_step1", 720),
        ("smpl_anchor_orientation_10frame_step1", 60),
        ("motion_joint_positions_wrists_10frame_step1", 60),
    ]
)

ENCODER_INPUT_DIM = sum(ENCODER_LAYOUT.values())
TOKEN_DIM = 64
SONIC_ACTION_DIM = 78

IDENTITY_ROT6D = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
PROJECTED_GRAVITY_UPRIGHT = np.array([0.0, 0.0, -1.0], dtype=np.float64)
ROOT_QUAT_IDENTITY_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def layout_offsets() -> dict[str, tuple[int, int]]:
    """Return inclusive-exclusive offsets for the flattened encoder input."""
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, dim in ENCODER_LAYOUT.items():
        offsets[name] = (start, start + dim)
        start += dim
    return offsets


ENCODER_OFFSETS = layout_offsets()


def body29_from_43(q43: np.ndarray) -> np.ndarray:
    """Extract SONIC 29D body joints from an array ending in 43 joints."""
    arr = np.asarray(q43)
    return arr[..., BODY_29_FROM_43]


def sonic_hands_from_43(q43: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract and reorder left/right 7D hand joints for SONIC."""
    arr = np.asarray(q43)
    left = arr[..., LEFT_HAND_43][..., HAND_7_TO_SONIC]
    right = arr[..., RIGHT_HAND_43][..., HAND_7_TO_SONIC]
    return left, right


def finite_difference_velocity(q: np.ndarray, timestamps: np.ndarray | None, fps: float) -> np.ndarray:
    """Compute joint velocities with timestamp-aware finite differences."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"Expected q shape [T, D], got {q.shape}")
    if len(q) <= 1:
        return np.zeros_like(q)

    if timestamps is None:
        dt = np.full((len(q),), 1.0 / float(fps), dtype=np.float64)
        t = np.arange(len(q), dtype=np.float64) / float(fps)
    else:
        t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(t) != len(q):
            raise ValueError(f"timestamps length {len(t)} does not match q length {len(q)}")
        if np.any(np.diff(t) <= 0):
            t = np.arange(len(q), dtype=np.float64) / float(fps)
        dt = np.gradient(t)

    vel = np.empty_like(q)
    vel[1:-1] = (q[2:] - q[:-2]) / np.maximum((t[2:] - t[:-2])[:, None], 1e-6)
    vel[0] = (q[1] - q[0]) / max(float(dt[0]), 1e-6)
    vel[-1] = (q[-1] - q[-2]) / max(float(dt[-1]), 1e-6)
    return vel


def future_indices(length: int, start: int, step_frames: int, num_future: int = 10) -> np.ndarray:
    """Return future frame indices, clamping past the end like the deploy stack."""
    idx = start + np.arange(num_future, dtype=np.int64) * int(step_frames)
    return np.clip(idx, 0, max(length - 1, 0))


def build_encoder_input_g1(
    body_pos: np.ndarray,
    body_vel: np.ndarray,
    frame_index: int,
    step_frames: int,
    anchor_rot6d: np.ndarray | None = None,
) -> np.ndarray:
    """Build the 1762D SONIC deploy encoder input for G1 mode.

    G1 mode requires ``encoder_mode_4``, 10 future body positions, 10 future body
    velocities, and 10 future anchor orientations.  All teleop/SMPL slots are
    zero-filled, matching deploy mode filtering.
    """
    body_pos = np.asarray(body_pos, dtype=np.float32)
    body_vel = np.asarray(body_vel, dtype=np.float32)
    if body_pos.shape != body_vel.shape or body_pos.ndim != 2 or body_pos.shape[1] != 29:
        raise ValueError(
            f"Expected body_pos/body_vel shape [T, 29], got {body_pos.shape} and {body_vel.shape}"
        )

    x = np.zeros((ENCODER_INPUT_DIM,), dtype=np.float32)
    x[ENCODER_OFFSETS["encoder_mode_4"][0]] = 0.0  # mode 0 = G1

    idx = future_indices(len(body_pos), frame_index, step_frames, num_future=10)
    pos_start, pos_end = ENCODER_OFFSETS["motion_joint_positions_10frame_step5"]
    vel_start, vel_end = ENCODER_OFFSETS["motion_joint_velocities_10frame_step5"]
    x[pos_start:pos_end] = body_pos[idx].reshape(-1)
    x[vel_start:vel_end] = body_vel[idx].reshape(-1)

    if anchor_rot6d is None:
        anchor = np.tile(IDENTITY_ROT6D, (10, 1))
    else:
        anchor_arr = np.asarray(anchor_rot6d, dtype=np.float32)
        if anchor_arr.shape == (6,):
            anchor = np.tile(anchor_arr, (10, 1))
        elif anchor_arr.shape == (len(body_pos), 6):
            anchor = anchor_arr[idx]
        elif anchor_arr.shape == (10, 6):
            anchor = anchor_arr
        else:
            raise ValueError(f"Unsupported anchor_rot6d shape {anchor_arr.shape}")

    ori_start, ori_end = ENCODER_OFFSETS["motion_anchor_orientation_10frame_step5"]
    x[ori_start:ori_end] = anchor.reshape(-1)
    return x
