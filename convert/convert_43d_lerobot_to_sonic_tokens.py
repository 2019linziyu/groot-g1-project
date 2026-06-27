#!/usr/bin/env python3
"""Offline relabel 43D G1 LeRobot data into SONIC token action fields.

Pipeline:
  43D joint trajectory
    -> SONIC deploy encoder observation, G1 mode
    -> model_encoder.onnx encoder + FSQ quantizer
    -> 64D action.motion_token
    -> append reordered 7D + 7D hand targets for action.sonic_78

The script writes a new LeRobot-style dataset.  It preserves images/videos and
the original 43D columns for traceability, while adding the fields used by
UNITREE_G1_SONIC GR00T/SONIC training.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from sonic_43d_layout import (
    ENCODER_INPUT_DIM,
    PROJECTED_GRAVITY_UPRIGHT,
    ROOT_QUAT_IDENTITY_WXYZ,
    SONIC_ACTION_DIM,
    TOKEN_DIM,
    body29_from_43,
    build_encoder_input_g1,
    finite_difference_velocity,
    sonic_hands_from_43,
)


DEFAULT_ENCODER = Path(
    "repos/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_encoder.onnx"
)


@dataclass
class RunningStats:
    dim: int
    count: int = 0
    sum: np.ndarray | None = None
    sumsq: np.ndarray | None = None
    min: np.ndarray | None = None
    max: np.ndarray | None = None

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] != self.dim:
            raise ValueError(f"Stats expected dim {self.dim}, got {arr.shape}")
        if len(arr) == 0:
            return
        if self.sum is None:
            self.sum = np.zeros((self.dim,), dtype=np.float64)
            self.sumsq = np.zeros((self.dim,), dtype=np.float64)
            self.min = np.full((self.dim,), np.inf, dtype=np.float64)
            self.max = np.full((self.dim,), -np.inf, dtype=np.float64)
        self.count += len(arr)
        self.sum += arr.sum(axis=0)
        self.sumsq += np.square(arr).sum(axis=0)
        self.min = np.minimum(self.min, arr.min(axis=0))
        self.max = np.maximum(self.max, arr.max(axis=0))

    def to_json(self) -> dict:
        if self.count == 0 or self.sum is None or self.sumsq is None:
            mean = np.zeros((self.dim,), dtype=np.float64)
            std = np.zeros((self.dim,), dtype=np.float64)
            min_v = np.zeros((self.dim,), dtype=np.float64)
            max_v = np.zeros((self.dim,), dtype=np.float64)
        else:
            mean = self.sum / self.count
            var = np.maximum(self.sumsq / self.count - np.square(mean), 0.0)
            std = np.sqrt(var)
            min_v = self.min
            max_v = self.max
        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "min": min_v.tolist(),
            "max": max_v.tolist(),
        }


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stack_column(df: pd.DataFrame, column: str, dim: int) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"Missing required column {column}")
    arr = np.stack(df[column].to_numpy()).astype(np.float64)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"{column} expected shape [T, {dim}], got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{column} contains NaN or inf")
    return arr


def import_onnxruntime():
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "onnxruntime is required for real token generation but is not installed in this "
            "Python environment. Install it in the environment you run this script with, for "
            "example: python -m pip install onnxruntime"
        ) from exc
    return ort


def read_onnx_io_shape(encoder_path: Path) -> tuple[int | None, int | None]:
    try:
        import onnx
    except ImportError:
        return None, None
    model = onnx.load(str(encoder_path))
    input_shape = model.graph.input[0].type.tensor_type.shape.dim
    output_shape = model.graph.output[0].type.tensor_type.shape.dim
    input_dim = input_shape[-1].dim_value or None
    output_dim = output_shape[-1].dim_value or None
    return input_dim, output_dim


def make_ort_session(encoder_path: Path):
    ort = import_onnxruntime()
    return ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])


def encode_tokens_for_episode(
    session,
    body_pos: np.ndarray,
    body_vel: np.ndarray,
    step_frames: int,
) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    tokens = np.zeros((len(body_pos), TOKEN_DIM), dtype=np.float64)
    for i in range(len(body_pos)):
        encoder_input = build_encoder_input_g1(body_pos, body_vel, i, step_frames)
        out = session.run([output_name], {input_name: encoder_input[None, :].astype(np.float32)})[0]
        token = np.asarray(out, dtype=np.float64).reshape(-1)
        if token.shape != (TOKEN_DIM,):
            raise ValueError(f"Encoder output expected [{TOKEN_DIM}], got {token.shape}")
        tokens[i] = token
    return tokens


def copy_video_tree(src: Path, dst: Path, mode: str) -> None:
    if mode == "none" or not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(path, out)
        elif mode == "hardlink":
            os.link(path, out)
        elif mode == "symlink":
            os.symlink(path.resolve(), out)
        else:
            raise ValueError(f"Unknown video mode {mode}")


def copy_meta_sidecars(input_meta: Path, output_meta: Path) -> None:
    output_meta.mkdir(parents=True, exist_ok=True)
    for name in ["tasks.jsonl", "episodes.jsonl", "relative_stats.json"]:
        src = input_meta / name
        if src.exists():
            shutil.copy2(src, output_meta / name)


def build_features(old_info: dict) -> dict:
    old_features = dict(old_info.get("features", {}))
    state_names = old_features.get("observation.state", {}).get("names")
    action_names = old_features.get("action", {}).get("names")

    old_features.update(
        {
            "action.wbc": {
                "dtype": "float64",
                "shape": [43],
                "names": action_names,
            },
            "action.motion_token": {
                "dtype": "float64",
                "shape": [64],
                "names": "motion_token",
            },
            "action.sonic_78": {
                "dtype": "float64",
                "shape": [78],
                "names": "motion_token_plus_hands",
            },
            "teleop.left_hand_joints": {
                "dtype": "float32",
                "shape": [7],
                "names": "left_hand_joints",
            },
            "teleop.right_hand_joints": {
                "dtype": "float32",
                "shape": [7],
                "names": "right_hand_joints",
            },
            "observation.projected_gravity": {
                "dtype": "float64",
                "shape": [3],
                "names": ["gravity_x", "gravity_y", "gravity_z"],
            },
            "observation.root_orientation": {
                "dtype": "float64",
                "shape": [4],
                "names": ["base_qw", "base_qx", "base_qy", "base_qz"],
            },
            "observation.cpp_rotation_offset": {
                "dtype": "float64",
                "shape": [4],
                "names": ["rot_offset_qw", "rot_offset_qx", "rot_offset_qy", "rot_offset_qz"],
            },
            "observation.init_base_quat": {
                "dtype": "float64",
                "shape": [4],
                "names": ["init_base_qw", "init_base_qx", "init_base_qy", "init_base_qz"],
            },
            "observation.eef_state": {
                "dtype": "float64",
                "shape": [14],
                "names": [
                    "left_wrist_pos",
                    "left_wrist_abs_quat",
                    "right_wrist_pos",
                    "right_wrist_abs_quat",
                ],
            },
            "teleop.delta_heading": {
                "dtype": "float64",
                "shape": [1],
                "names": ["delta_heading"],
            },
        }
    )
    if state_names is not None:
        old_features["observation.state"]["names"] = state_names
    return old_features


def build_sonic_modality(old_modality: dict) -> dict:
    state_groups = {
        key: old_modality["state"][key]
        for key in ["left_leg", "right_leg", "waist", "left_arm", "left_hand", "right_arm", "right_hand"]
        if key in old_modality.get("state", {})
    }
    return {
        "state": {
            **state_groups,
            "projected_gravity": {
                "start": 0,
                "end": 3,
                "original_key": "observation.projected_gravity",
            },
            "root_orientation": {
                "start": 0,
                "end": 4,
                "original_key": "observation.root_orientation",
                "rotation_type": "quaternion",
            },
        },
        "action": {
            "motion_token": {
                "start": 0,
                "end": 64,
                "original_key": "action.motion_token",
            },
            "left_hand_joints": {
                "start": 0,
                "end": 7,
                "original_key": "teleop.left_hand_joints",
            },
            "right_hand_joints": {
                "start": 0,
                "end": 7,
                "original_key": "teleop.right_hand_joints",
            },
        },
        "video": {
            "ego_view": {"original_key": "observation.images.ego_view"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def iter_parquet_files(dataset_dir: Path, max_episodes: int | None) -> list[Path]:
    files = sorted((dataset_dir / "data").glob("chunk-*/episode_*.parquet"))
    if max_episodes is not None:
        files = files[:max_episodes]
    if not files:
        raise FileNotFoundError(f"No parquet episodes found under {dataset_dir / 'data'}")
    return files


def arrays_to_series(arr: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(row).copy() for row in arr]


def convert_dataset(args: argparse.Namespace) -> dict:
    input_dir = args.input_dir
    output_dir = args.output_dir
    meta_dir = input_dir / "meta"
    old_info = load_json(meta_dir / "info.json")
    old_modality = load_json(meta_dir / "modality.json")

    parquet_files = iter_parquet_files(input_dir, args.max_episodes)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)

    encoder_input_dim, encoder_output_dim = read_onnx_io_shape(args.encoder_model)
    if encoder_input_dim is not None and encoder_input_dim != ENCODER_INPUT_DIM:
        raise ValueError(
            f"Encoder ONNX input dim {encoder_input_dim} does not match script layout {ENCODER_INPUT_DIM}"
        )
    if encoder_output_dim is not None and encoder_output_dim != TOKEN_DIM:
        raise ValueError(
            f"Encoder ONNX output dim {encoder_output_dim} does not match token dim {TOKEN_DIM}"
        )

    if args.dry_run:
        session = None
    else:
        session = make_ort_session(args.encoder_model)

    output_data_dir = output_dir / "data"
    output_data_dir.mkdir(parents=True, exist_ok=True)
    copy_meta_sidecars(meta_dir, output_dir / "meta")

    fps = float(old_info.get("fps") or args.source_fps)
    step_frames = max(1, int(round(args.future_dt * fps)))

    stats = {
        "action.motion_token": RunningStats(TOKEN_DIM),
        "teleop.left_hand_joints": RunningStats(7),
        "teleop.right_hand_joints": RunningStats(7),
        "action.sonic_78": RunningStats(SONIC_ACTION_DIM),
        "observation.projected_gravity": RunningStats(3),
        "observation.root_orientation": RunningStats(4),
        "action.wbc": RunningStats(43),
    }

    total_frames = 0
    max_abs_token = 0.0
    for episode_i, in_path in enumerate(parquet_files):
        rel = in_path.relative_to(input_dir / "data")
        out_path = output_data_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(in_path)
        state43 = stack_column(df, "observation.state", 43)
        action43 = stack_column(df, "action", 43)
        source43 = action43 if args.token_source == "action" else state43
        timestamps = df["timestamp"].to_numpy() if "timestamp" in df.columns else None

        body_pos = body29_from_43(source43)
        body_vel = finite_difference_velocity(body_pos, timestamps, fps=fps)
        left_hand, right_hand = sonic_hands_from_43(action43)

        if session is None:
            motion_tokens = np.zeros((len(df), TOKEN_DIM), dtype=np.float64)
        else:
            motion_tokens = encode_tokens_for_episode(session, body_pos, body_vel, step_frames)
            max_abs_token = max(max_abs_token, float(np.abs(motion_tokens).max(initial=0.0)))

        sonic78 = np.concatenate([motion_tokens, left_hand, right_hand], axis=1).astype(np.float64)
        if sonic78.shape[1] != SONIC_ACTION_DIM:
            raise ValueError(f"Internal error: action.sonic_78 shape {sonic78.shape}")

        df_out = df.copy()
        df_out["action.wbc"] = arrays_to_series(action43.astype(np.float64))
        df_out["action.motion_token"] = arrays_to_series(motion_tokens.astype(np.float64))
        df_out["teleop.left_hand_joints"] = arrays_to_series(left_hand.astype(np.float32))
        df_out["teleop.right_hand_joints"] = arrays_to_series(right_hand.astype(np.float32))
        df_out["action.sonic_78"] = arrays_to_series(sonic78.astype(np.float64))
        df_out["observation.projected_gravity"] = arrays_to_series(
            np.tile(PROJECTED_GRAVITY_UPRIGHT, (len(df), 1))
        )
        df_out["observation.root_orientation"] = arrays_to_series(
            np.tile(ROOT_QUAT_IDENTITY_WXYZ, (len(df), 1))
        )
        df_out["observation.cpp_rotation_offset"] = arrays_to_series(
            np.tile(ROOT_QUAT_IDENTITY_WXYZ, (len(df), 1))
        )
        df_out["observation.init_base_quat"] = arrays_to_series(
            np.tile(ROOT_QUAT_IDENTITY_WXYZ, (len(df), 1))
        )
        df_out["observation.eef_state"] = arrays_to_series(np.zeros((len(df), 14), dtype=np.float64))
        df_out["teleop.delta_heading"] = arrays_to_series(np.zeros((len(df), 1), dtype=np.float64))
        df_out.to_parquet(out_path, index=False)

        stats["action.motion_token"].update(motion_tokens)
        stats["teleop.left_hand_joints"].update(left_hand)
        stats["teleop.right_hand_joints"].update(right_hand)
        stats["action.sonic_78"].update(sonic78)
        stats["observation.projected_gravity"].update(np.tile(PROJECTED_GRAVITY_UPRIGHT, (len(df), 1)))
        stats["observation.root_orientation"].update(np.tile(ROOT_QUAT_IDENTITY_WXYZ, (len(df), 1)))
        stats["action.wbc"].update(action43)
        total_frames += len(df)

        if args.progress_every > 0 and (episode_i + 1) % args.progress_every == 0:
            print(f"converted {episode_i + 1}/{len(parquet_files)} episodes", flush=True)

    copy_video_tree(input_dir / "videos", output_dir / "videos", args.video_mode)

    info = dict(old_info)
    info["total_episodes"] = len(parquet_files)
    info["total_frames"] = int(total_frames)
    info["total_videos"] = len(list((output_dir / "videos").glob("chunk-*/*/episode_*.mp4")))
    info["chunks_size"] = len(parquet_files)
    info["fps"] = int(fps) if fps.is_integer() else fps
    info["splits"] = {"train": f"0:{len(parquet_files)}"}
    info["features"] = build_features(old_info)
    info["description"] = (
        "43D Unitree G1 LeRobot dataset relabeled with SONIC G1 encoder motion tokens. "
        "Root orientation is approximated as upright identity when absent from source data."
    )
    write_json(output_dir / "meta" / "info.json", info)
    write_json(output_dir / "meta" / "modality.json", build_sonic_modality(old_modality))

    old_stats_path = meta_dir / "stats.json"
    merged_stats = load_json(old_stats_path) if old_stats_path.exists() else {}
    merged_stats.update({key: value.to_json() for key, value in stats.items()})
    write_json(output_dir / "meta" / "stats.json", merged_stats)

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "episodes": len(parquet_files),
        "frames": int(total_frames),
        "source_fps": fps,
        "future_dt": args.future_dt,
        "future_step_frames": step_frames,
        "token_source": args.token_source,
        "encoder_model": str(args.encoder_model),
        "encoder_input_dim": ENCODER_INPUT_DIM,
        "token_dim": TOKEN_DIM,
        "sonic_action_dim": SONIC_ACTION_DIM,
        "video_mode": args.video_mode,
        "dry_run": bool(args.dry_run),
        "max_abs_token": max_abs_token,
        "caveats": [
            "Source data has no measured root/base orientation; identity orientation and upright projected gravity are used.",
            "Only G1 encoder mode 0 is used; teleop and SMPL encoder slots are zero-filled.",
            "Validate tokens in simulation before real-robot deployment.",
        ],
    }
    write_json(output_dir / "conversion_summary.json", summary)
    return summary


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("datasets/processed/g1_fruit_pick_43d_lerobot"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/processed/g1_fruit_pick_43d_sonic_lerobot"),
    )
    parser.add_argument("--encoder-model", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--token-source", choices=["action", "state"], default="action")
    parser.add_argument("--source-fps", type=float, default=20.0)
    parser.add_argument("--future-dt", type=float, default=0.1)
    parser.add_argument("--video-mode", choices=["symlink", "hardlink", "copy", "none"], default="symlink")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true", help="Write zero tokens without requiring onnxruntime.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(list(argv))


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    summary = convert_dataset(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
