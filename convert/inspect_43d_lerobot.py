#!/usr/bin/env python3
"""Inspect a 43D G1 LeRobot dataset before SONIC conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_stack(series: pd.Series, dim: int, name: str) -> np.ndarray:
    values = np.stack(series.to_numpy()).astype(np.float64)
    if values.ndim != 2 or values.shape[1] != dim:
        raise ValueError(f"{name} expected shape [T, {dim}], got {values.shape}")
    return values


def inspect_dataset(dataset_dir: Path, max_episodes: int) -> dict:
    meta_dir = dataset_dir / "meta"
    info = _load_json(meta_dir / "info.json")
    modality = _load_json(meta_dir / "modality.json")

    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/episode_*.parquet"))
    video_files = sorted((dataset_dir / "videos").glob("chunk-*/*/episode_*.mp4"))

    report: dict = {
        "dataset_dir": str(dataset_dir),
        "info_total_episodes": info.get("total_episodes"),
        "info_total_frames": info.get("total_frames"),
        "info_total_videos": info.get("total_videos"),
        "info_fps": info.get("fps"),
        "info_splits": info.get("splits"),
        "actual_parquet_files": len(parquet_files),
        "actual_video_files": len(video_files),
        "issues": [],
        "sampled_episodes": [],
    }

    if info.get("total_episodes") != len(parquet_files):
        report["issues"].append(
            f"info.total_episodes={info.get('total_episodes')} but found {len(parquet_files)} parquet files"
        )
    if info.get("total_videos") != len(video_files):
        report["issues"].append(
            f"info.total_videos={info.get('total_videos')} but found {len(video_files)} mp4 files"
        )

    state_shape = info.get("features", {}).get("observation.state", {}).get("shape")
    action_shape = info.get("features", {}).get("action", {}).get("shape")
    if state_shape != [43]:
        report["issues"].append(f"observation.state shape is {state_shape}, expected [43]")
    if action_shape != [43]:
        report["issues"].append(f"action shape is {action_shape}, expected [43]")

    for group in ["left_leg", "right_leg", "waist", "left_arm", "left_hand", "right_arm", "right_hand"]:
        if group not in modality.get("state", {}) or group not in modality.get("action", {}):
            report["issues"].append(f"modality.json missing 43D group {group}")

    total_rows = 0
    sampled = parquet_files[:max_episodes] if max_episodes > 0 else parquet_files
    for path in sampled:
        df = pd.read_parquet(path)
        total_rows += len(df)
        missing = [c for c in ["observation.state", "action", "timestamp", "frame_index", "episode_index", "task_index"] if c not in df.columns]
        item = {"file": str(path), "rows": int(len(df)), "missing_columns": missing}
        if not missing and len(df) > 0:
            state = _as_stack(df["observation.state"], 43, "observation.state")
            action = _as_stack(df["action"], 43, "action")
            item.update(
                {
                    "state_finite": bool(np.isfinite(state).all()),
                    "action_finite": bool(np.isfinite(action).all()),
                    "state_min": float(np.nanmin(state)),
                    "state_max": float(np.nanmax(state)),
                    "action_min": float(np.nanmin(action)),
                    "action_max": float(np.nanmax(action)),
                    "timestamp_start": float(df["timestamp"].iloc[0]),
                    "timestamp_end": float(df["timestamp"].iloc[-1]),
                }
            )
        report["sampled_episodes"].append(item)

    report["sampled_total_rows"] = total_rows
    report["status"] = "ok" if not report["issues"] else "has_issues"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/processed/g1_fruit_pick_43d_lerobot"),
    )
    parser.add_argument("--max-episodes", type=int, default=20)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    report = inspect_dataset(args.dataset_dir, args.max_episodes)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
