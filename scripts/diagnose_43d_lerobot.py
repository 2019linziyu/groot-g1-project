#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
diagnose_43d_lerobot.py

Non-destructive diagnostic script for a 43D Unitree G1 LeRobot dataset.

This script checks:
1. LeRobot directory layout
2. meta/info.json, meta/modality.json, episodes.jsonl, tasks.jsonl
3. parquet file count and video file count
4. metadata consistency
5. parquet column completeness
6. observation.state/action dimensions
7. G1 43D joint-name order
8. modality slice correctness
9. episode_index / frame_index / timestamp correctness
10. task_index consistency
11. state/action numerical validity
12. video-parquet pairing
13. optional video frame integrity
14. state-action alignment statistics
15. correct 43D split into body_29 + left_hand_7 + right_hand_7

Default dataset path:
    /inspire/hdd/project/embodied-intelligent-robot-system/linziyu-253108590245/groot_g1_project/datasets/processed/g1_fruit_pick_43d_lerobot
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_DATASET_PATH = (
    "/inspire/hdd/project/embodied-intelligent-robot-system/"
    "linziyu-253108590245/groot_g1_project/"
    "datasets/processed/g1_fruit_pick_43d_lerobot"
)

EXPECTED_DIM = 43
EXPECTED_FPS = 20.0

REQUIRED_META_FILES = [
    "info.json",
    "modality.json",
    "episodes.jsonl",
    "tasks.jsonl",
]

EXPECTED_COLUMNS = [
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]

EXPECTED_43D_NAMES = [
    # 0:6 left leg
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",

    # 6:12 right leg
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",

    # 12:15 waist
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",

    # 15:22 left arm
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",

    # 22:29 left hand
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",

    # 29:36 right arm
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",

    # 36:43 right hand
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
]

EXPECTED_SLICES = {
    "left_leg": (0, 6),
    "right_leg": (6, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "left_hand": (22, 29),
    "right_arm": (29, 36),
    "right_hand": (36, 43),
}


class IssueCollector:
    def __init__(self) -> None:
        self.issues: List[Dict[str, str]] = []

    def add(self, severity: str, category: str, message: str) -> None:
        self.issues.append(
            {
                "severity": severity,
                "category": category,
                "message": message,
            }
        )

    def extend(self, issues: Sequence[Dict[str, str]]) -> None:
        self.issues.extend(issues)

    def deduplicate(self) -> None:
        seen = set()
        deduped = []
        for issue in self.issues:
            key = (issue["severity"], issue["category"], issue["message"])
            if key not in seen:
                seen.add(key)
                deduped.append(issue)
        self.issues = deduped

    def count_by_severity(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for issue in self.issues:
            out[issue["severity"]] = out.get(issue["severity"], 0) + 1
        return out

    def has_critical(self) -> bool:
        return any(x["severity"] == "CRITICAL" for x in self.issues)

    def has_error(self) -> bool:
        return any(x["severity"] in {"CRITICAL", "ERROR"} for x in self.issues)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}, line {line_no}: {exc}") from exc
    return rows


def episode_id_from_path(path: Path) -> Optional[int]:
    match = re.search(r"episode_(\d+)", str(path))
    if match is None:
        return None
    return int(match.group(1))


def safe_array(x: Any) -> np.ndarray:
    return np.asarray(x)


def stack_vector_column(df: pd.DataFrame, column: str, expected_dim: int) -> np.ndarray:
    values = df[column].to_numpy()
    try:
        arr = np.stack(values).astype(np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to stack column {column}: {repr(exc)}") from exc

    if arr.ndim != 2:
        raise ValueError(f"Column {column} is not 2D after stacking. Got shape={arr.shape}")

    if arr.shape[1] != expected_dim:
        raise ValueError(
            f"Column {column} dim mismatch. Expected {expected_dim}, got {arr.shape[1]}"
        )

    return arr


def split_g1_43(x: np.ndarray) -> Dict[str, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] != 43:
        raise ValueError(f"Expected last dim 43, got shape={x.shape}")

    return {
        "left_leg": x[..., 0:6],
        "right_leg": x[..., 6:12],
        "waist": x[..., 12:15],
        "left_arm": x[..., 15:22],
        "left_hand": x[..., 22:29],
        "right_arm": x[..., 29:36],
        "right_hand": x[..., 36:43],
    }


def make_body_29_and_hands_14(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parts = split_g1_43(x)

    body_29 = np.concatenate(
        [
            parts["left_leg"],
            parts["right_leg"],
            parts["waist"],
            parts["left_arm"],
            parts["right_arm"],
        ],
        axis=-1,
    )

    left_hand_7 = parts["left_hand"]
    right_hand_7 = parts["right_hand"]

    hands_14 = np.concatenate([left_hand_7, right_hand_7], axis=-1)

    if body_29.shape[-1] != 29:
        raise RuntimeError(f"body_29 dim should be 29, got {body_29.shape}")
    if left_hand_7.shape[-1] != 7:
        raise RuntimeError(f"left_hand_7 dim should be 7, got {left_hand_7.shape}")
    if right_hand_7.shape[-1] != 7:
        raise RuntimeError(f"right_hand_7 dim should be 7, got {right_hand_7.shape}")
    if hands_14.shape[-1] != 14:
        raise RuntimeError(f"hands_14 dim should be 14, got {hands_14.shape}")

    return body_29, left_hand_7, right_hand_7, hands_14


def estimate_fps_from_timestamp(timestamp: np.ndarray) -> Optional[float]:
    if len(timestamp) < 2:
        return None

    dt = np.diff(timestamp.astype(np.float32))
    dt = dt[np.isfinite(dt)]
    dt = dt[dt > 0]

    if len(dt) == 0:
        return None

    median_dt = float(np.median(dt))
    if median_dt <= 0:
        return None

    return 1.0 / median_dt


def list_files(dataset_dir: Path) -> Tuple[List[Path], List[Path]]:
    parquets = sorted((dataset_dir / "data").glob("**/*.parquet"))
    videos = sorted((dataset_dir / "videos").glob("**/*.mp4"))
    return parquets, videos


def load_meta(dataset_dir: Path, issues: IssueCollector) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    meta_dir = dataset_dir / "meta"

    info: Dict[str, Any] = {}
    modality: Dict[str, Any] = {}
    episodes: List[Dict[str, Any]] = []
    tasks: List[Dict[str, Any]] = []

    for filename in REQUIRED_META_FILES:
        path = meta_dir / filename
        if not path.exists():
            issues.add("CRITICAL", "meta", f"Missing required meta file: {path}")

    try:
        info = read_json(meta_dir / "info.json")
    except Exception as exc:
        issues.add("CRITICAL", "meta", f"Failed to read info.json: {repr(exc)}")

    try:
        modality = read_json(meta_dir / "modality.json")
    except Exception as exc:
        issues.add("CRITICAL", "meta", f"Failed to read modality.json: {repr(exc)}")

    try:
        episodes = read_jsonl(meta_dir / "episodes.jsonl")
    except Exception as exc:
        issues.add("CRITICAL", "meta", f"Failed to read episodes.jsonl: {repr(exc)}")

    try:
        tasks = read_jsonl(meta_dir / "tasks.jsonl")
    except Exception as exc:
        issues.add("CRITICAL", "meta", f"Failed to read tasks.jsonl: {repr(exc)}")

    return info, modality, episodes, tasks


def check_layout(dataset_dir: Path, issues: IssueCollector) -> None:
    if not dataset_dir.exists():
        issues.add("CRITICAL", "layout", f"Dataset directory does not exist: {dataset_dir}")
        return

    for sub in ["data", "videos", "meta"]:
        path = dataset_dir / sub
        if not path.exists():
            issues.add("CRITICAL", "layout", f"Missing directory: {path}")

    for filename in REQUIRED_META_FILES:
        path = dataset_dir / "meta" / filename
        if not path.exists():
            issues.add("CRITICAL", "layout", f"Missing meta file: {path}")


def check_meta_consistency(
    dataset_dir: Path,
    info: Dict[str, Any],
    modality: Dict[str, Any],
    episodes: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
    parquets: List[Path],
    videos: List[Path],
    issues: IssueCollector,
) -> None:
    if not info:
        return

    total_episodes = info.get("total_episodes")
    total_frames = info.get("total_frames")
    total_tasks = info.get("total_tasks")
    total_videos = info.get("total_videos")
    fps = info.get("fps")
    features = info.get("features", {})

    if total_episodes != len(parquets):
        issues.add(
            "ERROR",
            "meta",
            f"info.total_episodes={total_episodes}, but actual parquet files={len(parquets)}",
        )

    if total_videos != len(videos):
        issues.add(
            "ERROR",
            "meta",
            f"info.total_videos={total_videos}, but actual mp4 files={len(videos)}",
        )

    if total_tasks != len(tasks):
        issues.add(
            "ERROR",
            "meta",
            f"info.total_tasks={total_tasks}, but tasks.jsonl rows={len(tasks)}",
        )

    if fps is not None and abs(float(fps) - EXPECTED_FPS) > 1e-6:
        issues.add(
            "WARNING",
            "meta",
            f"info.fps={fps}, expected approximately {EXPECTED_FPS}",
        )

    for feature_key in ["observation.state", "action"]:
        if feature_key not in features:
            issues.add("CRITICAL", "meta", f"info.features missing {feature_key}")
            continue

        feature = features[feature_key]
        shape = feature.get("shape")
        names = feature.get("names")

        if shape != [EXPECTED_DIM]:
            issues.add(
                "CRITICAL",
                "meta",
                f"{feature_key}.shape={shape}, expected [{EXPECTED_DIM}]",
            )

        if not isinstance(names, list):
            issues.add(
                "ERROR",
                "meta",
                f"{feature_key}.names is not a list",
            )
        elif len(names) != EXPECTED_DIM:
            issues.add(
                "ERROR",
                "meta",
                f"{feature_key}.names length={len(names)}, expected {EXPECTED_DIM}",
            )
        elif names != EXPECTED_43D_NAMES:
            mismatches = []
            for i, (got, exp) in enumerate(zip(names, EXPECTED_43D_NAMES)):
                if got != exp:
                    mismatches.append((i, got, exp))
            preview = mismatches[:10]
            issues.add(
                "ERROR",
                "meta",
                f"{feature_key}.names does not match expected G1 43D order. First mismatches={preview}",
            )

    for group in ["state", "action"]:
        if group not in modality:
            issues.add("ERROR", "modality", f"modality.json missing group: {group}")
            continue

        for part_name, (expected_start, expected_end) in EXPECTED_SLICES.items():
            if part_name not in modality[group]:
                issues.add(
                    "ERROR",
                    "modality",
                    f"modality.{group} missing slice: {part_name}",
                )
                continue

            got = modality[group][part_name]
            got_start = got.get("start")
            got_end = got.get("end")

            if got_start != expected_start or got_end != expected_end:
                issues.add(
                    "ERROR",
                    "modality",
                    (
                        f"modality.{group}.{part_name}={got_start}:{got_end}, "
                        f"expected {expected_start}:{expected_end}"
                    ),
                )

    episode_indices = [x.get("episode_index") for x in episodes]
    if len(episode_indices) != len(parquets):
        issues.add(
            "ERROR",
            "episodes",
            f"episodes.jsonl rows={len(episodes)}, but parquet files={len(parquets)}",
        )

    if episode_indices:
        expected_indices = list(range(len(episode_indices)))
        if sorted(episode_indices) != expected_indices:
            issues.add(
                "ERROR",
                "episodes",
                "episodes.jsonl episode_index is not continuous 0..N-1",
            )

    task_indices = [x.get("task_index") for x in tasks]
    if task_indices:
        expected_tasks = list(range(len(task_indices)))
        if sorted(task_indices) != expected_tasks:
            issues.add(
                "ERROR",
                "tasks",
                "tasks.jsonl task_index is not continuous 0..T-1",
            )

    splits = info.get("splits")
    if isinstance(splits, dict) and "train" in splits:
        train_split = str(splits["train"])
        match = re.match(r"^(\d+):(\d+)$", train_split)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start != 0 or end != len(parquets):
                issues.add(
                    "WARNING",
                    "meta",
                    (
                        f"splits.train='{train_split}' does not cover all episodes. "
                        f"Actual episode count={len(parquets)}"
                    ),
                )
        else:
            issues.add(
                "WARNING",
                "meta",
                f"splits.train has non-standard format: {train_split}",
            )


def check_file_pairing(parquets: List[Path], videos: List[Path], issues: IssueCollector) -> None:
    parquet_ids = {episode_id_from_path(p) for p in parquets}
    video_ids = {episode_id_from_path(v) for v in videos}

    parquet_ids.discard(None)
    video_ids.discard(None)

    missing_videos = sorted(parquet_ids - video_ids)
    extra_videos = sorted(video_ids - parquet_ids)

    if missing_videos:
        issues.add(
            "ERROR",
            "file_pairing",
            f"{len(missing_videos)} parquet episodes have no matching video. Sample={missing_videos[:20]}",
        )

    if extra_videos:
        issues.add(
            "WARNING",
            "file_pairing",
            f"{len(extra_videos)} videos have no matching parquet. Sample={extra_videos[:20]}",
        )


def check_single_parquet(
    parquet_path: Path,
    expected_episode_length: Optional[int],
    valid_task_indices: set,
) -> Tuple[Dict[str, Any], List[Dict[str, str]], Optional[np.ndarray], Optional[np.ndarray]]:
    local_issues: List[Dict[str, str]] = []
    episode_id = episode_id_from_path(parquet_path)

    report: Dict[str, Any] = {
        "episode_id_from_path": episode_id,
        "path": str(parquet_path),
        "rows": None,
        "task_indices": None,
        "fps_est": None,
        "state_abs_max": None,
        "action_abs_max": None,
        "mean_abs_action_minus_state": None,
        "mean_abs_action_minus_next_state": None,
        "mean_abs_action_diff": None,
        "has_issue": False,
        "issues": "",
    }

    try:
        df = pd.read_parquet(parquet_path)
    except Exception as exc:
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "parquet",
                "message": f"{parquet_path}: failed to read parquet: {repr(exc)}",
            }
        )
        report["has_issue"] = True
        report["issues"] = "failed to read parquet"
        return report, local_issues, None, None

    report["rows"] = len(df)

    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            local_issues.append(
                {
                    "severity": "CRITICAL",
                    "category": "parquet",
                    "message": f"episode {episode_id}: missing column {col}",
                }
            )

    if local_issues:
        report["has_issue"] = True
        report["issues"] = "; ".join(x["message"] for x in local_issues)
        return report, local_issues, None, None

    try:
        states = stack_vector_column(df, "observation.state", EXPECTED_DIM)
        actions = stack_vector_column(df, "action", EXPECTED_DIM)
    except Exception as exc:
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "parquet",
                "message": f"episode {episode_id}: failed to parse state/action: {repr(exc)}",
            }
        )
        report["has_issue"] = True
        report["issues"] = "; ".join(x["message"] for x in local_issues)
        return report, local_issues, None, None

    if len(states) != len(df) or len(actions) != len(df):
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "parquet",
                "message": f"episode {episode_id}: state/action length mismatch with dataframe rows",
            }
        )

    if not np.isfinite(states).all():
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "numerical",
                "message": f"episode {episode_id}: observation.state contains NaN or Inf",
            }
        )

    if not np.isfinite(actions).all():
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "numerical",
                "message": f"episode {episode_id}: action contains NaN or Inf",
            }
        )

    state_abs_max = float(np.max(np.abs(states))) if states.size else float("nan")
    action_abs_max = float(np.max(np.abs(actions))) if actions.size else float("nan")
    report["state_abs_max"] = state_abs_max
    report["action_abs_max"] = action_abs_max

    if state_abs_max > 6.5:
        local_issues.append(
            {
                "severity": "WARNING",
                "category": "numerical",
                "message": f"episode {episode_id}: state abs max={state_abs_max:.4f}, suspiciously large for joint angles",
            }
        )

    if action_abs_max > 6.5:
        local_issues.append(
            {
                "severity": "WARNING",
                "category": "numerical",
                "message": f"episode {episode_id}: action abs max={action_abs_max:.4f}, suspiciously large for joint angles",
            }
        )

    episode_col = df["episode_index"].to_numpy()
    if episode_id is not None and not np.all(episode_col == episode_id):
        local_issues.append(
            {
                "severity": "ERROR",
                "category": "episode_index",
                "message": f"episode {episode_id}: episode_index column does not match filename id",
            }
        )

    frame_index = df["frame_index"].to_numpy()
    if len(frame_index) > 0:
        if frame_index[0] != 0:
            local_issues.append(
                {
                    "severity": "ERROR",
                    "category": "frame_index",
                    "message": f"episode {episode_id}: frame_index starts at {frame_index[0]}, expected 0",
                }
            )

        expected_frame = np.arange(len(frame_index))
        if not np.array_equal(frame_index, expected_frame):
            local_issues.append(
                {
                    "severity": "ERROR",
                    "category": "frame_index",
                    "message": f"episode {episode_id}: frame_index is not continuous 0..T-1",
                }
            )

    timestamp = df["timestamp"].to_numpy().astype(np.float32)
    if len(timestamp) > 1:
        dt = np.diff(timestamp)
        if np.any(~np.isfinite(dt)):
            local_issues.append(
                {
                    "severity": "ERROR",
                    "category": "timestamp",
                    "message": f"episode {episode_id}: timestamp diff contains NaN or Inf",
                }
            )

        if np.any(dt <= 0):
            local_issues.append(
                {
                    "severity": "ERROR",
                    "category": "timestamp",
                    "message": f"episode {episode_id}: timestamp is not strictly increasing",
                }
            )

        fps_est = estimate_fps_from_timestamp(timestamp)
        report["fps_est"] = fps_est

        if fps_est is not None and abs(fps_est - EXPECTED_FPS) > 1.5:
            local_issues.append(
                {
                    "severity": "WARNING",
                    "category": "timestamp",
                    "message": f"episode {episode_id}: estimated fps={fps_est:.3f}, expected approximately {EXPECTED_FPS}",
                }
            )

    if expected_episode_length is not None and expected_episode_length != len(df):
        local_issues.append(
            {
                "severity": "ERROR",
                "category": "episodes",
                "message": (
                    f"episode {episode_id}: episodes.jsonl length={expected_episode_length}, "
                    f"but parquet rows={len(df)}"
                ),
            }
        )

    task_index = df["task_index"].to_numpy()
    unique_tasks = sorted(set(task_index.tolist()))
    report["task_indices"] = str(unique_tasks)

    if len(unique_tasks) != 1:
        local_issues.append(
            {
                "severity": "ERROR",
                "category": "task_index",
                "message": f"episode {episode_id}: multiple task_index values inside episode: {unique_tasks}",
            }
        )

    for task in unique_tasks:
        if task not in valid_task_indices:
            local_issues.append(
                {
                    "severity": "ERROR",
                    "category": "task_index",
                    "message": f"episode {episode_id}: task_index={task} not found in tasks.jsonl",
                }
            )

    if len(states) > 0 and len(actions) > 0:
        report["mean_abs_action_minus_state"] = float(np.mean(np.abs(actions - states)))

    if len(states) > 1 and len(actions) > 1:
        report["mean_abs_action_minus_next_state"] = float(np.mean(np.abs(actions[:-1] - states[1:])))
        report["mean_abs_action_diff"] = float(np.mean(np.abs(np.diff(actions, axis=0))))

    try:
        body_state_29, left_hand_state_7, right_hand_state_7, hands_state_14 = make_body_29_and_hands_14(states)
        body_action_29, left_hand_action_7, right_hand_action_7, hands_action_14 = make_body_29_and_hands_14(actions)

        report["body_state_dim"] = body_state_29.shape[-1]
        report["left_hand_state_dim"] = left_hand_state_7.shape[-1]
        report["right_hand_state_dim"] = right_hand_state_7.shape[-1]
        report["hands_state_dim"] = hands_state_14.shape[-1]

        report["body_action_dim"] = body_action_29.shape[-1]
        report["left_hand_action_dim"] = left_hand_action_7.shape[-1]
        report["right_hand_action_dim"] = right_hand_action_7.shape[-1]
        report["hands_action_dim"] = hands_action_14.shape[-1]
    except Exception as exc:
        local_issues.append(
            {
                "severity": "CRITICAL",
                "category": "43d_split",
                "message": f"episode {episode_id}: failed 43D split check: {repr(exc)}",
            }
        )

    if local_issues:
        report["has_issue"] = True
        report["issues"] = "; ".join(x["message"] for x in local_issues)

    return report, local_issues, states, actions


def check_all_parquets(
    parquets: List[Path],
    episodes: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
    issues: IssueCollector,
    max_stats_episodes: int,
) -> Tuple[int, List[Dict[str, Any]], List[np.ndarray], List[np.ndarray]]:
    episode_length_map = {
        int(x["episode_index"]): int(x["length"])
        for x in episodes
        if "episode_index" in x and "length" in x
    }

    valid_task_indices = {
        int(x["task_index"])
        for x in tasks
        if "task_index" in x
    }

    reports: List[Dict[str, Any]] = []
    state_samples: List[np.ndarray] = []
    action_samples: List[np.ndarray] = []
    total_rows = 0

    for i, parquet_path in enumerate(parquets):
        episode_id = episode_id_from_path(parquet_path)
        expected_len = episode_length_map.get(episode_id) if episode_id is not None else None

        report, local_issues, states, actions = check_single_parquet(
            parquet_path=parquet_path,
            expected_episode_length=expected_len,
            valid_task_indices=valid_task_indices,
        )

        reports.append(report)
        issues.extend(local_issues)

        if report.get("rows") is not None:
            total_rows += int(report["rows"])

        if states is not None and actions is not None and i < max_stats_episodes:
            state_samples.append(states)
            action_samples.append(actions)

    return total_rows, reports, state_samples, action_samples


def compute_global_stats(
    state_samples: List[np.ndarray],
    action_samples: List[np.ndarray],
    issues: IssueCollector,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not state_samples or not action_samples:
        issues.add("WARNING", "stats", "No state/action samples available for global statistics")
        return pd.DataFrame(), {}

    states = np.concatenate(state_samples, axis=0)
    actions = np.concatenate(action_samples, axis=0)

    rows: List[Dict[str, Any]] = []

    def add_stats(modality: str, data: np.ndarray) -> None:
        for dim, joint_name in enumerate(EXPECTED_43D_NAMES):
            col = data[:, dim]
            rows.append(
                {
                    "modality": modality,
                    "dim": dim,
                    "joint": joint_name,
                    "min": float(np.min(col)),
                    "max": float(np.max(col)),
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col)),
                    "abs_max": float(np.max(np.abs(col))),
                    "q01": float(np.quantile(col, 0.01)),
                    "q50": float(np.quantile(col, 0.50)),
                    "q99": float(np.quantile(col, 0.99)),
                }
            )

    add_stats("state", states)
    add_stats("action", actions)

    stats_df = pd.DataFrame(rows)

    zero_state = stats_df[
        (stats_df["modality"] == "state") & (stats_df["std"] < 1e-7)
    ][["dim", "joint", "std"]]

    zero_action = stats_df[
        (stats_df["modality"] == "action") & (stats_df["std"] < 1e-7)
    ][["dim", "joint", "std"]]

    if len(zero_action) > 5:
        issues.add(
            "WARNING",
            "stats",
            f"Many action dimensions have near-zero variance: {len(zero_action)}",
        )

    body_state_29, left_hand_state_7, right_hand_state_7, hands_state_14 = make_body_29_and_hands_14(states)
    body_action_29, left_hand_action_7, right_hand_action_7, hands_action_14 = make_body_29_and_hands_14(actions)

    summary = {
        "sampled_frames": int(states.shape[0]),
        "state_global_min": float(states.min()),
        "state_global_max": float(states.max()),
        "state_global_mean": float(states.mean()),
        "state_global_std": float(states.std()),
        "action_global_min": float(actions.min()),
        "action_global_max": float(actions.max()),
        "action_global_mean": float(actions.mean()),
        "action_global_std": float(actions.std()),
        "zero_variance_state_dims": zero_state.to_dict("records"),
        "zero_variance_action_dims": zero_action.to_dict("records"),
        "body_state_29_shape": list(body_state_29.shape),
        "left_hand_state_7_shape": list(left_hand_state_7.shape),
        "right_hand_state_7_shape": list(right_hand_state_7.shape),
        "hands_state_14_shape": list(hands_state_14.shape),
        "body_action_29_shape": list(body_action_29.shape),
        "left_hand_action_7_shape": list(left_hand_action_7.shape),
        "right_hand_action_7_shape": list(right_hand_action_7.shape),
        "hands_action_14_shape": list(hands_action_14.shape),
        "body_action_abs_max": float(np.max(np.abs(body_action_29))),
        "hands_action_abs_max": float(np.max(np.abs(hands_action_14))),
    }

    return stats_df, summary


def check_video_integrity(
    videos: List[Path],
    parquets: List[Path],
    max_video_check: int,
    issues: IssueCollector,
) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []

    try:
        import cv2  # type: ignore
    except Exception:
        issues.add(
            "WARNING",
            "video",
            "opencv-python is not available; skipped video integrity check",
        )
        return reports

    parquet_rows_map: Dict[int, int] = {}
    for parquet_path in parquets:
        episode_id = episode_id_from_path(parquet_path)
        if episode_id is None:
            continue
        try:
            df = pd.read_parquet(parquet_path, columns=["frame_index"])
            parquet_rows_map[episode_id] = len(df)
        except Exception:
            continue

    for video_path in videos[:max_video_check]:
        episode_id = episode_id_from_path(video_path)

        report = {
            "episode_id": episode_id,
            "video_path": str(video_path),
            "opened": False,
            "video_fps": None,
            "video_frames": None,
            "video_width": None,
            "video_height": None,
            "parquet_rows": parquet_rows_map.get(episode_id),
            "frame_count_delta": None,
            "issue": "",
        }

        cap = cv2.VideoCapture(str(video_path))
        opened = bool(cap.isOpened())
        report["opened"] = opened

        if not opened:
            report["issue"] = "failed to open video"
            issues.add(
                "ERROR",
                "video",
                f"Failed to open video: {video_path}",
            )
            cap.release()
            reports.append(report)
            continue

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        report["video_fps"] = fps
        report["video_frames"] = frames
        report["video_width"] = width
        report["video_height"] = height

        if frames <= 0 or width <= 0 or height <= 0:
            report["issue"] = "invalid video metadata"
            issues.add(
                "ERROR",
                "video",
                f"Invalid video metadata: {video_path}, frames={frames}, width={width}, height={height}",
            )

        parquet_rows = report["parquet_rows"]
        if parquet_rows is not None:
            delta = int(frames - parquet_rows)
            report["frame_count_delta"] = delta

            if abs(delta) > 2:
                msg = (
                    f"Video/parquet frame mismatch for episode {episode_id}: "
                    f"video_frames={frames}, parquet_rows={parquet_rows}, delta={delta}"
                )
                report["issue"] = msg
                issues.add("WARNING", "video", msg)

        reports.append(report)

    return reports


def write_reports(
    out_dir: Path,
    dataset_dir: Path,
    issues: IssueCollector,
    info: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    parquets: List[Path],
    videos: List[Path],
    total_rows: int,
    episode_reports: List[Dict[str, Any]],
    stats_df: pd.DataFrame,
    global_stats: Dict[str, Any],
    video_reports: List[Dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    issues.deduplicate()

    with open(out_dir / "issues.txt", "w", encoding="utf-8") as f:
        if not issues.issues:
            f.write("PASS: No structural issues detected.\n")
        else:
            for idx, item in enumerate(issues.issues, 1):
                f.write(
                    f"{idx:03d}. [{item['severity']}] "
                    f"[{item['category']}] {item['message']}\n"
                )

    with open(out_dir / "issues.json", "w", encoding="utf-8") as f:
        json.dump(issues.issues, f, indent=2, ensure_ascii=False)

    summary = {
        "dataset_dir": str(dataset_dir),
        "num_parquets": len(parquets),
        "num_videos": len(videos),
        "sum_parquet_rows": total_rows,
        "info_total_episodes": info.get("total_episodes") if info else None,
        "info_total_frames": info.get("total_frames") if info else None,
        "info_total_videos": info.get("total_videos") if info else None,
        "info_total_tasks": info.get("total_tasks") if info else None,
        "info_fps": info.get("fps") if info else None,
        "tasks": tasks,
        "num_issues": len(issues.issues),
        "issue_count_by_severity": issues.count_by_severity(),
        "has_critical": issues.has_critical(),
        "has_error": issues.has_error(),
        "global_stats": global_stats,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    pd.DataFrame(episode_reports).to_csv(out_dir / "episode_check_report.csv", index=False)

    if not stats_df.empty:
        stats_df.to_csv(out_dir / "state_action_dim_stats.csv", index=False)

    if video_reports:
        pd.DataFrame(video_reports).to_csv(out_dir / "video_check_report.csv", index=False)

    markdown_lines = []
    markdown_lines.append("# 43D LeRobot Dataset Diagnosis Report\n")
    markdown_lines.append(f"- Dataset: `{dataset_dir}`")
    markdown_lines.append(f"- Parquet files: `{len(parquets)}`")
    markdown_lines.append(f"- Video files: `{len(videos)}`")
    markdown_lines.append(f"- Sum parquet rows: `{total_rows}`")
    markdown_lines.append(f"- Issues: `{len(issues.issues)}`")
    markdown_lines.append(f"- Issue count by severity: `{issues.count_by_severity()}`")
    markdown_lines.append("")
    markdown_lines.append("## Expected 43D Split")
    markdown_lines.append("")
    markdown_lines.append("```text")
    markdown_lines.append("0:6    left_leg")
    markdown_lines.append("6:12   right_leg")
    markdown_lines.append("12:15  waist")
    markdown_lines.append("15:22  left_arm")
    markdown_lines.append("22:29  left_hand")
    markdown_lines.append("29:36  right_arm")
    markdown_lines.append("36:43  right_hand")
    markdown_lines.append("")
    markdown_lines.append("body_29 = left_leg + right_leg + waist + left_arm + right_arm")
    markdown_lines.append("hands_14 = left_hand + right_hand")
    markdown_lines.append("```")
    markdown_lines.append("")
    markdown_lines.append("## Issues")
    markdown_lines.append("")

    if not issues.issues:
        markdown_lines.append("PASS: No structural issues detected.")
    else:
        for idx, item in enumerate(issues.issues, 1):
            markdown_lines.append(
                f"{idx}. **{item['severity']} / {item['category']}**: {item['message']}"
            )

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(markdown_lines))


def print_console_summary(
    dataset_dir: Path,
    out_dir: Path,
    issues: IssueCollector,
    parquets: List[Path],
    videos: List[Path],
    total_rows: int,
    global_stats: Dict[str, Any],
) -> None:
    issues.deduplicate()

    print("=" * 100)
    print("43D LeRobot Diagnosis Summary")
    print("=" * 100)
    print(f"Dataset: {dataset_dir}")
    print(f"Parquet files: {len(parquets)}")
    print(f"Video files: {len(videos)}")
    print(f"Sum parquet rows: {total_rows}")
    print(f"Issues: {len(issues.issues)}")
    print(f"Issue count by severity: {issues.count_by_severity()}")

    if global_stats:
        print("\nGlobal state/action stats:")
        for key in [
            "sampled_frames",
            "state_global_min",
            "state_global_max",
            "state_global_mean",
            "state_global_std",
            "action_global_min",
            "action_global_max",
            "action_global_mean",
            "action_global_std",
            "body_action_abs_max",
            "hands_action_abs_max",
        ]:
            print(f"  {key}: {global_stats.get(key)}")

        print("\nZero-variance state dims:")
        print(global_stats.get("zero_variance_state_dims", []))

        print("\nZero-variance action dims:")
        print(global_stats.get("zero_variance_action_dims", []))

    print("\nExpected 43D split:")
    print("  0:6    left_leg")
    print("  6:12   right_leg")
    print("  12:15  waist")
    print("  15:22  left_arm")
    print("  22:29  left_hand")
    print("  29:36  right_arm")
    print("  36:43  right_hand")
    print("  body_29 = 0:6 + 6:12 + 12:15 + 15:22 + 29:36")
    print("  left_hand_7 = 22:29")
    print("  right_hand_7 = 36:43")

    print("\nReports written to:")
    print(f"  {out_dir / 'issues.txt'}")
    print(f"  {out_dir / 'summary.json'}")
    print(f"  {out_dir / 'episode_check_report.csv'}")
    print(f"  {out_dir / 'state_action_dim_stats.csv'}")
    print(f"  {out_dir / 'video_check_report.csv'}")
    print(f"  {out_dir / 'report.md'}")

    if issues.issues:
        print("\nIssues:")
        for idx, item in enumerate(issues.issues, 1):
            print(f"{idx:03d}. [{item['severity']}] [{item['category']}] {item['message']}")
    else:
        print("\nPASS: No structural issues detected.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose a 43D Unitree G1 LeRobot dataset."
    )

    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DEFAULT_DATASET_PATH,
        help="Path to the 43D LeRobot dataset directory.",
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for diagnosis reports. Default: <dataset-dir>/diagnosis_report",
    )

    parser.add_argument(
        "--max-stats-episodes",
        type=int,
        default=200,
        help="Maximum number of episodes used for global state/action statistics.",
    )

    parser.add_argument(
        "--max-video-check",
        type=int,
        default=50,
        help="Maximum number of videos to open and inspect with OpenCV.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else dataset_dir / "diagnosis_report"

    issues = IssueCollector()

    check_layout(dataset_dir, issues)

    parquets, videos = list_files(dataset_dir) if dataset_dir.exists() else ([], [])

    if len(parquets) == 0:
        issues.add("CRITICAL", "layout", f"No parquet files found under {dataset_dir / 'data'}")

    if len(videos) == 0:
        issues.add("WARNING", "layout", f"No mp4 video files found under {dataset_dir / 'videos'}")

    info, modality, episodes, tasks = load_meta(dataset_dir, issues) if dataset_dir.exists() else ({}, {}, [], [])

    if not issues.has_critical():
        check_meta_consistency(
            dataset_dir=dataset_dir,
            info=info,
            modality=modality,
            episodes=episodes,
            tasks=tasks,
            parquets=parquets,
            videos=videos,
            issues=issues,
        )

        check_file_pairing(
            parquets=parquets,
            videos=videos,
            issues=issues,
        )

    total_rows = 0
    episode_reports: List[Dict[str, Any]] = []
    state_samples: List[np.ndarray] = []
    action_samples: List[np.ndarray] = []

    if parquets and not issues.has_critical():
        total_rows, episode_reports, state_samples, action_samples = check_all_parquets(
            parquets=parquets,
            episodes=episodes,
            tasks=tasks,
            issues=issues,
            max_stats_episodes=max(0, args.max_stats_episodes),
        )

        if info and info.get("total_frames") != total_rows:
            issues.add(
                "ERROR",
                "meta",
                f"info.total_frames={info.get('total_frames')}, but sum parquet rows={total_rows}",
            )

    stats_df = pd.DataFrame()
    global_stats: Dict[str, Any] = {}

    if state_samples and action_samples:
        stats_df, global_stats = compute_global_stats(
            state_samples=state_samples,
            action_samples=action_samples,
            issues=issues,
        )

    video_reports: List[Dict[str, Any]] = []
    if videos and args.max_video_check > 0:
        video_reports = check_video_integrity(
            videos=videos,
            parquets=parquets,
            max_video_check=args.max_video_check,
            issues=issues,
        )

    write_reports(
        out_dir=out_dir,
        dataset_dir=dataset_dir,
        issues=issues,
        info=info,
        tasks=tasks,
        parquets=parquets,
        videos=videos,
        total_rows=total_rows,
        episode_reports=episode_reports,
        stats_df=stats_df,
        global_stats=global_stats,
        video_reports=video_reports,
    )

    print_console_summary(
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        issues=issues,
        parquets=parquets,
        videos=videos,
        total_rows=total_rows,
        global_stats=global_stats,
    )

    if issues.has_critical():
        return 2

    if issues.has_error():
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())