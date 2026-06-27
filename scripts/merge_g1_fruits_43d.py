from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import pandas as pd

TASK_FALLBACK = {
    "g1-pick-apple": "Pick the apple from the table and place it into the basket.",
    "g1-pick-pear": "Pick the pear from the table and place it into the basket.",
    "g1-pick-grapes": "Pick the grapes from the table and place them into the basket.",
    "g1-pick-starfruit": "Pick the starfruit from the table and place it into the basket.",
}

def read_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def get_task_text(row):
    for key in ["task", "task_description", "instruction", "language_instruction"]:
        if key in row:
            return row[key]
    return None

def finite_array(x):
    arr = np.asarray(x, dtype=np.float32)
    return np.all(np.isfinite(arr))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-len", type=int, default=32)
    parser.add_argument(
        "--include",
        nargs="*",
        default=[
            "g1-pick-apple",
            "g1-pick-pear",
            "g1-pick-grapes",
            "g1-pick-starfruit",
        ],
    )
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out = Path(args.out)

    if out.exists():
        raise RuntimeError(f"Output directory already exists: {out}")

    roots = []
    for name in args.include:
        root = src_root / name
        if (root / "meta" / "modality.json").exists():
            roots.append(root)
        else:
            print(f"[WARN] Skip missing dataset root: {root}")

    if not roots:
        raise RuntimeError("No valid dataset roots found.")

    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)

    # All four fruit datasets use the same 43D modality layout.
    shutil.copy2(roots[0] / "meta" / "modality.json", out / "meta" / "modality.json")

    task_text_to_new_index = {}
    new_tasks = []
    new_episodes = []
    summary_rows = []

    def map_task_text(task_text):
        if task_text not in task_text_to_new_index:
            new_idx = len(task_text_to_new_index)
            task_text_to_new_index[task_text] = new_idx
            new_tasks.append({
                "task_index": new_idx,
                "task": task_text,
            })
        return task_text_to_new_index[task_text]

    new_episode_index = 0
    global_frame_index = 0
    kept = 0
    skipped = 0

    for root in roots:
        dataset_name = root.name
        print(f"\n[INFO] Processing {dataset_name}")

        old_task_rows = read_jsonl(root / "meta" / "tasks.jsonl")
        old_task_map = {}
        for row in old_task_rows:
            if "task_index" in row:
                txt = get_task_text(row)
                if txt is not None:
                    old_task_map[int(row["task_index"])] = txt

        fallback_text = TASK_FALLBACK.get(dataset_name, dataset_name)

        parquet_files = sorted((root / "data").rglob("episode_*.parquet"))

        for pq in parquet_files:
            old_episode_index = int(pq.stem.split("_")[-1])
            df = pd.read_parquet(pq)
            n = len(df)

            reason = ""
            if n < args.min_len:
                reason = f"too_short_{n}"
            elif "observation.state" not in df.columns:
                reason = "missing_observation_state"
            elif "action" not in df.columns:
                reason = "missing_action"
            elif not df["observation.state"].map(finite_array).all():
                reason = "nan_or_inf_in_state"
            elif not df["action"].map(finite_array).all():
                reason = "nan_or_inf_in_action"
            else:
                state_dim = len(df["observation.state"].iloc[0])
                action_dim = len(df["action"].iloc[0])
                if state_dim != 43 or action_dim != 43:
                    reason = f"bad_dim_state_{state_dim}_action_{action_dim}"

            if reason:
                skipped += 1
                summary_rows.append({
                    "src_dataset": dataset_name,
                    "old_episode_index": old_episode_index,
                    "new_episode_index": "",
                    "length": n,
                    "status": "skipped",
                    "reason": reason,
                    "task": "",
                    "video_copied": False,
                })
                continue

            if "task_index" in df.columns:
                old_task_index = int(df["task_index"].iloc[0])
                task_text = old_task_map.get(old_task_index, fallback_text)
            else:
                old_task_index = None
                task_text = fallback_text

            new_task_index = map_task_text(task_text)

            df = df.copy()

            if "episode_index" in df.columns:
                df["episode_index"] = new_episode_index

            if "frame_index" in df.columns:
                df["frame_index"] = np.arange(n)

            if "index" in df.columns:
                df["index"] = np.arange(global_frame_index, global_frame_index + n)

            if "task_index" in df.columns:
                df["task_index"] = new_task_index
            else:
                df["task_index"] = new_task_index

            out_pq = out / "data" / "chunk-000" / f"episode_{new_episode_index:06d}.parquet"
            df.to_parquet(out_pq, index=False)

            # Copy videos while preserving relative directory structure.
            video_copied = False
            src_video_root = root / "videos"
            if src_video_root.exists():
                for src_mp4 in src_video_root.rglob(f"episode_{old_episode_index:06d}.mp4"):
                    rel = src_mp4.relative_to(src_video_root)
                    dst_rel = rel.with_name(f"episode_{new_episode_index:06d}.mp4")
                    dst_mp4 = out / "videos" / dst_rel
                    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_mp4, dst_mp4)
                    video_copied = True

            new_episodes.append({
                "episode_index": new_episode_index,
                "tasks": [new_task_index],
                "length": n,
            })

            summary_rows.append({
                "src_dataset": dataset_name,
                "old_episode_index": old_episode_index,
                "new_episode_index": new_episode_index,
                "length": n,
                "status": "kept",
                "reason": "",
                "task": task_text,
                "video_copied": video_copied,
            })

            new_episode_index += 1
            global_frame_index += n
            kept += 1

    write_jsonl(out / "meta" / "tasks.jsonl", new_tasks)
    write_jsonl(out / "meta" / "episodes.jsonl", new_episodes)

    src_info_path = roots[0] / "meta" / "info.json"
    if src_info_path.exists():
        try:
            info = json.loads(src_info_path.read_text())
        except Exception:
            info = {}
    else:
        info = {}

    info["total_episodes"] = kept
    info["total_frames"] = global_frame_index
    info["total_tasks"] = len(new_tasks)
    info["description"] = "Merged 43D Unitree G1 fruit pick-and-place dataset for GR00T N1.7 NEW_EMBODIMENT fine-tuning."

    (out / "meta" / "info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False)
    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "merge_summary.csv", index=False)

    print("\n========== Merge Finished ==========")
    print(f"Output directory : {out}")
    print(f"Kept episodes    : {kept}")
    print(f"Skipped episodes : {skipped}")
    print(f"Total frames     : {global_frame_index}")
    print(f"Total tasks      : {len(new_tasks)}")
    print(f"Summary CSV      : {out / 'merge_summary.csv'}")

if __name__ == "__main__":
    main()
