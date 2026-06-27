from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1",
    repo_type="dataset",
    local_dir="datasets/PhysicalAI-Robotics-GR00T-Teleop-G1",
    max_workers=1,
)
