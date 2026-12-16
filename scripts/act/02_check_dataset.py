"""Download a dataset and decode one frame of each camera; print action/state sanity info.
Usage (in .venv): python scripts/act/02_check_dataset.py physical-ai-g3/cup-stacking-smoke
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = sys.argv[1] if len(sys.argv) > 1 else "physical-ai-g3/cup-stacking-smoke"
root = Path("datasets") / repo_id
ds = LeRobotDataset(repo_id, root=root)
print(f"{repo_id}: episodes={ds.num_episodes} frames={ds.num_frames} fps={ds.fps}")
print("features:", {k: v.get("shape") for k, v in ds.features.items()})

vid = next(root.glob("videos/**/*.mp4"), None)
if vid:
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,width,height,pix_fmt", "-of", "csv=p=0", str(vid)],
                           capture_output=True, text=True).stdout.strip()
    print("video codec:", vid.name, codec)

t = time.time(); item = ds[0]; print(f"decode frame 0: {time.time()-t:.2f}s")
for k in ("observation.images.front", "observation.images.wrist"):
    x = item[k]; print(k, tuple(x.shape), x.dtype, f"min={x.min():.3f} max={x.max():.3f} mean={x.mean():.3f}")
print("observation.state", item["observation.state"].tolist())
print("action", item["action"].tolist())

# whole-episode action check: gripper values and joint range
hf = ds.hf_dataset.with_format("numpy")
a = np.stack(hf["action"]); s = np.stack(hf["observation.state"])
print("action dim", a.shape[1], "gripper unique", np.unique(a[:, 7])[:10])
print("action[0:7] min", a[:, :7].min(0).round(3), "max", a[:, :7].max(0).round(3))
print("max |action[0:7] - state[0:7]| (abs target sanity):", np.abs(a[:, :7] - s[:, :7]).max().round(3))
