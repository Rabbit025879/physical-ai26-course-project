"""Save one PNG per episode with camera snapshots at the key moments of cup stacking.

For documenting good and bad demonstrations without opening a viewer: each sheet
has one column per key moment and two rows (front camera, wrist camera), with
the episode's QC numbers in the title.

Key moments, found from the recorded data:
  start   first recorded frame
  grasp   gripper command switches to close
  lift    blue cup first rises 2 cm above its start height
  place   gripper command switches back to open (cup released on the pink cup)
  end     last frame

Frames are cut from the dataset's own videos with ffmpeg, so the images are
exactly what the policy is trained on.

Usage (general environment, from the repository root):
  .venv/bin/python scripts/viz/episode_snapshot_sheet.py datasets/physical-ai-g3/cup-stacking-r1-improve2 \\
      --episodes 0 5 183 --out-dir outputs/snapshots/r1-improve2
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

CAMERAS = ("front", "wrist")
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def load_episode(dataset: str, episode: int) -> pd.DataFrame:
    """All frames of one episode, sorted, with action and object positions."""
    cols = ["episode_index", "frame_index", "action", "object_position.blue_cup", "object_position.pink_cup"]
    files = sorted(glob.glob(os.path.join(dataset, "data", "**", "*.parquet"), recursive=True))
    parts = [pd.read_parquet(f, columns=cols, filters=[("episode_index", "==", episode)]) for f in files]
    df = pd.concat(parts).sort_values("frame_index").reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"episode {episode} not found in {dataset}")
    return df


def key_frames(df: pd.DataFrame) -> dict[str, int]:
    """Frame index of each key moment (see module docstring); a moment that never happens is left out."""
    gripper = np.stack(df["action"].to_numpy())[:, -1]
    blue_z = np.stack(df["object_position.blue_cup"].to_numpy())[:, 2]
    closed = gripper < 0
    frames = {"start": 0}
    if closed.any():
        grasp = int(np.argmax(closed))
        frames["grasp"] = grasp
        reopened = np.flatnonzero(~closed[grasp:])
        if reopened.size:
            frames["place"] = grasp + int(reopened[0])
    lifted = np.flatnonzero(blue_z > blue_z[0] + 0.02)
    if lifted.size:
        frames["lift"] = int(lifted[0])
    frames["end"] = len(df) - 1
    order = ["start", "grasp", "lift", "place", "end"]
    return {k: frames[k] for k in order if k in frames}


def episode_video_info(dataset: str, episode: int, camera: str) -> tuple[str, float]:
    """(video file, start time of the episode in that file) for one camera."""
    files = sorted(glob.glob(os.path.join(dataset, "meta", "episodes", "**", "*.parquet"), recursive=True))
    meta = pd.concat(pd.read_parquet(f) for f in files)
    row = meta[meta["episode_index"] == episode].iloc[0]
    key = f"videos/observation.images.{camera}"
    chunk, file = int(row[f"{key}/chunk_index"]), int(row[f"{key}/file_index"])
    path = os.path.join(dataset, "videos", f"observation.images.{camera}", f"chunk-{chunk:03d}", f"file-{file:03d}.mp4")
    return path, float(row[f"{key}/from_timestamp"])


def grab_frame(video: str, t: float, out_png: str, fps: int = 60) -> Image.Image:
    """Decode the frame whose timestamp is t (s) with ffmpeg.

    ffmpeg returns the first frame with timestamp >= the seek time. Seeking exactly
    to t can round up past it and return the NEXT frame -- for an episode's last
    frame that is the first frame of the next episode (a different scene). Seeking a
    quarter frame early avoids that.
    """
    seek = max(0.0, t - 0.25 / fps)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{seek:.5f}", "-i", video, "-frames:v", "1", out_png],
        check=True,
    )
    return Image.open(out_png).convert("RGB")


def make_sheet(dataset: str, episode: int, fps: int, title: str, out_png: str, thumb_w: int = 320) -> None:
    df = load_episode(dataset, episode)
    moments = key_frames(df)
    thumb_h = thumb_w * 3 // 4
    label_h, title_h = 22, 30
    sheet = Image.new("RGB", (thumb_w * len(moments), title_h + 2 * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT_PATH, 14) if os.path.exists(FONT_PATH) else ImageFont.load_default()
    draw.text((6, 6), title, fill="black", font=font)
    with tempfile.TemporaryDirectory() as tmp:
        for row, camera in enumerate(CAMERAS):
            video, t0 = episode_video_info(dataset, episode, camera)
            for col, (name, frame) in enumerate(moments.items()):
                img = grab_frame(video, t0 + frame / fps, os.path.join(tmp, f"{camera}_{name}.png"), fps)
                x, y = col * thumb_w, title_h + row * (thumb_h + label_h)
                draw.text((x + 4, y + 3), f"{camera} · {name} (frame {frame})", fill="black", font=font)
                sheet.paste(img.resize((thumb_w, thumb_h)), (x, y + label_h))
    sheet.save(out_png)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="datasets/<org>/<name>")
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--out-dir", default="outputs/snapshots")
    p.add_argument("--qc-json", help="optional qc_dataset.py --json output; its issues go into the sheet title")
    a = p.parse_args()

    import json

    fps = json.load(open(os.path.join(a.dataset, "meta", "info.json")))["fps"]
    issues = {}
    if a.qc_json:
        issues = {e["episode"]: e["issues"] for e in json.load(open(a.qc_json))["episodes"]}
    os.makedirs(a.out_dir, exist_ok=True)
    name = os.path.basename(os.path.normpath(a.dataset))
    for ep in a.episodes:
        label = ", ".join(issues.get(ep, [])) or ("QC passed" if a.qc_json else "")
        title = f"{name}  episode {ep}  {label}".strip()
        out = os.path.join(a.out_dir, f"{name}_ep{ep:04d}.png")
        make_sheet(a.dataset, ep, fps, title, out)
        print(out)


if __name__ == "__main__":
    main()
