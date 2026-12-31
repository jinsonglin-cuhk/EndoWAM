"""Build a synthetic LeRobot-style fixture without patient data or pretrained models."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def generate(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    splits = [
        dict(procedure="ercp", raw_episode_id=i, split=s)
        for i, s in enumerate(("train", "val", "test"))
    ]
    (root / "splits.jsonl").write_text("".join(json.dumps(x) + "\n" for x in splits))
    for angle in range(0, 360, 45):
        base = root / "ercp" / f"rot{angle:03d}"
        videos = base / "videos/chunk-000/observation.images.endoscope"
        for path in (videos, base / "data/chunk-000", base / "meta", base / "tracks"):
            path.mkdir(parents=True)
        tasks = {"task_index": 0, "task": "Locate the moving disk."}
        (base / "meta/tasks.jsonl").write_text(json.dumps(tasks) + "\n")
        size = 112
        with (base / "meta/episodes.jsonl").open("w") as meta:
            for i in range(3 if angle == 0 else 1):
                name = f"episode_{i:06d}"
                n = 24
                meta.write(json.dumps(dict(raw_episode_id=i, episode_index=i, length=n)) + "\n")
                writer = cv2.VideoWriter(
                    str(videos / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (size, size)
                )
                if not writer.isOpened():
                    raise OSError("OpenCV requires an MPEG-4 encoder")
                tracks = []
                actions = []
                try:
                    for t in range(n):
                        phase = np.deg2rad(angle + 5 * t + 15 * i)
                        dx, dy = np.rint(25 * np.array([np.cos(phase), np.sin(phase)])).astype(int)
                        x, y = 56 + dx, 56 + dy
                        rgb = np.full((size, size, 3), 15, np.uint8)
                        if t != 6:
                            cv2.circle(rgb, (x, y), 10, (245, 160, 80), -1)
                            tracks.append(f"{t},0,{x},{y},24,24,{angle}\n")
                            actions.append([int(np.sign(dx)), int(np.sign(dy)), 0])
                        else:
                            actions.append([0, 0, -1])
                        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        if not angle and i == 2 and t == 0:
                            cv2.imwrite(
                                str(root / "sample.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                            )
                finally:
                    writer.release()
                (base / f"tracks/{name}_tracks.txt").write_text("".join(tracks))
                pq.write_table(
                    pa.table({"action": actions, "frame_index": range(n), "task_index": [0] * n}),
                    base / f"data/chunk-000/{name}.parquet",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
