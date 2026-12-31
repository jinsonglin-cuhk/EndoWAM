"""Frame-aligned EndoMotion reader. One manifest assignment per original episode."""

import json
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .config import FULL

SIZES = {"train": 413, "val": 51, "test": 51}
PROCEDURES = {"ureter": 151, "esophagus": 163, "ercp": 201}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def partitions(root, *, paper=True):
    split = {}
    for item in rows(root / "splits.jsonl"):
        key = item["procedure"], str(item["raw_episode_id"])
        if key in split or item["split"] not in SIZES or key[0] not in PROCEDURES:
            raise ValueError(f"Duplicate or invalid assignment: {item}")
        split[key] = item["split"]
    if paper and (Counter(split.values()) != SIZES or Counter(p for p, _ in split) != PROCEDURES):
        raise ValueError("Expected 413/51/51 originals with Table 6 procedure counts")
    return split


def frame_tensor(rgb, size):
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255


def crop(frame, box):
    if box is not None:
        x, y, w, h, a = box
        points = cv2.boxPoints(((x, y), (w, h), a))
        left, top = np.maximum(0, np.floor(points.min(0)).astype(int))
        right, bottom = np.minimum(frame.shape[1::-1], np.ceil(points.max(0)).astype(int))
        if left < right and top < bottom:
            return frame_tensor(frame[top:bottom, left:right], FULL.crop_size), True
    return torch.zeros(3, FULL.crop_size, FULL.crop_size), False


def indices(t, length):
    return [min(t + d, length - 1) for d in FULL.video_offsets]


def read_rgb(path, ids):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.01:
            raise ValueError(f"Expected a 30 fps video: {path}")
        if ids[0] and not cap.set(cv2.CAP_PROP_POS_FRAMES, ids[0]):
            raise OSError(f"Cannot seek in {path}")
        frames = {}
        for i in range(ids[0], ids[-1] + 1):
            if not cap.grab():
                raise OSError(f"Missing frame {i} in {path}")
            if i in ids:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {i} in {path}")
                frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return [frames[i] for i in ids]
    finally:
        cap.release()


@lru_cache(maxsize=32)
def annotations(base, ep, length):
    name = f"episode_{ep:06d}"
    info = pq.read_table(
        base / f"data/chunk-{ep // 1000:03d}/{name}.parquet",
        columns=["action", "task_index", "frame_index"],
    ).to_pydict()
    actions = np.asarray(info["action"])
    if (
        info["frame_index"] != list(range(length))
        or actions.shape != (length, 3)
        or not np.isin(actions, [-1, 0, 1]).all()
    ):
        raise ValueError(f"Bad index or ternary labels in {base}/{name}")
    tasks = {r["task_index"]: r["task"] for r in rows(base / "meta/tasks.jsonl")}
    boxes = {}
    with (base / f"tracks/{name}_tracks.txt").open() as stream:
        for line in stream:
            if not line.strip():
                continue
            fi, _, x, y, w, h, angle = map(float, line.strip().split(","))
            if not fi.is_integer() or not 0 <= fi < length:
                raise ValueError("OBB frame index outside episode")
            if w > 0 and h > 0 and np.isfinite([x, y, w, h, angle]).all():
                old = boxes.get(int(fi))
                if old is None or w * h > old[2] * old[3]:
                    boxes[int(fi)] = (x, y, w, h, angle)
    return torch.tensor(actions, dtype=torch.long), [tasks[n] for n in info["task_index"]], boxes


class EndoMotion(Dataset):
    def __init__(self, root, split, *, paper=True):
        root = Path(root)
        assignments = partitions(root, paper=paper)
        self.training = split == "train"
        self.episodes = []
        for procedure in sorted({p for p, _ in assignments}):
            selected = {k for k, v in assignments.items() if k[0] == procedure and v == split}
            if not selected:
                continue
            lengths = {}
            for angle in range(0, 360, 45) if self.training else [0]:
                base = root / procedure / f"rot{angle:03d}"
                seen = set()
                used = set()
                for meta in rows(base / "meta/episodes.jsonl"):
                    key = (procedure, str(meta["raw_episode_id"]))
                    ep = int(meta["episode_index"])
                    if key not in assignments or ep in used or ep < 0:
                        raise ValueError(f"Invalid episode mapping in {base}")
                    used.add(ep)
                    if key not in selected:
                        continue
                    n = int(meta["length"])
                    if key in seen or n < 1 or n != lengths.setdefault(key, n):
                        raise ValueError(f"Duplicate or misaligned view for {key}")
                    seen.add(key)
                    self.episodes.append((base, ep, n))
                if seen != selected:
                    raise ValueError(f"Missing {split} episodes in {base}")
        if not self.episodes:
            raise ValueError(f"No {split} episodes")
        self.ends = list(accumulate(n for _, _, n in self.episodes))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        base, ep, n = self.episodes[i]
        t = index - (self.ends[i - 1] if i else 0)
        actions, instructions, boxes = annotations(base, ep, n)
        ids = indices(t, n) if self.training else [t]
        frames = read_rgb(
            base
            / f"videos/chunk-{ep // 1000:03d}/observation.images.endoscope/episode_{ep:06d}.mp4",
            ids,
        )
        steps = t + torch.arange(FULL.horizon)
        sample = {
            "video": torch.stack([frame_tensor(x, FULL.frame_size) for x in frames]),
            "instruction": instructions[t],
            "actions": actions[steps.clamp_max(n - 1)],
            "valid": (steps < n)[:, None].expand(-1, 3),
        }
        if self.training:
            crops, tracked = zip(
                *(crop(frame, boxes.get(j)) for j, frame in zip(ids[1:], frames[1:]))
            )
            sample.update(crops=torch.stack(crops), tracked=torch.tensor(tracked))
        return sample
