"""Frame-aligned EndoMotion reader. One manifest assignment per original episode."""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from EndoWAM.config import FULL, PROCEDURE_INSTRUCTIONS

from .manifest import Source, annotated_episodes, original_episodes, split_name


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
def read_actions(parquet, length):
    info = pq.read_table(
        parquet,
        columns=["action", "frame_index"],
    ).to_pydict()
    actions = np.asarray(info["action"])
    if (
        info["frame_index"] != list(range(length))
        or actions.shape != (length, 3)
        or not np.isin(actions, [-1, 0, 1]).all()
    ):
        raise ValueError(f"Bad index or ternary labels in {parquet}")
    return torch.tensor(actions, dtype=torch.long)


@lru_cache(maxsize=32)
def tracks(path, length):
    boxes = {}
    with path.open() as stream:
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
    return boxes


class EndoMotion(Dataset):
    def __init__(
        self, root, split, *, paper=True, exclude_flagged=False, exclude_single_frame=False
    ):
        self.source = Source(root)
        split = split_name(split)
        self.training = split == "train"
        self.grounding = self.training and not self.source.original_views
        assignments, records = self.source.manifest(paper)
        if self.training and (exclude_flagged or exclude_single_frame):
            raise ValueError("Quality filters apply only to offline evaluation")
        flagged = self.source.evaluation_exclusions(assignments) if exclude_flagged else set()
        if self.source.original_views:
            episodes = original_episodes(records, split)
        else:
            episodes = annotated_episodes(self.source.root, assignments, split)
        # Validate the complete manifest and views before building the evaluation index.
        self.episodes = []
        self.excluded_episodes = []
        for key, episode in episodes:
            if key in flagged or (exclude_single_frame and episode[2] == 1):
                self.excluded_episodes.append({"procedure": key[0], "raw_episode_id": key[1]})
            else:
                self.episodes.append(episode)
        if not self.episodes:
            raise ValueError(f"No {split} episodes remain after selection")
        self.ends = list(accumulate(n for _, _, n in self.episodes))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        base, ep, n = self.episodes[i]
        procedure = base.parts[0]  # Both <procedure> and <procedure>/rotXXX are root-relative.
        t = index - (self.ends[i - 1] if i else 0)
        chunk = f"chunk-{ep // 1000:03d}"
        name = f"episode_{ep:06d}"
        actions = read_actions(
            self.source.file(base / "data" / chunk / f"{name}.parquet"),
            n,
        )
        ids = indices(t, n) if self.training else [t]
        video = base / "videos" / chunk / "observation.images.endoscope" / f"{name}.mp4"
        frames = read_rgb(self.source.file(video), ids)
        steps = t + torch.arange(FULL.horizon)
        sample = {
            "video": torch.stack([frame_tensor(x, FULL.frame_size) for x in frames]),
            "instruction": PROCEDURE_INSTRUCTIONS[procedure],
            "actions": actions[steps.clamp_max(n - 1)],
            "valid": (steps < n)[:, None].expand(-1, 3),
        }
        if self.grounding:
            boxes = tracks(self.source.file(base / "tracks" / f"{name}_tracks.txt"), n)
            crops, tracked = zip(
                *(crop(frame, boxes.get(j)) for j, frame in zip(ids[1:], frames[1:]))
            )
            sample.update(crops=torch.stack(crops), tracked=torch.tensor(tracked))
        return sample
