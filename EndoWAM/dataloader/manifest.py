"""EndoMotion split manifests and lazy access to Hugging Face episode files."""

import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from huggingface_hub import hf_hub_download

PUBLIC_REPO = "BelieverLin22/endowam_pseudo_z60"
SIZES = {"train": 413, "val": 51, "test": 51}
PROCEDURES = {"ureter": 151, "esophagus": 163, "ercp": 201}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def split_name(split):
    return "val" if split == "validation" else split


@lru_cache(maxsize=2048)
def hub_file(repo, filename, revision=None):
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


class Source:
    """Local dataset root or Hub repository, pinned to the downloaded manifest's snapshot."""

    def __init__(self, root):
        name = str(root)
        self.repo = None
        if name.startswith("hf://datasets/") or (name == PUBLIC_REPO and not Path(root).exists()):
            self.repo = name.removeprefix("hf://datasets/")
            manifest = hub_file(self.repo, "splits.csv")
            self.root = manifest.parent
            self.revision = self.root.name
        else:
            self.root = Path(root)
        self.original_views = (self.root / "splits.csv").is_file() and not (
            self.root / "splits.jsonl"
        ).is_file()

    def file(self, relative):
        if self.repo:
            return hub_file(self.repo, relative.as_posix(), self.revision)
        return self.root / relative

    def evaluation_exclusions(self, assignments):
        """Read explicit exclusions from the same snapshot as the full split manifest."""
        path = self.file(Path("quality_flags.csv"))
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"procedure", "raw_episode_id", "exclude_from_evaluation"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Missing required columns in quality_flags.csv")
            flags = {}
            for row in reader:
                key = row["procedure"], row["raw_episode_id"]
                value = (row["exclude_from_evaluation"] or "").strip().lower()
                if key not in assignments or key in flags or value not in {"true", "false"}:
                    raise ValueError(f"Invalid or duplicate quality flag: {row}")
                flags[key] = value == "true"
        return {key for key, exclude in flags.items() if exclude}

    def manifest(self, paper):
        if self.original_views:
            with (self.root / "splits.csv").open(encoding="utf-8-sig", newline="") as f:
                records = list(csv.DictReader(f))
        else:
            records = rows(self.root / "splits.jsonl")
        assignments = {}
        for item in records:
            key = item["procedure"], str(item["raw_episode_id"])
            split = split_name(item["split"])
            if key in assignments or split not in SIZES or key[0] not in PROCEDURES:
                raise ValueError(f"Duplicate or invalid assignment: {item}")
            assignments[key] = split
        if paper and (
            Counter(assignments.values()) != SIZES
            or Counter(p for p, _ in assignments) != PROCEDURES
        ):
            raise ValueError("Expected 413/51/51 originals with Table 6 procedure counts")
        return assignments, records


def partitions(root, *, paper=True):
    return Source(root).manifest(paper)[0]


def original_episodes(records, split):
    """The public CSV distinguishes the original ID from the per-procedure file index."""
    seen = set()
    for row in records:
        proc = row["procedure"]
        ep, n = int(row["episode_index"]), int(row["frames"])
        if (proc, ep) in seen or ep < 0 or n < 1:
            raise ValueError(f"Invalid or duplicate episode index for {proc}: {ep}")
        seen.add((proc, ep))
        if split_name(row["split"]) == split:
            yield (proc, str(row["raw_episode_id"])), (Path(proc), ep, n)


def annotated_episodes(root, assignments, split):
    for procedure in sorted({p for p, _ in assignments}):
        selected = {k for k, v in assignments.items() if k[0] == procedure and v == split}
        if not selected:
            continue
        lengths = {}
        for angle in range(0, 360, 45) if split == "train" else [0]:
            base = Path(procedure) / f"rot{angle:03d}"
            seen = set()
            used = set()
            for meta in rows(root / base / "meta/episodes.jsonl"):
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
                yield key, (base, ep, n)
            if seen != selected:
                raise ValueError(f"Missing {split} episodes in {base}")
