"""Regression tests for public and annotated episodes, without network access."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from EndoWAM.dataloader import EndoMotion, endomotion, manifest

CSV = """procedure,episode_index,raw_episode_id,split,frames
ercp,0,103,train,2
ercp,1,111,validation,2
ercp,2,124,test,2
"""


@pytest.fixture
def public(tmp_path):
    (tmp_path / "splits.csv").write_text(CSV)
    return tmp_path


@pytest.fixture
def media(monkeypatch):
    paths = []

    def parquet(path, columns):
        paths.append(path)
        return pa.table(
            {
                "frame_index": [0, 1],
                "task_index": [0, 1],
                "action": [[-1, 0, 1], [0, 0, -1]],
            }
        ).select(columns)

    def video(path, ids):
        paths.append(path)
        return [np.zeros((8, 8, 3), dtype=np.uint8)] * len(ids)

    def tasks(path):
        assert path.name == "tasks.jsonl"
        return [{"task_index": 0, "task": "Enter"}, {"task_index": 1, "task": "Traverse"}]

    monkeypatch.setattr(endomotion.pq, "read_table", parquet)
    monkeypatch.setattr(endomotion, "read_rgb", video)
    monkeypatch.setattr(endomotion, "rows", tasks)
    monkeypatch.setattr(endomotion, "tracks", lambda *_: pytest.fail("Unexpected OBB read"))
    return paths


@pytest.mark.parametrize("split,ep", [("train", 0), ("val", 1), ("validation", 1), ("test", 2)])
def test_public_split(public, media, split, ep):
    ds = EndoMotion(public, split, paper=False)
    assert len(ds) == 2 and not ds.grounding
    sample = ds[1]
    assert set(sample) == {"video", "actions", "instruction", "valid"}
    assert sample["video"].shape[0] == (8 if split == "train" else 1)
    assert sample["instruction"] == "Traverse"
    assert sample["actions"][0].tolist() == [0, 0, -1]
    assert sample["valid"].sum() == 3
    assert [path.stem for path in media] == [f"episode_{ep:06d}"] * 2
    assert all("rot000" not in path.parts for path in media)


def test_hub_lazy_and_pinned(public, media, monkeypatch):
    calls = []

    def download(repo, filename, repo_type, revision):
        assert repo == manifest.PUBLIC_REPO and repo_type == "dataset"
        calls.append((filename, revision))
        return str(public / filename)

    monkeypatch.setattr(manifest, "hf_hub_download", download)
    manifest.hub_file.cache_clear()
    try:
        ds = EndoMotion("hf://datasets/" + manifest.PUBLIC_REPO, "test", paper=False)
        assert calls == [("splits.csv", None)]
        assert ds[0]["instruction"] == "Enter"
        assert ds[1]["instruction"] == "Traverse"
        assert calls[1:] == [
            ("ercp/data/chunk-000/episode_000002.parquet", public.name),
            ("ercp/meta/tasks.jsonl", public.name),
            ("ercp/videos/chunk-000/observation.images.endoscope/episode_000002.mp4", public.name),
        ]
    finally:
        manifest.hub_file.cache_clear()


@pytest.mark.parametrize("split", ["val", "test"])
def test_annotated_eval_never_opens_tracks(tmp_path, media, split):
    (tmp_path / "splits.jsonl").write_text(
        '{"procedure":"ercp","raw_episode_id":111,"split":"' + split + '"}\n'
    )
    meta = tmp_path / "ercp/rot000/meta"
    meta.mkdir(parents=True)
    (meta / "episodes.jsonl").write_text('{"episode_index":1,"raw_episode_id":111,"length":2}\n')
    sample = EndoMotion(tmp_path, split, paper=False)[0]
    assert sample["valid"].sum() == 6
    assert "crops" not in sample and "tracked" not in sample
    assert all(Path("rot000") in path.relative_to(tmp_path / "ercp").parents for path in media)


def test_public_manifest_checks(public):
    with pytest.raises(ValueError, match="413"):
        EndoMotion(public, "train")
    for row in ("ercp,3,111,test,2", "ercp,1,555,test,2"):
        (public / "splits.csv").write_text(CSV + row + "\n")
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            EndoMotion(public, "test", paper=False)
