"""Regression tests for public and annotated episodes, without network access."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from EndoWAM.config import PROCEDURE_INSTRUCTIONS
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
        assert set(columns) == {"frame_index", "action"}
        paths.append(path)
        return pa.table(
            {
                "frame_index": [0, 1],
                "action": [[-1, 0, 1], [0, 0, -1]],
            }
        ).select(columns)

    def video(path, ids):
        paths.append(path)
        return [np.zeros((8, 8, 3), dtype=np.uint8)] * len(ids)

    monkeypatch.setattr(endomotion.pq, "read_table", parquet)
    monkeypatch.setattr(endomotion, "read_rgb", video)
    monkeypatch.setattr(endomotion, "tracks", lambda *_: pytest.fail("Unexpected OBB read"))
    return paths


@pytest.mark.parametrize("split,ep", [("train", 0), ("val", 1), ("validation", 1), ("test", 2)])
def test_public_split(public, media, split, ep):
    ds = EndoMotion(public, split, paper=False)
    assert len(ds) == 2 and not ds.grounding
    sample = ds[1]
    assert set(sample) == {"video", "actions", "instruction", "valid"}
    assert sample["video"].shape[0] == (8 if split == "train" else 1)
    assert sample["instruction"] == PROCEDURE_INSTRUCTIONS["ercp"]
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
        assert ds[0]["instruction"] == ds[1]["instruction"] == PROCEDURE_INSTRUCTIONS["ercp"]
        assert calls[1:] == [
            ("ercp/data/chunk-000/episode_000002.parquet", public.name),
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
    assert sample["instruction"] == PROCEDURE_INSTRUCTIONS["ercp"]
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


def test_procedure_instructions_are_fixed_across_frames(public, media):
    (public / "splits.csv").write_text(
        "procedure,episode_index,raw_episode_id,split,frames\n"
        "ureter,0,1,test,2\nesophagus,0,1,test,2\nercp,0,1,test,2\n"
    )
    ds = EndoMotion(public, "test", paper=False)
    assert set(PROCEDURE_INSTRUCTIONS) == set(manifest.PROCEDURES)
    for i, expected in enumerate(
        (
            "Navigate the ureteroscope through the ureter and locate the target.",
            "Navigate the endoscope through the esophagus and locate the target.",
            "Navigate the endoscope toward the target papilla.",
        )
    ):
        assert ds[2 * i]["instruction"] == ds[2 * i + 1]["instruction"] == expected


FLAGS = """procedure,raw_episode_id,exclude_from_evaluation
ureter,151,true
ercp,151,false
"""


def test_quality_flags_and_single_frame_are_independent(public):
    (public / "splits.csv").write_text(
        CSV + "ureter,150,151,test,1\nercp,150,151,test,1\nureter,151,152,test,3\n"
    )
    (public / "quality_flags.csv").write_text(FLAGS)
    raw = EndoMotion(public, "test", paper=False)
    assert len(raw) == 7 and raw.excluded_episodes == []
    filtered = EndoMotion(public, "test", paper=False, exclude_flagged=True)
    assert len(filtered) == 6 and filtered.ends == [2, 3, 6]
    assert filtered.excluded_episodes == [{"procedure": "ureter", "raw_episode_id": "151"}]
    assert filtered.episodes == [raw.episodes[i] for i in (0, 2, 3)]
    both = EndoMotion(public, "test", paper=False, exclude_flagged=True, exclude_single_frame=True)
    assert len(both) == 5 and len(both.excluded_episodes) == 2
    assert len(EndoMotion(public, "validation", paper=False, exclude_flagged=True)) == 2
    with pytest.raises(ValueError, match="offline evaluation"):
        EndoMotion(public, "train", paper=False, exclude_flagged=True)
    with pytest.raises(ValueError, match="413"):
        EndoMotion(public, "test", exclude_flagged=True)


def test_quality_file_errors_and_legacy_fallback(public):
    with pytest.raises(FileNotFoundError, match="quality_flags"):
        EndoMotion(public, "test", paper=False, exclude_flagged=True)
    assert len(EndoMotion(public, "test", paper=False, exclude_single_frame=True)) == 2
    for records in ("ercp,124,maybe", "ercp,124,true\nercp,124,false", "ercp,999,true"):
        (public / "quality_flags.csv").write_text(FLAGS.splitlines()[0] + "\n" + records)
        with pytest.raises(ValueError, match="quality flag"):
            EndoMotion(public, "test", paper=False, exclude_flagged=True)
    (public / "quality_flags.csv").write_text(FLAGS.splitlines()[0] + "\nercp,124,true\n")
    with pytest.raises(ValueError, match="No test episodes"):
        EndoMotion(public, "test", paper=False, exclude_flagged=True)


def test_quality_flags_use_manifest_revision(public, monkeypatch):
    calls = []

    def download(repo, filename, repo_type, revision):
        calls.append((filename, revision))
        return str(public / filename)

    (public / "splits.csv").write_text(CSV + "ureter,150,151,test,1\nercp,150,151,test,1\n")
    (public / "quality_flags.csv").write_text(FLAGS)
    monkeypatch.setattr(manifest, "hf_hub_download", download)
    manifest.hub_file.cache_clear()
    try:
        ds = EndoMotion("hf://datasets/test/repo", "test", paper=False, exclude_flagged=True)
        assert len(ds) == 3
        assert calls == [("splits.csv", None), ("quality_flags.csv", public.name)]
    finally:
        manifest.hub_file.cache_clear()


def test_quality_flags_annotated_layout(tmp_path):
    (tmp_path / "splits.jsonl").write_text(
        '{"procedure":"ureter","raw_episode_id":151,"split":"test"}\n'
        '{"procedure":"ureter","raw_episode_id":152,"split":"test"}\n'
    )
    meta = tmp_path / "ureter/rot000/meta"
    meta.mkdir(parents=True)
    (meta / "episodes.jsonl").write_text(
        '{"episode_index":12,"raw_episode_id":151,"length":1}\n'
        '{"episode_index":13,"raw_episode_id":152,"length":3}\n'
    )
    (tmp_path / "quality_flags.csv").write_text(FLAGS.splitlines()[0] + "\nureter,151,true\n")
    ds = EndoMotion(tmp_path, "test", paper=False, exclude_flagged=True)
    assert ds.episodes == [(Path("ureter/rot000"), 13, 3)]
