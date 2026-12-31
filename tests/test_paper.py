import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from EndoWAM.config import FULL, PROCEDURE_INSTRUCTIONS
from EndoWAM.dataloader.endomotion import EndoMotion, indices
from EndoWAM.dataloader.manifest import partitions
from EndoWAM.model.modules.action_model.action_expert import ActionExpert, action_loss
from EndoWAM.model.modules.grounding_model.grounding_dit import GroundingHead
from EndoWAM.model.modules.world_model.cosmos import Cosmos
from EndoWAM.training.train_endowam import lr
from EndoWAM.training.trainer_utils.checkpoint import load_policy, save


def test_full_config():
    assert FULL.gpus * FULL.batch * FULL.accumulation == 128
    assert (FULL.gpus, FULL.batch, FULL.accumulation) == (4, 4, 8)
    assert (FULL.rank, FULL.alpha, FULL.dropout) == (32, 64, 0.02)
    assert FULL.grounding_samples == 4
    assert FULL.steps == 100000
    assert FULL.feature_block == 17
    assert FULL.grounding_offsets == (2, 4, 6, 8, 10, 12, 14)
    assert indices(5, 10) == [5, 7, 9, 9, 9, 9, 9, 9]
    for peak in [FULL.head_lr, FULL.backbone_lr]:
        assert lr(peak, 500) == peak
        assert lr(peak, 100000) == 5e-7
        assert lr(peak, 1) == pytest.approx(peak / 500)


def test_dataset(tmp_path, monkeypatch):
    d = tmp_path
    splits = ("train", "val", "test")
    manifest = [
        {"procedure": "ercp", "raw_episode_id": i, "split": split} for i, split in enumerate(splits)
    ]
    episodes = [{"raw_episode_id": i, "episode_index": i, "length": 24} for i in range(3)]

    def read_rows(path):
        if path.name == "splits.jsonl":
            return manifest
        assert path.name == "episodes.jsonl"
        return episodes if path.parents[1].name == "rot000" else episodes[:1]

    monkeypatch.setattr("EndoWAM.dataloader.manifest.rows", read_rows)
    with pytest.raises(ValueError, match="413"):
        EndoMotion(d, "train")
    train = EndoMotion(d, "train", paper=False)
    assert len(train) == 8 * 24
    assert all(ep == 0 for _, ep, _ in train.episodes)
    assert EndoMotion(d, "val", paper=False).episodes[0][1] == 1
    assert EndoMotion(d, "test", paper=False).episodes[0][1] == 2
    actions = torch.zeros(24, 3, dtype=torch.long)
    boxes = dict.fromkeys((2, 4, 8, 10, 12, 14, 23), (8, 8, 4, 4, 0))
    frame = np.ones((16, 16, 3), dtype=np.uint8)
    monkeypatch.setattr("EndoWAM.dataloader.endomotion.read_actions", lambda *_: actions)
    monkeypatch.setattr("EndoWAM.dataloader.endomotion.tracks", lambda *_: boxes)
    monkeypatch.setattr(
        "EndoWAM.dataloader.endomotion.read_rgb", lambda path, ids: [frame] * len(ids)
    )
    batch = train[0]
    assert batch["video"].shape == (8, 3, 224, 224)
    assert batch["crops"].shape == (7, 3, 64, 64)
    assert batch["tracked"].tolist() == [True, True, False, True, True, True, True]
    assert batch["valid"].all()
    assert not batch["crops"][2].any()
    assert (
        train[len(train) - 1]["instruction"]
        == batch["instruction"]
        == PROCEDURE_INSTRUCTIONS["ercp"]
    )
    tail = train[23]
    assert tail["valid"].sum() == 3
    assert torch.equal(tail["crops"][0], tail["crops"][-1])


def test_queries_are_bidirectional():
    torch.manual_seed(0)
    head = ActionExpert(context=16, width=24, heads=3, layers=2, mlp=32).eval()
    logits = head(torch.randn(1, 16, 2, 3, 3))
    assert logits.shape == (1, 16, 3, 3)
    logits[0, 0].sum().backward()
    assert head.queries.grad[-1].abs().sum() > 0
    labels = torch.zeros(1, 16, 3, dtype=torch.long)
    valid = torch.ones_like(labels, dtype=torch.bool)
    valid[:, 1:] = False
    assert action_loss(torch.zeros_like(logits), labels, valid).item() == pytest.approx(math.log(3))


def test_grounding_validity_and_gradient():
    head = GroundingHead(12, latent_channels=2, hidden_dim=24, num_heads=3, depth=1)
    hidden = torch.randn(2, 12, 3, 2, 2, requires_grad=True)
    target = torch.randn(2, 2, 7, 2, 2)
    valid = torch.zeros(2, 7, dtype=torch.bool)
    assert head(hidden, target, valid).item() == 0
    valid[0, 0] = True
    # AdaLN-Zero initially gives zero output. Exercise the context path after initialization.
    nn.init.normal_(head.dit.final_layer.linear.weight)
    nn.init.normal_(head.dit.final_layer.adaLN_modulation[-1].weight)
    loss = head(hidden, target, valid)
    loss.backward()
    assert torch.isfinite(loss) and hidden.grad[0].abs().sum() > 0
    assert hidden.grad[1].abs().sum() == 0


def test_policy_features_exclude_ground_truth():
    calls = []
    block = nn.Linear(2, 2, bias=False)

    def record(current, future, time, text):
        calls.append((future.detach().clone(), time.clone()))
        return block(torch.cat([current, future], 2).flatten(2).transpose(1, 2))

    stub = SimpleNamespace(
        transformer=SimpleNamespace(transformer_blocks=[None] * 17 + [block]),
        slots=2,
        patch=(1, 1, 1),
        video_pass=record,
    )
    current = torch.ones(1, 2, 1, 2, 2)
    hidden = Cosmos.features(stub, current, None)
    assert hidden.shape == (1, 2, 3, 2, 2)
    assert len(calls) == 1 and calls[0][1].item() == pytest.approx(200 / 201)
    assert not block._forward_hooks
    hidden.sum().backward()
    assert block.weight.grad.abs().sum() > 0


def test_release_adapter(tmp_path):
    source = nn.ModuleDict({"action": nn.Linear(2, 2), "grounding": nn.Linear(2, 3)})
    path = tmp_path / "adapter.safetensors"
    save(source, path, 1, True)
    target = nn.ModuleDict({"action": nn.Linear(2, 2)})
    assert load_policy(target, path)["smoke"] == "True"
    assert torch.equal(source.action.weight, target.action.weight)
    with pytest.raises(ValueError, match="shape"):
        load_policy(nn.ModuleDict({"action": nn.Linear(3, 2)}), path)


def test_video_flow_uses_clean_condition_and_all_future_frames():
    current = torch.randn(2, 3, 1, 2, 2)
    video = torch.randn(2, 8, 3, 2, 2)
    calls = []

    def encode(clip):
        assert clip.shape[1] == 9
        assert torch.equal(clip[:, :8], video)
        assert torch.equal(clip[:, 8], video[:, 7])
        return clip[:, ::4].transpose(1, 2)

    def video_pass(cond, mixed, time, text):
        assert cond is current
        assert time.shape == (2, 1, 1, 1, 1)
        assert ((time > 0) & (time < 1)).all()
        calls.append(time)
        target = video[:, [4, 7]].transpose(1, 2)
        velocity = (mixed - target) / time
        return torch.cat([torch.ones_like(cond) * 99, velocity], dim=2)

    stub = SimpleNamespace(stride=4, slots=2, encode=encode, video_pass=video_pass)
    torch.manual_seed(12)
    assert Cosmos.video_loss(stub, current, video, None).item() < 1e-10
    assert len(calls) == 1


def test_full_counts_and_cross_split_rejection(tmp_path):
    from EndoWAM.dataloader.manifest import PROCEDURES

    rows = []
    for procedure, n in PROCEDURES.items():
        for i in range(n):
            split = "train" if len(rows) < 413 else ("val" if len(rows) < 464 else "test")
            rows.append(dict(procedure=procedure, raw_episode_id=i, split=split))
    path = tmp_path / "splits.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(partitions(tmp_path)) == 515
    with path.open("a") as f:
        f.write(json.dumps({**rows[0], "split": "test"}))
    with pytest.raises(ValueError, match="Duplicate"):
        partitions(tmp_path)
