"""Save only LoRA and the two trained heads. Frozen weights stay external."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "endowam-full-v1"


def save(model, path, step, smoke):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    state = {
        k: v.detach().cpu().contiguous() for k, v in model.named_parameters() if v.requires_grad
    }
    save_file(state, str(tmp), metadata={"format": FORMAT, "step": str(step), "smoke": str(smoke)})
    tmp.replace(path)


@torch.no_grad()
def load_policy(model, path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        info = f.metadata() or {}
        if info.get("format") != FORMAT:
            raise ValueError(
                "Expected a Full release adapter. Legacy causal checkpoints are incompatible."
            )
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        keys = {k for k in f.keys() if not k.startswith("grounding.")}
        if keys != set(params):
            raise ValueError(f"Adapter mismatch: {sorted(keys ^ set(params))[:5]}")
        for k, p in params.items():
            value = f.get_tensor(k)
            if value.shape != p.shape:
                raise ValueError(f"Incompatible shape for {k}")
            p.copy_(value)
        return info
