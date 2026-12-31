"""Train Full EndoWAM with DeepSpeed ZeRO-2."""

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from EndoWAM.config import FULL, PROCEDURE_INSTRUCTIONS
from EndoWAM.dataloader.endomotion import EndoMotion
from EndoWAM.model import EndoWAM
from EndoWAM.training.trainer_utils.checkpoint import save


def lr(peak, step):
    if step <= FULL.warmup:
        return peak * step / FULL.warmup
    phase = (step - FULL.warmup) / (FULL.steps - FULL.warmup)
    return FULL.min_lr + (peak - FULL.min_lr) * 0.5 * (1 + math.cos(math.pi * phase))


def device_batch(batch, device):
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Annotated EndoMotion training directory")
    for key in ("backbone", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run one update on a prepared dataset without enforcing paper split counts.",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--backend", choices=["nccl", "gloo"], default="nccl")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    dataset = EndoMotion(args.data, "train", paper=not args.smoke)
    if not dataset.grounding:
        p.error(
            "Full EndoWAM training requires rotated views and OBB tracks. "
            "Use the public original views for offline action evaluation or prepare "
            "the annotated training layout in docs/dataset.md."
        )
    size = int(os.getenv("WORLD_SIZE", "1"))
    distributed = size == FULL.gpus
    if not distributed and not (args.smoke and size == 1):
        p.error("Use torchrun with 4 processes for Full or a single process for --smoke")
    if not torch.cuda.is_available():
        p.error("Training requires CUDA")
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        p.error("Training requires BF16")
    if distributed:
        dist.init_process_group(args.backend)
    rank = int(os.getenv("RANK", "0"))
    batch, acc = (FULL.batch, FULL.accumulation) if distributed else (1, 1)
    steps = 1 if args.smoke else FULL.steps
    sampler = DistributedSampler(
        dataset, num_replicas=size, rank=rank, shuffle=True, seed=args.seed, drop_last=True
    )
    loader = DataLoader(
        dataset,
        batch_size=batch,
        sampler=sampler,
        drop_last=True,
        pin_memory=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        multiprocessing_context="spawn" if args.workers else None,
    )
    if not len(loader):
        raise ValueError("Training set too small")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    if distributed:
        dist.barrier()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "recipe.json").write_text(
            json.dumps(
                dict(
                    full=asdict(FULL),
                    procedure_instructions=PROCEDURE_INSTRUCTIONS,
                    smoke=args.smoke,
                    backend=args.backend if distributed else None,
                    seed=args.seed,
                    world_size=size,
                    batch_size=batch,
                    accumulation=acc,
                    updates=steps,
                ),
                indent=2,
            )
        )
    torch.manual_seed(args.seed)
    model = EndoWAM(args.backbone).cuda().train()
    groups = [
        {"params": [p for p in module.parameters() if p.requires_grad], "lr": peak}
        for module, peak in [
            (model.cosmos, FULL.backbone_lr),
            (model.action, FULL.head_lr),
            (model.grounding, FULL.head_lr),
        ]
    ]
    optimizer = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=FULL.weight_decay
    )
    if distributed:
        import deepspeed

        config = {
            "train_micro_batch_size_per_gpu": batch,
            "gradient_accumulation_steps": acc,
            "gradient_clipping": FULL.clip,
            "zero_optimization": {"stage": 2},
            "zero_allow_untested_optimizer": True,
            "torch_autocast": {"enabled": True, "dtype": "bfloat16"},
        }
        engine, optimizer, _, _ = deepspeed.initialize(
            model=model, optimizer=optimizer, config=config, dist_init_required=False
        )
    else:
        engine = model
    torch.manual_seed(args.seed + rank)
    epoch = 0
    it = iter(loader)
    for step in range(1, steps + 1):
        for group, peak in zip(
            optimizer.param_groups, [FULL.backbone_lr, FULL.head_lr, FULL.head_lr], strict=True
        ):
            group["lr"] = lr(peak, step)
        for _ in range(acc):
            try:
                data = next(it)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                it = iter(loader)
                data = next(it)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = engine(device_batch(data, "cuda"))
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at update {step}")
            if not distributed:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), FULL.clip, error_if_nonfinite=True
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                engine.backward(loss)
                engine.step()
        if rank == 0 and (step == 1 or step % 50 == 0):
            print(
                json.dumps({"update": step, **{k: v.item() for k, v in losses.items()}}), flush=True
            )
        if rank == 0 and (step % 5000 == 0 or step == steps):
            save(
                model,
                args.output / ("final.safetensors" if step == steps else "latest.safetensors"),
                step,
                args.smoke,
            )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
