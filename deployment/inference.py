"""Offline inference and masked action accuracy. No robot communication."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Subset

from EndoWAM.config import FULL
from EndoWAM.dataloader.endomotion import EndoMotion, frame_tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--data", help="EndoMotion directory or hf://datasets/OWNER/REPO")
    p.add_argument("--instruction")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["val", "validation", "test"], default="val")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--exclude-flagged",
        action="store_true",
        help="Skip episodes marked for exclusion in quality_flags.csv during offline evaluation",
    )
    p.add_argument(
        "--exclude-single-frame",
        action="store_true",
        help="Skip all one-frame episodes during offline evaluation, even without a flags file",
    )
    p.add_argument(
        "--fixture", action="store_true", help="Skip paper split counts for a custom dataset"
    )
    args = p.parse_args()
    if args.image and (args.exclude_flagged or args.exclude_single_frame):
        p.error("Episode filters require --data")
    if args.image and not args.instruction:
        p.error("--image requires --instruction")
    if args.stride <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("Use positive stride and limit")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("A BF16-capable CUDA device is required")
    if args.image:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            p.error("Cannot read input image")
        image = frame_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), FULL.frame_size)
    else:
        dataset = EndoMotion(
            args.data,
            args.split,
            paper=not args.fixture,
            exclude_flagged=args.exclude_flagged,
            exclude_single_frame=args.exclude_single_frame,
        )
        ids = range(0, len(dataset), args.stride)[: args.limit]
        loader = DataLoader(Subset(dataset, ids), batch_size=1)
    from EndoWAM.model import EndoWAM
    from EndoWAM.training.trainer_utils.checkpoint import load_policy

    policy = EndoWAM(args.backbone, policy_only=True)
    info = load_policy(policy, args.checkpoint)
    policy.eval().cuda()
    torch.manual_seed(args.seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.image:
            pred = policy.predict(image[None].cuda(), [args.instruction])[0].tolist()
            result = {"actions": pred, "prefix_length": FULL.execution_prefix}
        else:
            hits = torch.zeros(3, dtype=torch.long)
            counts = torch.zeros_like(hits)
            for sample in loader:
                pred = policy.predict(sample["video"][:, 0].cuda(), sample["instruction"]).cpu()
                hits += ((pred == sample["actions"]) & sample["valid"]).sum((0, 1))
                counts += sample["valid"].sum((0, 1))
            result = {
                "split": args.split,
                "anchors": len(ids),
                "eligible_episodes": len(dataset.episodes),
                "excluded_episodes": dataset.excluded_episodes,
                "exclude_flagged": args.exclude_flagged,
                "exclude_single_frame": args.exclude_single_frame,
                "per_axis_accuracy": (hits / counts).tolist(),
                "masked_accuracy": (hits.sum() / counts.sum()).item(),
            }
    print(json.dumps({"checkpoint": info, **result}, indent=2))


if __name__ == "__main__":
    main()
