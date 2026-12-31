#!/usr/bin/env bash
set -euo pipefail
exec python -m torch.distributed.run --standalone --nproc-per-node=4 --module EndoWAM.training.train_endowam "$@"
