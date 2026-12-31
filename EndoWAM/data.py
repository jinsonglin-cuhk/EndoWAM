"""Compatibility imports for the original public data API."""

from .dataloader.endomotion import EndoMotion, frame_tensor, indices
from .dataloader.manifest import partitions

__all__ = ["EndoMotion", "frame_tensor", "indices", "partitions"]
