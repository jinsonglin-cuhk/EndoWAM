"""Full model, Section 3 and Appendices A–D. Offsets are in 30 Hz source frames."""

from dataclasses import dataclass

PROCEDURE_INSTRUCTIONS = {
    "ureter": "Navigate the ureteroscope through the ureter and locate the target.",
    "esophagus": "Navigate the endoscope through the esophagus and locate the target.",
    "ercp": "Navigate the endoscope toward the target papilla.",
}


@dataclass(frozen=True)
class Recipe:
    frame_size: int = 224
    crop_size: int = 64
    video_offsets: tuple = tuple(range(0, 16, 2))
    horizon: int = 16
    execution_prefix: int = 8
    feature_block: int = 17
    feature_time: float = 200 / 201
    condition_time: float = 1e-4
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.02
    targets: tuple = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
    grounding_samples: int = 4
    gpus: int = 4
    batch: int = 4
    accumulation: int = 8
    steps: int = 100_000
    warmup: int = 500
    backbone_lr: float = 5e-6
    head_lr: float = 1e-4
    min_lr: float = 5e-7
    weight_decay: float = 1e-8
    clip: float = 1.0

    @property
    def grounding_offsets(self):
        return self.video_offsets[1:]


FULL = Recipe()
