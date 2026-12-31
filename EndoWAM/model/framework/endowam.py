"""EndoWAM Full. The inference model omits the training-only grounding branch."""

import torch
from torch import nn

from EndoWAM.config import FULL
from EndoWAM.model.modules.action_model.action_expert import ActionExpert, action_loss
from EndoWAM.model.modules.grounding_model.grounding_dit import GroundingHead
from EndoWAM.model.modules.world_model.cosmos import Cosmos


class EndoWAM(nn.Module):
    def __init__(self, backbone, *, policy_only=False):
        super().__init__()
        self.cosmos = Cosmos(backbone)
        self.action = ActionExpert()
        if not policy_only:
            self.grounding = GroundingHead(
                d_model=2048,
                hidden_dim=1024,
                depth=3,
                num_heads=16,
                timesteps=1000,
                noise_schedule="cosine",
            )

    @torch.inference_mode()
    def predict(self, image, instruction):
        if self.training:
            raise RuntimeError("Call eval() before prediction")
        current = self.cosmos.encode(image[:, None])
        hidden = self.cosmos.features(current, self.cosmos.prompt(instruction))
        return self.action(hidden.float()).argmax(-1) - 1

    def forward(self, batch):
        video = batch["video"]
        text = self.cosmos.prompt(batch["instruction"])
        current = self.cosmos.encode(video[:, :1])
        hidden = self.cosmos.features(current, text).float()
        action = action_loss(self.action(hidden), batch["actions"], batch["valid"])
        video_loss = self.cosmos.video_loss(current, video, text)
        crops = batch["crops"]
        b, t = crops.shape[:2]
        # Encode each crop independently. A black crop can be valid, so use the track mask.
        z = (
            self.cosmos.encode(crops.flatten(0, 1)[:, None])
            .squeeze(2)
            .unflatten(0, (b, t))
            .transpose(1, 2)
        )
        valid = batch["tracked"]
        z = z.masked_fill(~valid[:, None, :, None, None], 0)
        k = FULL.grounding_samples
        ground = self.grounding(
            hidden.repeat(k, 1, 1, 1, 1), z.repeat(k, 1, 1, 1, 1), valid.repeat(k, 1)
        )
        return {"action": action, "video": video_loss, "grounding": ground}
