"""
FaceNetEmbedder: frozen FaceNet (InceptionResnetV1, vggface2) used ONLY inside training losses.

Evaluation and the database use ArcFace instead, so the generator is never graded
by the network it was optimised against.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceNetEmbedder(nn.Module):
    """crop_box: (x0, y0, x1, y1) of the face region in the canonical 256 frame. Compute it
    once in Phase 1 from the canonical template and store it in canonical_template.json."""

    def __init__(self, crop_box, device="cuda"):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.crop_box = crop_box

    def forward(self, x):
        x0, y0, x1, y1 = self.crop_box
        crop = x[:, :, y0:y1, x0:x1]
        crop = F.interpolate(crop, size=(160, 160), mode="bilinear", align_corners=False)
        emb = self.net(crop * (127.5 / 128.0))
        return F.normalize(emb, dim=1)
