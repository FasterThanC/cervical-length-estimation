#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A tiny CNN that stands in for the UltraDINO ViT, so the pipeline can be tested
on a laptop CPU, without the ultradino_finetune package and without a GPU.

It has the same interface as the ViT that BirthModel uses:
  - the attribute embed_dim
  - forward(imgs, append_tokens=None) -> one feature vector per image,
    shape (n_images, embed_dim)
"""
from torch import nn


class DummyBackbone(nn.Module):
    def __init__(self, in_channels=1, embed_dim=64):
        super().__init__()
        self.embed_dim = embed_dim

        # Three conv layers (each one halves the image size), then the average over the image.
        # BatchNorm makes the training start faster (fewer epochs stuck at the mean CL).
        self.cnn = nn.Sequential(nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
                                 nn.BatchNorm2d(16),
                                 nn.GELU(),
                                 nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                                 nn.BatchNorm2d(32),
                                 nn.GELU(),
                                 nn.Conv2d(32, embed_dim, kernel_size=3, stride=2, padding=1),
                                 nn.BatchNorm2d(embed_dim),
                                 nn.GELU(),
                                 nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(start_dim=1))
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, imgs, append_tokens=None):
        features = self.proj(self.cnn(imgs))

        # The ViT adds extra tokens (e.g. image metadata) to its input.
        # Here we simply add their mean to the image features.
        if append_tokens is not None:
            features = features + append_tokens[0].mean(dim=1)

        return features
