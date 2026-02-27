#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sdg_resnet_plugin.py

Semantic Density-Guided Refinement (SDGR) plugin for ResNet backbones.

This file provides:
    - SemanticDensityHead
    - SemanticGuidedRefineBlock
    - ResNetWithSemanticDensityGuidance

The main idea:
    - Use high-level feature (e.g. res5) to predict a semantic density map.
    - Use this map to guide the enhancement of lower-level features (e.g. res4, res3).
    - Keep res5 itself clean (no refinement), and only refine res4 / res3.

The plugin is designed to be:
    - Lightweight: only 1x1 / 3x3 convolutions are used.
    - Plug-and-play: can wrap any backbone that returns a dict-like
      {"res3": ..., "res4": ..., "res5": ...}.
"""

from __future__ import annotations

from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "SemanticDensityHead",
    "SemanticGuidedRefineBlock",
    "ResNetWithSemanticDensityGuidance",
]


class SemanticDensityHead(nn.Module):
    """
    SemanticDensityHead

    A lightweight head that predicts a semantic density map from a high-level
    feature map (e.g. ResNet's res5).

    Args:
        in_channels (int): Number of channels of the input feature (res5).
        mid_channels (int): Intermediate channel size used in the conv block.

    Input shape:
        x_res5: Tensor of shape (B, in_channels, H5, W5)

    Output:
        density: Tensor of shape (B, 1, H5, W5), values in [0, 1],
                 representing the probability or density of objects / clusters.
    """

    def __init__(self, in_channels: int = 2048, mid_channels: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x_res5: torch.Tensor) -> torch.Tensor:
        density = self.conv(x_res5)  # (B, 1, H5, W5)
        return torch.sigmoid(density)


class SemanticGuidedRefineBlock(nn.Module):
    """
    SemanticGuidedRefineBlock

    Semantic-Guided Low-level Refinement (SDGR) block.

    It refines a low-level feature map using a semantic density map
    predicted from a higher-level feature (e.g. res5).

    Steps:
        1) Upsample the density map to the spatial size of the low-level feature.
        2) Project both low-level feature and density map to a reduced
           channel dimension r = low_channels // reduce_ratio.
        3) Concatenate the two embeddings and fuse with a 3x3 conv block.
        4) Generate a 1-channel gate in [0, 1].
        5) Apply a residual refinement:
               enhanced = x_low * gate
               out = x_low + gamma * (enhanced - x_low)

    Args:
        low_channels (int): Number of channels of the low-level feature.
        reduce_ratio (int): Reduction ratio to obtain the intermediate
                            channel dimension r = low_channels // reduce_ratio.

    Input:
        x_low:   Tensor of shape (B, low_channels, H_l, W_l)
        density: Tensor of shape (B, 1, H_d, W_d)

    Output:
        out:     Tensor of shape (B, low_channels, H_l, W_l)
    """

    def __init__(self, low_channels: int, reduce_ratio: int = 4) -> None:
        super().__init__()
        if low_channels % reduce_ratio != 0:
            raise ValueError(
                f"low_channels ({low_channels}) should be divisible "
                f"by reduce_ratio ({reduce_ratio})."
            )
        r = low_channels // reduce_ratio  # reduced channel dimension

        # Project low-level feature to r channels
        self.low_proj = nn.Conv2d(low_channels, r, kernel_size=1, bias=False)
        # Project density map to r channels
        self.d_proj = nn.Conv2d(1, r, kernel_size=1, bias=False)

        # Fuse low_feat and d_feat
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * r, r, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(r),
            nn.ReLU(inplace=True),
        )

        # Generate a 1-channel gate
        self.gate = nn.Conv2d(r, 1, kernel_size=1, bias=True)

        # Residual scaling factor, initialized small to avoid disrupting
        # the backbone at the beginning of training.
        self.gamma = nn.Parameter(torch.tensor(1e-2))

    def forward(self, x_low: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SemanticGuidedRefineBlock.

        Args:
            x_low:   (B, C_l, H_l, W_l)
            density: (B, 1, H_d, W_d)

        Returns:
            out:     (B, C_l, H_l, W_l)
        """
        b, c_l, h_l, w_l = x_low.shape

        # 1) Upsample density to the size of low-level feature
        d_up = F.interpolate(
            density,
            size=(h_l, w_l),
            mode="bilinear",
            align_corners=False,
        )

        # 2) Project to reduced channels
        low_feat = self.low_proj(x_low)  # (B, r, H_l, W_l)
        d_feat = self.d_proj(d_up)       # (B, r, H_l, W_l)

        # 3) Fuse and generate gate
        fused = torch.cat([low_feat, d_feat], dim=1)  # (B, 2r, H_l, W_l)
        fused = self.fuse(fused)                      # (B, r,  H_l, W_l)
        gate = torch.sigmoid(self.gate(fused))        # (B, 1,  H_l, W_l)

        # 4) Residual refinement
        enhanced = x_low * gate
        out = x_low + self.gamma * (enhanced - x_low)
        return out


class ResNetWithSemanticDensityGuidance(nn.Module):
    """
    ResNetWithSemanticDensityGuidance

    A wrapper around a ResNet-like backbone that adds semantic
    density-guided refinement to intermediate features.

    Structure:
        res5 -> SemanticDensityHead -> density
           ↙                         ↘
       SDGR(res4, density)      SDGR(res3, density)

    Properties:
        - res5 is kept unchanged (clean high-level semantics).
        - res4 / res3 are enhanced in regions with high semantic density.

    Expected backbone interface:
        backbone(x) -> dict-like object with keys:
            - "res3": Tensor of shape (B, C3, H3, W3)
            - "res4": Tensor of shape (B, C4, H4, W4)
            - "res5": Tensor of shape (B, C5, H5, W5)

    Args:
        backbone (nn.Module):
            The underlying backbone network, e.g., detectron2's ResNet.

        in_channels_res5 (int):
            Number of channels for res5 (input to SemanticDensityHead).

        mid_channels (int):
            Intermediate channel size used in SemanticDensityHead.

        channels_res4 (int):
            Number of channels for res4 (input to SDGR block for res4).

        channels_res3 (int):
            Number of channels for res3 (input to SDGR block for res3).

        reduce_ratio (int):
            Reduction ratio for SDGR blocks.
    """

    def __init__(
        self,
        backbone: nn.Module,
        in_channels_res5: int = 2048,
        mid_channels: int = 256,
        channels_res4: int = 1024,
        channels_res3: int = 512,
        reduce_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        # 1) res5 -> density map
        self.density_head = SemanticDensityHead(
            in_channels=in_channels_res5,
            mid_channels=mid_channels,
        )

        # 2) semantic-guided refinement for res4 / res3
        self.enh4 = SemanticGuidedRefineBlock(
            low_channels=channels_res4,
            reduce_ratio=reduce_ratio,
        )
        self.enh3 = SemanticGuidedRefineBlock(
            low_channels=channels_res3,
            reduce_ratio=reduce_ratio,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            A dict with:
                - "res3": refined res3 feature
                - "res4": refined res4 feature
                - "res5": original res5 feature
        """
        feats = self.backbone(x)

        # The backbone is expected to provide "res3", "res4", "res5"
        r3 = feats["res3"]
        r4 = feats["res4"]
        r5 = feats["res5"]

        # Step 1: res5 -> semantic density map
        density = self.density_head(r5)  # (B, 1, H5, W5)

        # Step 2: use density to refine res4 / res3
        r4_enh = self.enh4(r4, density)
        r3_enh = self.enh3(r3, density)

        return {"res3": r3_enh, "res4": r4_enh, "res5": r5}
