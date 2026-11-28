"""AlphaZero neural network (ResNet policy + value heads) and loss function."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import COLS, ROWS


class ResidualBlock(nn.Module):
    """Standard pre-activation / post-addition 3x3 convolutional residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + residual
        return F.relu(out, inplace=True)


class Connect4ResNet(nn.Module):
    """Dual-headed Residual CNN f_theta(s) -> (policy_logits, value)."""

    def __init__(self, num_res_blocks: int = 5, channels: int = 96) -> None:
        super().__init__()
        self.num_res_blocks = num_res_blocks
        self.channels = channels

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_res_blocks)])

        # Policy head -> 7 column logits
        self.policy_conv = nn.Conv2d(channels, 32, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * ROWS * COLS, COLS)

        # Value head -> scalar v in [-1, 1]
        self.value_conv = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(16)
        self.value_fc1 = nn.Linear(16 * ROWS * COLS, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.tower(h)

        p = F.relu(self.policy_bn(self.policy_conv(h)), inplace=True)
        p = torch.flatten(p, start_dim=1)
        logits = self.policy_fc(p)

        v = F.relu(self.value_bn(self.value_conv(h)), inplace=True)
        v = torch.flatten(v, start_dim=1)
        v = F.relu(self.value_fc1(v), inplace=True)
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return logits, value

    @torch.inference_mode()
    def predict_batch(
        self,
        encoded_states: np.ndarray,
        legal_masks: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched inference returning (masked_policy_probs, values) as float32 numpy arrays.

        Packs logits and value into a single host->device and device->host transfer to minimize
        Windows WDDM CUDA kernel roundtrip latency.
        """
        if device is None:
            device = next(self.parameters()).device
        x = torch.from_numpy(encoded_states).to(device=device, dtype=torch.float32)
        logits, values = self(x)
        packed = torch.cat([logits, values.unsqueeze(-1)], dim=-1).cpu().numpy()
        logits_np = packed[:, :COLS]
        values_np = packed[:, COLS].astype(np.float32, copy=False)

        if legal_masks is not None:
            logits_np = np.where(legal_masks > 0.0, logits_np, -1e9)
        logits_np = logits_np - logits_np.max(axis=-1, keepdims=True)
        exp_l = np.exp(logits_np)
        if legal_masks is not None:
            exp_l = exp_l * legal_masks
        probs_np = (exp_l / np.maximum(1e-12, exp_l.sum(axis=-1, keepdims=True))).astype(np.float32)
        return probs_np, values_np

    def config_dict(self) -> Dict[str, int]:
        return {
            "num_res_blocks": self.num_res_blocks,
            "channels": self.channels,
        }


def alphazero_loss(
    logits: torch.Tensor,
    values: torch.Tensor,
    target_pi: torch.Tensor,
    target_z: torch.Tensor,
    model: Optional[nn.Module] = None,
    l2_coeff: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute AlphaZero loss: l = (z - v)^2 - pi^T log(p) + c * ||theta||^2."""
    value_loss = F.mse_loss(values, target_z)
    log_probs = F.log_softmax(logits, dim=-1)
    policy_loss = -(target_pi * log_probs).sum(dim=-1).mean()

    if model is not None and l2_coeff > 0.0:
        l2_reg = sum((param.pow(2).sum() for param in model.parameters() if param.requires_grad))
        l2_loss = l2_coeff * l2_reg
    else:
        l2_loss = logits.new_zeros(())

    total_loss = value_loss + policy_loss + l2_loss
    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "l2_loss": float(l2_loss.detach().item()),
    }
    return total_loss, metrics
