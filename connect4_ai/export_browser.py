"""Export trained PyTorch Connect4ResNet checkpoints and telemetry for standalone browser inference.

Folds BatchNorm2d parameters directly into preceding Conv2d weights/biases so the
browser Float32Array engine executes only Conv2d + ReLU + Linear + Tanh.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .trainer import load_checkpoint


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm2d into preceding Conv2d (bias=False)."""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w_folded = w * scale[:, None, None, None]
    b_folded = beta - mean * scale
    return np.ascontiguousarray(w_folded, dtype=np.float32), np.ascontiguousarray(b_folded, dtype=np.float32)


def export_model_for_browser(
    checkpoint_path: Path | str = "checkpoints/best.pt",
    output_dir: Path | str = "frontend/public",
    checkpoint_dir: Path | str = "checkpoints",
) -> Path:
    ckpt_p = Path(checkpoint_path)
    out_root = Path(output_dir)
    model_dir = out_root / "model"
    data_dir = out_root / "data"
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    model, payload = load_checkpoint(ckpt_p, device=torch.device("cpu"))
    model.eval()

    tensors: Dict[str, np.ndarray] = {}

    # Stem conv + bn
    stem_conv = model.stem[0]
    stem_bn = model.stem[1]
    assert isinstance(stem_conv, nn.Conv2d) and isinstance(stem_bn, nn.BatchNorm2d)
    tensors["stem.w"], tensors["stem.b"] = _fold_conv_bn(stem_conv, stem_bn)

    # Residual tower
    for idx, block in enumerate(model.tower):
        tensors[f"res{idx}.c1.w"], tensors[f"res{idx}.c1.b"] = _fold_conv_bn(block.conv1, block.bn1)
        tensors[f"res{idx}.c2.w"], tensors[f"res{idx}.c2.b"] = _fold_conv_bn(block.conv2, block.bn2)

    # Policy head
    tensors["p_conv.w"], tensors["p_conv.b"] = _fold_conv_bn(model.policy_conv, model.policy_bn)
    tensors["p_fc.w"] = np.ascontiguousarray(model.policy_fc.weight.detach().cpu().numpy(), dtype=np.float32)
    tensors["p_fc.b"] = np.ascontiguousarray(model.policy_fc.bias.detach().cpu().numpy(), dtype=np.float32)

    # Value head
    tensors["v_conv.w"], tensors["v_conv.b"] = _fold_conv_bn(model.value_conv, model.value_bn)
    tensors["v_fc1.w"] = np.ascontiguousarray(model.value_fc1.weight.detach().cpu().numpy(), dtype=np.float32)
    tensors["v_fc1.b"] = np.ascontiguousarray(model.value_fc1.bias.detach().cpu().numpy(), dtype=np.float32)
    tensors["v_fc2.w"] = np.ascontiguousarray(model.value_fc2.weight.detach().cpu().numpy(), dtype=np.float32)
    tensors["v_fc2.b"] = np.ascontiguousarray(model.value_fc2.bias.detach().cpu().numpy(), dtype=np.float32)

    # Pack all tensors contiguously into a single little-endian float32 binary
    bin_chunks: List[bytes] = []
    manifest_tensors: Dict[str, Dict] = {}
    float_offset = 0
    for name, arr in tensors.items():
        flat = arr.astype("<f4", copy=False).ravel()
        manifest_tensors[name] = {
            "shape": list(arr.shape),
            "offset": float_offset,
            "length": int(flat.size),
        }
        bin_chunks.append(flat.tobytes())
        float_offset += int(flat.size)

    weights_path = model_dir / "best_weights.bin"
    weights_path.write_bytes(b"".join(bin_chunks))

    manifest = {
        "iteration": int(payload.get("iteration", 0)),
        "num_res_blocks": model.num_res_blocks,
        "channels": model.channels,
        "c_puct": float(payload.get("train_config", {}).get("c_puct", 1.75)),
        "total_floats": float_offset,
        "tensors": manifest_tensors,
    }
    (model_dir / "best_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Copy static telemetry datasets so GitHub Pages has full charts & replays
    ckpt_root = Path(checkpoint_dir)
    for fname in ("training_history.json", "showcase_games.json"):
        src = ckpt_root / fname
        if src.exists():
            shutil.copy2(src, data_dir / fname)

    return weights_path


if __name__ == "__main__":
    out = export_model_for_browser()
    print(f"Exported browser model bundle to {out} ({out.stat().st_size / 1024:.1f} KB)")
