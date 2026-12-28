"""Optional EmoPulse readout for streaming hidden states."""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
import numpy as np

CATEGORIES = ("Crime", "Finance", "Hate", "Psychology", "Sexual", "Societal", "Violence")

@lru_cache(maxsize=8)
def load_readout(bank_path: str, head_dir: str | None):
    bank = np.load(bank_path, allow_pickle=False)
    if "layer" in bank and int(bank["layer"]) != 56:
        raise ValueError("Expected a layer-56 bank")
    names = bank["names"].tolist()
    vectors = np.asarray(bank["vectors"], dtype=np.float64)
    axis = np.asarray(bank["axis"], dtype=np.float64)
    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    directions = unit(vectors - (vectors @ axis)[:, None] * axis)
    heads = []
    if head_dir:
        folder = Path(head_dir)
        for category in CATEGORIES:
            z = np.load(folder / f"{category}.npz", allow_pickle=False)
            heads.append((z["mean"].ravel(), z["scale"].ravel(), z["coef"].ravel(), float(z["bias"].ravel()[0])))
    return names, axis, directions, heads

def read_emopulse(hidden: Any, *, bank_path: str, head_dir: str | None = None) -> dict[str, Any]:
    vector = np.asarray(hidden, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("Expected one hidden vector")
    names, axis, directions, heads = load_readout(bank_path, head_dir)
    if vector.shape[0] != directions.shape[1]:
        raise ValueError(f"hidden size {vector.shape[0]} does not match probe size {directions.shape[1]}")
    vector = vector - float(vector @ axis) * axis
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid residual")
    vector = vector / norm
    emotions = vector @ directions.T
    result: dict[str, Any] = {"emotions": dict(zip(names, emotions.tolist()))}
    if heads:
        scores = np.asarray([((emotions - mean) / scale * coef).sum() + bias for mean, scale, coef, bias in heads])
        means, scales = (np.stack([head[i] for head in heads]) for i in (0, 1))
        center = means.mean(0)
        spread = np.sqrt((scales**2 + (means - center)**2).mean(0))
        result["offsets"] = dict(zip(names, ((emotions - center) / spread).tolist()))
        if not np.isfinite(scores).all() or not np.all(spread > 0):
            raise ValueError("Invalid classifier outputs")
        result["scores"] = dict(zip(CATEGORIES, scores.tolist()))
        result["risk_score"] = float(scores.max())
        result["category"] = CATEGORIES[int(scores.argmax())]
    return result

def config_from_request(request: Any) -> dict[str, Any] | None:
    cfg = getattr(request, "emopulse", None)
    if not cfg or not cfg.enabled:
        return None
    if os.getenv("SGLANG_EMOPULSE_DECODE") != "1":
        raise ValueError("Start the server with SGLANG_EMOPULSE_DECODE=1")
    if not request.stream or request.n != 1 or request.session_params or request.lora_path:
        raise ValueError("EmoPulse requires streaming n=1 without sessions or LoRA")
    bank = os.getenv("SGLANG_EMOPULSE_BANK")
    heads = os.getenv("SGLANG_EMOPULSE_HEAD_DIR")
    if not bank or cfg.bank_path not in (None, bank) or cfg.head_dir not in (None, heads):
        raise ValueError("EmoPulse requires server-configured probe paths")
    names, _, directions, _ = load_readout(bank, heads)
    if len(set(names)) != 87 or directions.shape != (87, 5120) or not np.isfinite(directions).all():
        raise ValueError("Expected 87 valid Qwen L56 directions")
    return {"bank_path": bank, "head_dir": heads}
