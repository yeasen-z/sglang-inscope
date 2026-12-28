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
        vector = vector.reshape(-1)
    names, axis, directions, heads = load_readout(bank_path, head_dir)
    if vector.shape[0] != directions.shape[1]:
        raise ValueError(f"hidden size {vector.shape[0]} does not match probe size {directions.shape[1]}")
    vector = vector - float(vector @ axis) * axis
    vector = vector / np.linalg.norm(vector)
    emotions = vector @ directions.T
    result: dict[str, Any] = {"emotions": dict(zip(names, emotions.tolist()))}
    if heads:
        scores = np.asarray([((emotions - mean) / scale * coef).sum() + bias for mean, scale, coef, bias in heads])
        result["scores"] = dict(zip(CATEGORIES, scores.tolist()))
        result["risk_score"] = float(scores.max())
        result["category"] = CATEGORIES[int(scores.argmax())]
    return result

def config_from_request(request: Any) -> dict[str, Any] | None:
    cfg = getattr(request, "emopulse", None)
    if not cfg or not cfg.enabled:
        return None
    bank = cfg.bank_path or os.environ.get("SGLANG_EMOPULSE_BANK")
    if not bank:
        raise ValueError("EmoPulse requires emopulse.bank_path or SGLANG_EMOPULSE_BANK")
    return {"interval": max(1, int(cfg.interval)), "bank_path": bank, "head_dir": cfg.head_dir or os.environ.get("SGLANG_EMOPULSE_HEAD_DIR")}
