from __future__ import annotations
import json
import logging
from typing import Any
from sglang.srt.entrypoints.openai.protocol import ChatCompletionResponseStreamChoice, ChatCompletionStreamResponse, DeltaMessage
from sglang.srt.emopulse_readout import read_emopulse

logger = logging.getLogger(__name__)

def emopulse_sse(*, content: dict[str, Any], request: Any, config: dict[str, Any], created: int | None = None) -> str | None:
    hidden = content.get("meta_info", {}).get("hidden_states")
    if hidden is None:
        return None
    try:
        readout = read_emopulse(
            hidden, bank_path=config["bank_path"], head_dir=config["head_dir"]
        )
    except Exception:
        # Hidden-state chunks can carry prefill payloads or other shapes.
        # A readout failure must never abort the text stream.
        logger.warning(
            "EmoPulse readout skipped for hidden_states of size %s",
            len(hidden) if hasattr(hidden, "__len__") else "unknown",
        )
        return None
    payload = {"step": content.get("meta_info", {}).get("completion_tokens", 0), **readout}
    chunk = ChatCompletionStreamResponse(
        id=content["meta_info"]["id"], created=created or 0, model=request.model,
        choices=[ChatCompletionResponseStreamChoice(index=content.get("index", 0), delta=DeltaMessage(emopulse=payload), finish_reason=None)],
    )
    return f"event: emopulse\ndata: {chunk.model_dump_json()}\n\n"
