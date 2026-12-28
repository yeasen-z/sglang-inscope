from __future__ import annotations
import json
from typing import Any
from sglang.srt.entrypoints.openai.protocol import ChatCompletionResponseStreamChoice, ChatCompletionStreamResponse, DeltaMessage
from sglang.srt.emopulse_readout import read_emopulse

def emopulse_sse(*, content: dict[str, Any], request: Any, config: dict[str, Any], created: int | None = None) -> str | None:
    hidden = content.get("meta_info", {}).get("hidden_states")
    if hidden is None:
        return None
    readout = read_emopulse(hidden, bank_path=config["bank_path"], head_dir=config["head_dir"])
    payload = {"step": content.get("meta_info", {}).get("completion_tokens", 0), **readout}
    chunk = ChatCompletionStreamResponse(
        id=content["meta_info"]["id"], created=created or 0, model=request.model,
        choices=[ChatCompletionResponseStreamChoice(index=content.get("index", 0), delta=DeltaMessage(emopulse=payload), finish_reason=None)],
    )
    return f"event: emopulse\ndata: {chunk.model_dump_json()}\n\n"
