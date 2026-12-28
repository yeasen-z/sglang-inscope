"""Stream L56 readouts separately from normal chat deltas."""
import base64
import logging

import numpy as np

from sglang.srt.emopulse_readout import read_emopulse
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)

logger = logging.getLogger(__name__)


def emopulse_sse(content, request, config, created, step, vector, source="decode"):
    try:
        readout = read_emopulse(vector, **config)
    except (ValueError, OSError, KeyError):
        logger.exception("Skipping invalid L56 readout")
        return None
    payload = dict(step=step, layer=56, source=source, **readout)
    chunk = ChatCompletionStreamResponse(
        id=content["meta_info"]["id"], created=created, model=request.model,
        choices=[ChatCompletionResponseStreamChoice(
            index=content.get("index", 0), delta=DeltaMessage(emopulse=payload),
        )],
    )
    return f"event: emopulse\ndata: {chunk.model_dump_json()}\n\n"


async def final_probe_sse(manager, adapted, reply, content, request, config, created):
    """Use the training-time suffix window only for the final comparison."""
    from sglang.srt.managers.io_struct import GenerateReqInput

    try:
        tok = manager.tokenizer
        prompt = adapted.text or tok.decode(adapted.input_ids, skip_special_tokens=False)
        suffix = tok.encode("I am noticing how this makes me feel.", add_special_tokens=False)
        ids = tok.encode(prompt + reply.strip() + "\n", add_special_tokens=False) + suffix
        positions = list(range(len(ids) - len(suffix), len(ids)))
        probe = GenerateReqInput(
            input_ids=ids, sampling_params={"max_new_tokens": 0},
            feature_capture={"layers": [56], "positions": {"mode": "explicit", "index": positions}, "encoding": "base64"},
        )
        async for result in manager.generate_request(probe, None):
            record, = result["meta_info"]["features"]
            if (record["layer"] != 56 or record["positions"] != positions or
                record["dtype"] != "bfloat16" or record["shape"] != [9, 5120]):
                raise ValueError("Unexpected L56 suffix capture")
            bits = np.frombuffer(base64.b64decode(record["data"]), dtype="<u2")
            vector = (bits.astype(np.uint32) << 16).view(np.float32).reshape(9, 5120).mean(0)
            return emopulse_sse(content, request, config, created, content["meta_info"]["completion_tokens"], vector, "suffix_mean")
    except Exception:
        logger.exception("Final EmoPulse probe unavailable")
    return None
