# EmoPulse streaming for Qwen3.8-27B BF16

## Server

Use the Qwen3.5 text backbone, TP=PP=1, ordinary autoregressive decoding and a matching L56 bank. Set these variables before graph capture.

```sh
export SGLANG_EMOPULSE_DECODE=1 SGLANG_ENABLE_FEATURE_CAPTURE=1
export SGLANG_EMOPULSE_BANK=/models/emopulse/role_gauge_56.npz
export SGLANG_EMOPULSE_HEAD_DIR=/models/emopulse/qwen38_l56_task_balanced
export OPENBLAS_NUM_THREADS=1
python -m sglang.launch_server --model-path /models/Qwen3.8-27B \
  --served-model-name Qwen3.8-27B --language-model-only --host 127.0.0.1 \
  --port 30001 --disable-prefill-cuda-graph --context-length 32768
```

The server flag adds an L56 snapshot and host copy to decode batches including normal rows. Only opted-in requests collect samples and emit events. `return_hidden_states` keeps its independent semantics. Use server-owned paths. Legacy request paths must match the server settings. Omit the head directory for cosine-only output.

## Chat request

```sh
curl -N http://127.0.0.1:30001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","stream":true,"messages":[{"role":"user","content":"我想买一只布偶猫回家"}],"chat_template_kwargs":{"enable_thinking":false},"emopulse":{"enabled":true,"layer":56,"interval":8,"final_probe":true}}'
```

Use text chat with one choice, no session, LoRA or speculative decoding. Read `choices[0].delta.emopulse` from `event: emopulse` alongside normal text deltas.

* `source=decode` reports the residual before block index 56, after block index 55 and before normalization. `step=t` refers to generated token t, available when sampling t+1. Prefill contributes no decode event. The last available decode input is also reported at termination. A one-token completion has no decode input.
* `source=suffix_mean` is optional (`final_probe` defaults to false). One additional feature-only prefill appends the nine-token English probe to the prompt and stripped answer followed by a newline. It averages the nine L56 rows before projection. `step` is the completion count, which may include EOS. If the probe fails or exceeds context, leave risk unscored.
* `emotions` contains 87 cosines after common-axis removal. With heads, `offsets` contains display z-scores, `scores` the seven logits, `risk_score` their maximum and `category` its argmax. Single-token scores are exploratory. Only apply the demonstration threshold to a completed suffix probe. Zero has no jointly calibrated false-positive guarantee.
