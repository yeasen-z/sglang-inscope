# EmoPulse streaming readout

This branch adds an opt-in EmoPulse event to OpenAI-compatible chat streaming. Existing requests keep their previous behavior.

## Request

Start SGLang with hidden-state return enabled, then send a streaming chat request with the readout configuration.

```json
{
  "model": "Qwen/Qwen3.8-27B-FP8",
  "stream": true,
  "messages": [{"role": "user", "content": "请用三点说明如何安排项目周会。"}],
  "emopulse": {
    "enabled": true,
    "interval": 8,
    "bank_path": "/models/emopulse/role_gauge_56.npz",
    "head_dir": "/models/emopulse/qwen38_l56_task_balanced"
  }
}
```

`bank_path` and `head_dir` can also be supplied with `SGLANG_EMOPULSE_BANK` and `SGLANG_EMOPULSE_HEAD_DIR`. The bank must match the returned hidden-state width.

## Events

Normal `data:` SSE events continue to carry text deltas. At the configured token interval, the server emits an additional event.

```text
event: emopulse
data: {"choices":[{"delta":{"emopulse":{"step":8,"emotions":{},"scores":{},"risk_score":-2.1,"category":"Finance"}}}]}
```

The readout currently consumes SGLang's standard `meta_info.hidden_states` stream. On servers configured with `--return-hidden-states-mode last`, that state follows the server's standard last-state semantics. The event path does not claim that this is layer 56. Exact layer-56 decode capture still requires wiring the InScope feature-capture path into decode.

The existing `feature_capture` request remains the explicit layer and position mechanism for prompt prefill. It is not changed by this feature.
