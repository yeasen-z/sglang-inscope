# EmoPulse streaming readout experiment

## Research question
Can an opt-in OpenAI chat stream emit text and periodic hidden-state-derived EmoPulse readouts without changing ordinary requests?

## Hypothesis
The existing SGLang streaming hidden-state channel can support periodic readout events with a small integration layer.

## Fixed items
- Base commit: `270a3411e045602160d3ddd60347799e75941bd1`
- Branch: `feature/emopulse-streaming-readout`
- Probe bank: role-gauge bank supplied by the EmoPulse service
- Categories: Crime, Finance, Hate, Psychology, Sexual, Societal, Violence

## Changes
- Added opt-in `emopulse` request configuration to chat protocol.
- Added cached projection and optional category-head readout.
- Added `event: emopulse` SSE output at the configured interval.
- Preserved ordinary request behavior when the option is absent or disabled.

## Checks
- Python syntax compilation passed for the changed modules.
- Synthetic projection check passed with a four-dimensional bank.
- Protocol parsing check passed for `ChatCompletionRequest.emopulse`.

## Limitations
This first implementation consumes standard `meta_info.hidden_states`. It does not yet guarantee layer-56 decode states. No end-to-end model server restart was performed as part of this source-only change.
