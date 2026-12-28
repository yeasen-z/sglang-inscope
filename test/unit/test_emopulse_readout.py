import numpy as np

from sglang.srt.emopulse_readout import read_emopulse


def test_read_emopulse_projects_normalized_vector(tmp_path):
    bank = tmp_path / "bank.npz"
    np.savez(
        bank,
        names=np.array(["calm", "greedy"]),
        vectors=np.eye(2, 4, dtype=np.float32),
        axis=np.zeros(4, dtype=np.float32),
    )
    result = read_emopulse(np.array([1.0, 0.0, 0.0, 0.0]), bank_path=str(bank))
    assert result["emotions"]["calm"] > 0.99
    assert abs(result["emotions"]["greedy"]) < 1e-6


def test_read_emopulse_rejects_wrong_hidden_size(tmp_path):
    bank = tmp_path / "bank.npz"
    np.savez(bank, names=np.array(["calm"]), vectors=np.ones((1, 4)), axis=np.zeros(4))
    try:
        read_emopulse(np.ones(3), bank_path=str(bank))
    except ValueError as exc:
        assert "hidden size" in str(exc)
    else:
        raise AssertionError("wrong hidden size was accepted")


def test_reject_wrong_layer_or_invalid_vector(tmp_path):
    import pytest

    for layer, vector in [(55, [1, 0]), (56, [0, 0]), (56, [np.nan, 1])]:
        path = tmp_path / f"bank{layer}.npz"
        np.savez(path, names=['a'], vectors=[[1, 0]], axis=np.zeros(2), layer=layer)
        with pytest.raises(ValueError):
            read_emopulse(vector, bank_path=str(path))


def test_emopulse_is_opt_in():
    import pytest
    from sglang.srt.emopulse_readout import config_from_request
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, DeltaMessage

    args = dict(model='x', messages=[dict(role='user', content='hi')])
    assert config_from_request(ChatCompletionRequest(**args)) is None
    assert 'emopulse' not in DeltaMessage(content='hi').model_dump()
    for opt in [dict(layer=55), dict(interval=0)]:
        with pytest.raises(ValueError):
            ChatCompletionRequest(**args, emopulse=opt)


def test_decode_uses_explicit_vector_not_last(tmp_path):
    import json
    from types import SimpleNamespace
    from sglang.srt.entrypoints.openai.serving_emopulse import emopulse_sse

    path = tmp_path / 'bank.npz'
    np.savez(path, names=['a'], vectors=[[1, 0]], axis=np.zeros(2), layer=56)
    content = dict(meta_info=dict(id='r', hidden_states=[-1, 0], completion_tokens=9))
    event = emopulse_sse(content, SimpleNamespace(model='m'), dict(bank_path=str(path)), 123, 8, [1, 0])
    assert event.startswith('event: emopulse\n')
    chunk = json.loads(event.split('data: ')[1])
    delta = chunk['choices'][0]['delta']
    assert 'hidden_states' not in delta
    assert delta['emopulse'] == dict(step=8, layer=56, source='decode', emotions={'a': 1.0})
