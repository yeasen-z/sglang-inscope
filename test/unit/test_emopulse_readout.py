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
