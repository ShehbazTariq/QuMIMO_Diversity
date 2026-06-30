from __future__ import annotations

import numpy as np

from qumimo_diversity import QuMIMOQERChannel, UniversalQubitCloner, generate_demo_presets


def test_public_channel_and_cloner_notation() -> None:
    channel = QuMIMOQERChannel.from_swap_crosstalk(
        2,
        eta=0.35,
        lambda_vec=[0.10, 0.20],
        epsilon_vec=[0.01, 0.03],
    )

    assert np.allclose(channel.lambda_vec, [0.10, 0.20])
    assert np.allclose(channel.epsilon_vec, [0.01, 0.03])
    assert np.allclose(channel.depol_vec, channel.lambda_vec)
    assert np.allclose(channel.erasure_vec, channel.epsilon_vec)

    cloner = UniversalQubitCloner(N=2, gamma_vec=[0.75, 0.25])
    assert np.allclose(cloner.gamma_vec, [0.75, 0.25])
    assert np.allclose(cloner.beta_vec, cloner.clone_amplitudes)
    assert np.isclose(np.sum(cloner.gamma_vec), 1.0)


def test_demo_presets_use_public_notation() -> None:
    records = generate_demo_presets(seed=7)

    assert records
    assert {record.N for record in records} <= {2, 3}

    payload = records[0].to_json_dict()
    assert "lambda_vec" in payload
    assert "mean_lambda_vec" in payload
    assert "Z" in payload
    assert "eta" in payload["channel_kwargs"]
    assert "lambda_vec" in payload["channel_kwargs"]
    assert "depol_vec" not in payload
