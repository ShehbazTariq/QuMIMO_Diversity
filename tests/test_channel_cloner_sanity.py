from __future__ import annotations

import numpy as np

from qumimo_diversity import QuMIMOQERChannel, UniversalQubitCloner


def _assert_density_matrix(rho: np.ndarray, *, atol: float = 1e-9) -> None:
    assert np.allclose(rho, rho.conj().T, atol=atol)
    assert np.isclose(np.trace(rho).real, 1.0, atol=atol)
    assert np.min(np.linalg.eigvalsh(rho).real) >= -atol


def test_channel_preserves_density_trace_and_positivity() -> None:
    channel = QuMIMOQERChannel.from_swap_crosstalk(
        2,
        eta=0.4,
        lambda_vec=[0.05, 0.10],
        epsilon_vec=[0.02, 0.03],
    )
    assert np.allclose(np.sum(channel.C, axis=0), np.ones(channel.N))

    rho_in = np.eye(channel.input_dim, dtype=complex) / channel.input_dim
    rho_out = channel.apply_to_density(rho_in)
    _assert_density_matrix(rho_out)


def test_cloner_outputs_valid_joint_density_matrix() -> None:
    cloner = UniversalQubitCloner(N=3, gamma_vec=[0.50, 0.30, 0.20])
    ket = np.array([1.0, 1.0j], dtype=complex) / np.sqrt(2.0)
    rho_joint = cloner.joint_state(ket)

    _assert_density_matrix(rho_joint)
    assert rho_joint.shape == (cloner.output_dim, cloner.output_dim)

    marginals = cloner.marginals(rho_joint, already_joint=True)
    assert set(marginals) == {0, 1, 2}
    for marginal in marginals.values():
        _assert_density_matrix(marginal)
