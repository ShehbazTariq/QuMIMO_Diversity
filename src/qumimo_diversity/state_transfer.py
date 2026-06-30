"""Quantum state-transfer fidelity helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .recovery import apply_recovery_choi_to_rx, evaluate_recovery_objective
from .utils import apply_choi_to_density, hermitize


@dataclass(frozen=True)
class StateTransferMonteCarloResult:
    """Monte Carlo estimate of state-transfer performance."""

    mean_weighted_fidelity: float
    mean_success_probability: float
    mean_conditional_fidelity: float
    num_states: int
    seed: int | None


def haar_average_from_bell_success(
    weighted_bell_fidelity: float,
    success_probability: float,
    *,
    dim: int = 2,
) -> float:
    """Convert weighted entanglement fidelity and success probability to Haar fidelity."""

    d = int(dim)
    if d <= 0:
        raise ValueError("dim must be positive.")
    return float((d * float(weighted_bell_fidelity) + float(success_probability)) / (d + 1))


def conditional_haar_average_from_entanglement(
    conditional_entanglement_fidelity: float,
    *,
    dim: int = 2,
) -> float:
    """Convert conditional entanglement fidelity to conditional Haar fidelity."""

    d = int(dim)
    if d <= 0:
        raise ValueError("dim must be positive.")
    return float((d * float(conditional_entanglement_fidelity) + 1.0) / (d + 1))


def state_transfer_fidelity_with_mixed_failure(
    weighted_haar_fidelity: float,
    success_probability: float,
    *,
    dim: int = 2,
) -> float:
    """Include a maximally mixed output when the heralded branch fails."""

    d = int(dim)
    if d <= 0:
        raise ValueError("dim must be positive.")
    return float(weighted_haar_fidelity + (1.0 - float(success_probability)) / d)


def random_qubit_state(rng: np.random.Generator) -> np.ndarray:
    """Sample one Haar-random qubit state vector."""

    vec = rng.normal(size=2) + 1j * rng.normal(size=2)
    return vec / np.linalg.norm(vec)


def monte_carlo_state_transfer_fidelity(
    cloner: Any,
    channel: Any,
    recovery_choi: np.ndarray,
    *,
    num_states: int = 2048,
    seed: int | None = 2026,
    output_dim: int = 2,
) -> StateTransferMonteCarloResult:
    """Estimate weighted fidelity by cloning random qubit states and decoding them."""

    if int(output_dim) != 2:
        raise ValueError("only qubit state-transfer fidelity is supported.")
    if int(num_states) <= 0:
        raise ValueError("num_states must be positive.")

    rng = np.random.default_rng(seed)
    weighted_total = 0.0
    success_total = 0.0
    conditional_total = 0.0
    for _ in range(int(num_states)):
        ket = random_qubit_state(rng)
        rho = np.outer(ket, ket.conj())
        cloned = cloner.joint_state(rho)
        received = channel.apply_to_density(cloned)
        decoded = hermitize(
            apply_choi_to_density(
                recovery_choi,
                received,
                input_dim=int(channel.output_dim),
                output_dim=2,
            )
        )
        success = float(np.real_if_close(np.trace(decoded)).real)
        weighted = float(np.real_if_close(ket.conj().T @ decoded @ ket).real)
        weighted_total += weighted
        success_total += success
        conditional_total += weighted / success if success > 1e-12 else 0.0

    n = int(num_states)
    return StateTransferMonteCarloResult(
        mean_weighted_fidelity=float(weighted_total / n),
        mean_success_probability=float(success_total / n),
        mean_conditional_fidelity=float(conditional_total / n),
        num_states=n,
        seed=seed,
    )


def haar_fidelity_from_recovery_objective(
    rho_ref_rx: np.ndarray,
    recovery_choi: np.ndarray,
    *,
    input_dim: int | None = None,
    output_dim: int = 2,
) -> float:
    """Compute the weighted Haar state-transfer fidelity from Q/R coefficients."""

    values = evaluate_recovery_objective(
        rho_ref_rx,
        recovery_choi,
        input_dim=input_dim,
        output_dim=output_dim,
    )
    return haar_average_from_bell_success(
        values["weighted_bell_fidelity"],
        values["success_probability"],
        dim=output_dim,
    )


def haar_fidelity_from_entangled_state(
    rho_ref_rx: np.ndarray,
    recovery_choi: np.ndarray,
    *,
    input_dim: int,
    output_dim: int = 2,
) -> float:
    """Apply recovery to an entangled reference state and convert it to Haar fidelity."""

    recovered = apply_recovery_choi_to_rx(
        rho_ref_rx,
        recovery_choi,
        input_dim=input_dim,
        output_dim=output_dim,
    )
    values = evaluate_recovery_objective(
        rho_ref_rx,
        recovery_choi,
        input_dim=input_dim,
        output_dim=output_dim,
    )
    success_probability = float(np.real_if_close(np.trace(recovered)).real)
    return haar_average_from_bell_success(
        values["weighted_bell_fidelity"],
        success_probability,
        dim=output_dim,
    )


__all__ = [
    "StateTransferMonteCarloResult",
    "conditional_haar_average_from_entanglement",
    "haar_average_from_bell_success",
    "haar_fidelity_from_entangled_state",
    "haar_fidelity_from_recovery_objective",
    "monte_carlo_state_transfer_fidelity",
    "random_qubit_state",
    "state_transfer_fidelity_with_mixed_failure",
]
