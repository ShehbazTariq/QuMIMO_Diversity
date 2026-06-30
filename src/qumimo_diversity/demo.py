"""Small reproducibility runners used by the public scripts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .channel import QuMIMOQERChannel
from .cloner import UniversalQubitCloner
from .experiment_parameters import ExperimentParameters
from .recovery import (
    apply_channel_to_second_subsystem,
    evaluate_recovery_objective,
    first_rail_recovery_choi,
    optimize_heralded_recovery_choi,
)
from .state_transfer import (
    conditional_haar_average_from_entanglement,
    haar_average_from_bell_success,
    state_transfer_fidelity_with_mixed_failure,
)


@dataclass(frozen=True)
class DemoResult:
    """One lightweight demo result row."""

    preset: str
    experiment: str
    regime: str
    channel_symmetry: str
    N: int
    M: int
    eta: float
    delta: float
    Z: float
    lambda_x: float | None
    fluctuation_mu: float | None
    mean_index: int
    stochastic_index: int | None
    recovery: str
    solver_name: str | None
    solver_status: str | None
    gamma_vec: tuple[float, ...]
    lambda_vec: tuple[float, ...]
    mean_lambda_vec: tuple[float, ...]
    weighted_bell_fidelity: float
    success_probability: float
    conditional_bell_fidelity: float
    weighted_haar_fidelity: float
    conditional_haar_fidelity: float
    full_fidelity_mixed_failure: float

    def to_row(self) -> dict[str, Any]:
        row = dict(self.__dict__)
        row["gamma_vec"] = json.dumps(list(self.gamma_vec))
        row["lambda_vec"] = json.dumps(list(self.lambda_vec))
        row["mean_lambda_vec"] = json.dumps(list(self.mean_lambda_vec))
        return row


def uniform_gamma_vec(N: int) -> tuple[float, ...]:
    """Uniform cloning-asymmetry vector for a 1-to-N cloner."""

    n = int(N)
    if n <= 0:
        raise ValueError("N must be positive.")
    return tuple(float(1.0 / n) for _ in range(n))


def run_demo_record(
    record: ExperimentParameters,
    *,
    gamma_vec: tuple[float, ...] | None = None,
    recovery: str = "first-rail",
    solver: str = "SCS",
    min_conditional_bell_fidelity: float | None = None,
) -> DemoResult:
    """Run one small QuMIMO state-transfer realization."""

    if gamma_vec is None:
        gamma_vec = uniform_gamma_vec(record.N)
    if len(gamma_vec) != record.N:
        raise ValueError("gamma_vec length must match record.N.")

    channel = QuMIMOQERChannel.from_swap_crosstalk(**record.channel_kwargs())
    cloner = UniversalQubitCloner(N=record.N, gamma_vec=gamma_vec)
    rho_ref_rx = apply_channel_to_second_subsystem(cloner.clone_entangled_pair(), channel)

    solver_name: str | None = None
    solver_status: str | None = None
    if recovery == "first-rail":
        recovery_choi = first_rail_recovery_choi(channel.output_dims, rail=0)
        objective = evaluate_recovery_objective(
            rho_ref_rx,
            recovery_choi,
            input_dim=channel.output_dim,
        )
    elif recovery == "optimized":
        result = optimize_heralded_recovery_choi(
            rho_ref_rx,
            input_dim=channel.output_dim,
            min_conditional_bell_fidelity=min_conditional_bell_fidelity,
            solver=solver,
            fallback_solvers=(solver, "SCS"),
        )
        objective = {
            "weighted_bell_fidelity": result.weighted_bell_fidelity,
            "success_probability": result.success_probability,
            "conditional_bell_fidelity": result.conditional_bell_fidelity,
        }
        solver_name = result.solver_name
        solver_status = result.solver_status
    else:
        raise ValueError("recovery must be 'first-rail' or 'optimized'.")

    success = float(objective["success_probability"])
    weighted_bell = float(objective["weighted_bell_fidelity"])
    conditional_bell = float(objective["conditional_bell_fidelity"])
    weighted_haar = haar_average_from_bell_success(weighted_bell, success)
    conditional_haar = conditional_haar_average_from_entanglement(conditional_bell)
    full_fidelity = state_transfer_fidelity_with_mixed_failure(weighted_haar, success)

    return DemoResult(
        preset=record.preset,
        experiment=record.experiment,
        regime=record.regime,
        channel_symmetry=record.channel_symmetry,
        N=record.N,
        M=record.M,
        eta=record.eta,
        delta=record.delta,
        Z=record.Z,
        lambda_x=record.lambda_x,
        fluctuation_mu=record.fluctuation_mu,
        mean_index=record.mean_index,
        stochastic_index=record.stochastic_index,
        recovery=recovery,
        solver_name=solver_name,
        solver_status=solver_status,
        gamma_vec=tuple(float(value) for value in gamma_vec),
        lambda_vec=record.lambda_vec,
        mean_lambda_vec=record.mean_lambda_vec,
        weighted_bell_fidelity=weighted_bell,
        success_probability=success,
        conditional_bell_fidelity=conditional_bell,
        weighted_haar_fidelity=weighted_haar,
        conditional_haar_fidelity=conditional_haar,
        full_fidelity_mixed_failure=full_fidelity,
    )


def run_demo_records(
    records: Iterable[ExperimentParameters],
    *,
    recovery: str = "first-rail",
    solver: str = "SCS",
    min_conditional_bell_fidelity: float | None = None,
) -> list[DemoResult]:
    """Run a sequence of small demo records."""

    return [
        run_demo_record(
            record,
            recovery=recovery,
            solver=solver,
            min_conditional_bell_fidelity=min_conditional_bell_fidelity,
        )
        for record in records
    ]


def write_demo_results(results: Iterable[DemoResult], output_path: str | Path) -> Path:
    """Write demo results as CSV."""

    rows = [result.to_row() for result in results]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


__all__ = [
    "DemoResult",
    "run_demo_record",
    "run_demo_records",
    "uniform_gamma_vec",
    "write_demo_results",
]
