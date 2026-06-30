"""Receiver recovery utilities for the public QuMIMO diversity code.

The functions here use the same Choi convention as :mod:`qumimo_diversity.utils`:
an input-to-output map has shape ``(input_dim * output_dim, input_dim * output_dim)``
after reshaping as ``(input, output, input, output)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from .utils import choi_from_kraus, hermitize, phi_projector, ptrace_out_choi


@dataclass(frozen=True)
class HeraldedRecoveryResult:
    """Result of a CP trace-nonincreasing receiver success branch."""

    choi_matrix: np.ndarray
    conditional_state: np.ndarray | None
    unnormalized_success_state: np.ndarray
    success_probability: float
    conditional_bell_fidelity: float
    weighted_bell_fidelity: float
    conditional_concurrence: float
    fidelity_threshold: float | None
    input_trace: float
    input_dim: int
    output_dim: int
    solver_name: str
    solver_status: str
    cptni_check: dict[str, Any]


def _normalized_two_qubit_density(rho: np.ndarray, *, atol: float = 1e-10) -> np.ndarray | None:
    rho_arr = hermitize(np.asarray(rho, dtype=complex))
    if rho_arr.shape != (4, 4):
        raise ValueError("rho must be a 4x4 two-qubit density matrix.")
    trace = np.trace(rho_arr)
    if abs(trace) <= atol:
        return None
    return hermitize(rho_arr / trace)


def _pauli_y() -> np.ndarray:
    return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)


def concurrence_two_qubit(rho: np.ndarray, *, atol: float = 1e-10) -> float:
    """Wootters concurrence for a normalized or unnormalized two-qubit state."""

    rho_arr = _normalized_two_qubit_density(rho, atol=atol)
    if rho_arr is None:
        return 0.0

    yy = np.kron(_pauli_y(), _pauli_y())
    spin_flipped = yy @ rho_arr.conj() @ yy
    roots = np.sqrt(np.clip(np.real_if_close(np.linalg.eigvals(rho_arr @ spin_flipped)).real, 0.0, None))
    roots = np.sort(roots)[::-1]
    return float(np.clip(roots[0] - np.sum(roots[1:]), 0.0, 1.0))


def bell_fidelity_two_qubit(rho: np.ndarray, *, atol: float = 1e-10) -> float:
    """Fidelity with Phi+ for a normalized or unnormalized two-qubit state."""

    rho_arr = _normalized_two_qubit_density(rho, atol=atol)
    if rho_arr is None:
        return 0.0
    fidelity = float(np.real_if_close(np.trace(phi_projector(2) @ rho_arr)).real)
    return float(np.clip(fidelity, 0.0, 1.0))


def apply_channel_to_second_subsystem(rho_ref_input: np.ndarray, channel: Any) -> np.ndarray:
    """Apply ``channel`` to the non-reference subsystem of a reference-input state."""

    d_in = int(channel.input_dim)
    d_out = int(channel.output_dim)
    rho = hermitize(np.asarray(rho_ref_input, dtype=complex))
    expected = (2 * d_in, 2 * d_in)
    if rho.shape != expected:
        raise ValueError(f"rho_ref_input must have shape {expected}.")

    out = np.zeros((2 * d_out, 2 * d_out), dtype=complex)
    for row_ref in range(2):
        for col_ref in range(2):
            block = rho[
                row_ref * d_in : (row_ref + 1) * d_in,
                col_ref * d_in : (col_ref + 1) * d_in,
            ]
            out[
                row_ref * d_out : (row_ref + 1) * d_out,
                col_ref * d_out : (col_ref + 1) * d_out,
            ] = channel.apply_to_density(block)
    return hermitize(out)


def apply_recovery_choi_to_rx(
    rho_ref_rx: np.ndarray,
    recovery_choi: np.ndarray,
    *,
    input_dim: int,
    output_dim: int = 2,
) -> np.ndarray:
    """Apply a receiver recovery Choi matrix to the RX subsystem."""

    d_in = int(input_dim)
    d_out = int(output_dim)
    if d_in <= 0 or d_out <= 0:
        raise ValueError("input_dim and output_dim must be positive.")

    rho = hermitize(np.asarray(rho_ref_rx, dtype=complex))
    if rho.shape != (2 * d_in, 2 * d_in):
        raise ValueError(f"rho_ref_rx must have shape {(2 * d_in, 2 * d_in)}.")

    choi = hermitize(np.asarray(recovery_choi, dtype=complex))
    if choi.shape != (d_in * d_out, d_in * d_out):
        raise ValueError(f"recovery_choi must have shape {(d_in * d_out, d_in * d_out)}.")

    rho4 = rho.reshape(2, d_in, 2, d_in)
    choi4 = choi.reshape(d_in, d_out, d_in, d_out)
    recovered = np.einsum("arbs,risj->aibj", rho4, choi4, optimize=True)
    return hermitize(recovered.reshape(2 * d_out, 2 * d_out))


def recovery_objective_coefficients(
    rho_ref_rx: np.ndarray,
    *,
    input_dim: int | None = None,
    output_dim: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(Q_bell, R_success)`` coefficient matrices for a recovery Choi matrix."""

    d_in = _recovery_input_dim(rho_ref_rx, input_dim=input_dim)
    rho = hermitize(np.asarray(rho_ref_rx, dtype=complex))
    return (
        _distillation_objective_coeff(rho, input_dim=d_in, output_dim=output_dim),
        _recovery_success_coeff(rho, input_dim=d_in, output_dim=output_dim),
    )


def first_rail_recovery_choi(
    output_dims: tuple[int, ...],
    *,
    rail: int = 0,
    erasure_level: int = 2,
) -> np.ndarray:
    """
    Build a simple CPTP decoder that reads one qutrit rail as the output qubit.

    Levels 0 and 1 are decoded as the logical qubit. The erasure level is mapped
    to a maximally mixed qubit. This is a fast baseline for demos and tests; the
    optimized SDP decoder is provided by :func:`optimize_heralded_recovery_choi`.
    """

    dims = tuple(int(dim) for dim in output_dims)
    rail = int(rail)
    erasure_level = int(erasure_level)
    if not (0 <= rail < len(dims)):
        raise ValueError("rail is out of range.")
    if dims[rail] <= erasure_level:
        raise ValueError("the selected rail does not contain the requested erasure level.")

    input_dim = int(np.prod(dims))
    other_rails = tuple(index for index in range(len(dims)) if index != rail)
    suffix_ranges = [range(dims[index]) for index in other_rails]
    kraus: list[np.ndarray] = []

    for suffix in product(*suffix_ranges):
        keep = np.zeros((2, input_dim), dtype=complex)
        for qubit_value in (0, 1):
            labels = [0] * len(dims)
            labels[rail] = qubit_value
            for suffix_pos, index in enumerate(other_rails):
                labels[index] = suffix[suffix_pos]
            keep[qubit_value, np.ravel_multi_index(tuple(labels), dims)] = 1.0
        kraus.append(keep)

        for qubit_value in (0, 1):
            erase = np.zeros((2, input_dim), dtype=complex)
            labels = [0] * len(dims)
            labels[rail] = erasure_level
            for suffix_pos, index in enumerate(other_rails):
                labels[index] = suffix[suffix_pos]
            erase[qubit_value, np.ravel_multi_index(tuple(labels), dims)] = 1.0 / np.sqrt(2.0)
            kraus.append(erase)

    return choi_from_kraus(kraus, input_dim=input_dim, output_dim=2)


def evaluate_recovery_objective(
    rho_ref_rx: np.ndarray,
    recovery_choi: np.ndarray,
    *,
    input_dim: int | None = None,
    output_dim: int = 2,
) -> dict[str, float]:
    """Evaluate Bell and success terms for an existing recovery Choi matrix."""

    d_in = _recovery_input_dim(rho_ref_rx, input_dim=input_dim)
    q_bell, r_success = recovery_objective_coefficients(
        rho_ref_rx,
        input_dim=d_in,
        output_dim=output_dim,
    )
    choi = np.asarray(recovery_choi, dtype=complex)
    weighted_bell = float(np.real_if_close(np.sum(q_bell * choi)).real)
    success_probability = float(np.real_if_close(np.sum(r_success * choi)).real)
    conditional = weighted_bell / success_probability if success_probability > 0.0 else 0.0
    return {
        "weighted_bell_fidelity": weighted_bell,
        "success_probability": success_probability,
        "conditional_bell_fidelity": conditional,
    }


def optimize_heralded_recovery_choi(
    rho_ref_rx: np.ndarray,
    *,
    input_dim: int | None = None,
    output_dim: int = 2,
    min_conditional_bell_fidelity: float | None = 0.99,
    target_success_probability: float | None = None,
    solver: str = "SCS",
    solver_options: dict[str, Any] | None = None,
    fallback_solvers: tuple[str, ...] = ("SCS",),
    atol: float = 1e-8,
) -> HeraldedRecoveryResult:
    """
    Optimize a heralded CP trace-nonincreasing receiver recovery map.

    With ``min_conditional_bell_fidelity=None``, this maximizes weighted Bell
    fidelity. With a threshold, it maximizes success probability subject to the
    requested conditional Bell-fidelity floor.
    """

    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover
        raise ImportError("cvxpy is required for optimize_heralded_recovery_choi().") from exc

    d_in = _recovery_input_dim(rho_ref_rx, input_dim=input_dim)
    d_out = int(output_dim)
    if d_out != 2:
        raise ValueError("optimize_heralded_recovery_choi currently supports output_dim=2.")

    threshold = None if min_conditional_bell_fidelity is None else float(min_conditional_bell_fidelity)
    if threshold is not None and not (0.0 <= threshold <= 1.0):
        raise ValueError("min_conditional_bell_fidelity must be in [0, 1].")
    p_target = None if target_success_probability is None else float(target_success_probability)
    if p_target is not None and not (0.0 <= p_target <= 1.0):
        raise ValueError("target_success_probability must be in [0, 1].")

    rho = hermitize(np.asarray(rho_ref_rx, dtype=complex))
    input_trace = float(np.real_if_close(np.trace(rho)).real)
    if input_trace < -atol:
        raise ValueError("rho_ref_rx has negative trace.")

    n = d_in * d_out
    choi_var = cp.Variable((n, n), hermitian=True)
    q_bell = _distillation_objective_coeff(rho, input_dim=d_in, output_dim=d_out)
    r_success = _recovery_success_coeff(rho, input_dim=d_in, output_dim=d_out)
    weighted_bell_expr = cp.real(cp.sum(cp.multiply(q_bell, choi_var)))
    success_expr = cp.real(cp.sum(cp.multiply(r_success, choi_var)))
    trace_slack = np.eye(d_in, dtype=complex) - _recovery_trace_matrix_expr(
        choi_var,
        input_dim=d_in,
        output_dim=d_out,
    )
    constraints = [
        choi_var >> 0,
        trace_slack >> 0,
        success_expr >= 0,
    ]
    if threshold is not None:
        constraints.append(weighted_bell_expr >= threshold * success_expr)
    if p_target is not None:
        constraints.append(success_expr == p_target)

    objective = cp.Maximize(weighted_bell_expr if p_target is not None or threshold is None else success_expr)
    problem = cp.Problem(objective, constraints)
    solved_with = _solve_problem(
        problem,
        choi_var,
        solver=solver,
        solver_options=solver_options,
        fallback_solvers=fallback_solvers,
        atol=atol,
    )

    choi_opt = hermitize(np.asarray(choi_var.value, dtype=complex))
    return _heralded_result_from_choi(
        rho,
        choi_opt,
        input_dim=d_in,
        output_dim=d_out,
        fidelity_threshold=threshold,
        solved_with=solved_with,
        solver_status=str(problem.status),
        input_trace=input_trace,
        atol=atol,
    )


def _recovery_input_dim(rho_ref_rx: np.ndarray, *, input_dim: int | None) -> int:
    rho = np.asarray(rho_ref_rx, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] % 2 != 0:
        raise ValueError("rho_ref_rx must be a square matrix with a qubit reference subsystem.")
    inferred = rho.shape[0] // 2
    d_in = inferred if input_dim is None else int(input_dim)
    if d_in != inferred:
        raise ValueError(f"rho_ref_rx implies input_dim={inferred}, got {d_in}.")
    return d_in


def _recovery_tp_selector(*, input_dim: int, output_dim: int) -> Any:
    from scipy import sparse

    d_in = int(input_dim)
    d_out = int(output_dim)
    n = d_in * d_out
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row_in in range(d_in):
        for col_in in range(d_in):
            constraint_row = row_in * d_in + col_in
            for out_idx in range(d_out):
                choi_row = row_in * d_out + out_idx
                choi_col = col_in * d_out + out_idx
                rows.append(constraint_row)
                cols.append(choi_row * n + choi_col)
                data.append(1.0)
    return sparse.coo_matrix((data, (rows, cols)), shape=(d_in * d_in, n * n)).tocsr()


def _recovery_tp_expr(choi_var: Any, *, input_dim: int, output_dim: int) -> Any:
    import cvxpy as cp

    selector = _recovery_tp_selector(input_dim=input_dim, output_dim=output_dim)
    return selector @ cp.vec(choi_var, order="C")


def _recovery_trace_matrix_expr(choi_var: Any, *, input_dim: int, output_dim: int) -> Any:
    import cvxpy as cp

    return cp.reshape(
        _recovery_tp_expr(choi_var, input_dim=input_dim, output_dim=output_dim),
        (int(input_dim), int(input_dim)),
        order="C",
    )


def _distillation_objective_coeff(
    rho_ref_rx: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
) -> np.ndarray:
    rho4 = np.asarray(rho_ref_rx, dtype=complex).reshape(2, input_dim, 2, input_dim)
    bell4 = phi_projector(output_dim).reshape(2, output_dim, 2, output_dim)
    coeff4 = np.einsum("aibj,bras->rjsi", bell4, rho4, optimize=True)
    return coeff4.reshape(input_dim * output_dim, input_dim * output_dim)


def _recovery_success_coeff(
    rho_ref_rx: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
) -> np.ndarray:
    rho4 = np.asarray(rho_ref_rx, dtype=complex).reshape(2, input_dim, 2, input_dim)
    rho_rx = np.einsum("aras->rs", rho4, optimize=True)
    coeff4 = np.einsum("rs,ij->risj", rho_rx, np.eye(output_dim, dtype=complex), optimize=True)
    return coeff4.reshape(input_dim * output_dim, input_dim * output_dim)


def _check_choi_cptni(
    choi: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
    atol: float = 1e-8,
) -> dict[str, Any]:
    choi_arr = hermitize(np.asarray(choi, dtype=complex))
    eigs = np.linalg.eigvalsh(choi_arr).real
    trace_out = ptrace_out_choi(choi_arr, input_dim=input_dim, output_dim=output_dim)
    slack = hermitize(np.eye(input_dim, dtype=complex) - trace_out)
    slack_eigs = np.linalg.eigvalsh(slack).real
    min_choi_eig = float(np.min(eigs))
    min_trace_slack_eig = float(np.min(slack_eigs))
    return {
        "is_cp": bool(min_choi_eig >= -atol),
        "is_trace_nonincreasing": bool(min_trace_slack_eig >= -atol),
        "is_cptni": bool(min_choi_eig >= -atol and min_trace_slack_eig >= -atol),
        "min_choi_eig": min_choi_eig,
        "min_tni_slack_eig": min_trace_slack_eig,
        "trace": float(np.trace(choi_arr).real),
    }


def _solve_problem(
    problem: Any,
    choi_var: Any,
    *,
    solver: str,
    solver_options: dict[str, Any] | None,
    fallback_solvers: tuple[str, ...],
    atol: float,
) -> str:
    import cvxpy as cp

    solver_order = [str(solver)]
    for candidate in fallback_solvers:
        if candidate.upper() not in {name.upper() for name in solver_order}:
            solver_order.append(str(candidate))

    last_error: Exception | None = None
    solved_with = solver_order[0]
    for candidate in solver_order:
        kwargs = dict(solver_options or {})
        if candidate.upper() == "SCS":
            kwargs.setdefault("eps", max(float(atol), 1e-7))
            kwargs.setdefault("max_iters", 10000)
        try:
            problem.solve(solver=candidate, verbose=False, warm_start=False, **kwargs)
        except cp.error.SolverError as exc:
            last_error = exc
            continue
        solved_with = candidate
        if problem.status in {"optimal", "optimal_inaccurate"} and choi_var.value is not None:
            return solved_with

    if last_error is not None:
        raise RuntimeError(f"receiver recovery SDP failed: {last_error}") from last_error
    raise RuntimeError(f"receiver recovery SDP failed with status {problem.status!r}.")


def _heralded_result_from_choi(
    rho_ref_rx: np.ndarray,
    choi: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
    fidelity_threshold: float | None,
    solved_with: str,
    solver_status: str,
    input_trace: float,
    atol: float,
) -> HeraldedRecoveryResult:
    success_state = apply_recovery_choi_to_rx(
        rho_ref_rx,
        choi,
        input_dim=input_dim,
        output_dim=output_dim,
    )
    raw_success = float(np.real_if_close(np.trace(success_state)).real)
    success_probability = float(np.clip(raw_success, 0.0, max(input_trace, 0.0)))
    if raw_success > atol:
        conditional_state = hermitize(success_state / raw_success)
        conditional_bell = bell_fidelity_two_qubit(conditional_state, atol=atol)
        conditional_concurrence = concurrence_two_qubit(conditional_state, atol=atol)
    else:
        conditional_state = None
        conditional_bell = 0.0
        conditional_concurrence = 0.0

    cptni_atol = max(float(atol), 1e-7 if solved_with.upper() == "SCS" else float(atol))
    return HeraldedRecoveryResult(
        choi_matrix=choi,
        conditional_state=conditional_state,
        unnormalized_success_state=hermitize(success_state),
        success_probability=success_probability,
        conditional_bell_fidelity=conditional_bell,
        weighted_bell_fidelity=float(success_probability * conditional_bell),
        conditional_concurrence=conditional_concurrence,
        fidelity_threshold=fidelity_threshold,
        input_trace=input_trace,
        input_dim=input_dim,
        output_dim=output_dim,
        solver_name=solved_with,
        solver_status=solver_status,
        cptni_check=_check_choi_cptni(choi, input_dim=input_dim, output_dim=output_dim, atol=cptni_atol),
    )


__all__ = [
    "HeraldedRecoveryResult",
    "apply_channel_to_second_subsystem",
    "apply_recovery_choi_to_rx",
    "bell_fidelity_two_qubit",
    "concurrence_two_qubit",
    "evaluate_recovery_objective",
    "first_rail_recovery_choi",
    "optimize_heralded_recovery_choi",
    "recovery_objective_coefficients",
]
