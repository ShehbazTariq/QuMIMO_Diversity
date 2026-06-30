from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import opt_einsum as oe


_ATOL = 1e-12


def prod(values: Sequence[int]) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return int(out)


def as_density(state: Any, dim: int, *, atol: float = _ATOL) -> np.ndarray:
    arr = np.asarray(state, dtype=complex)
    if arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape and arr.size == dim):
        ket = arr.reshape(dim)
        norm = float(np.linalg.norm(ket))
        if norm <= atol:
            raise ValueError("state vector must be non-zero.")
        ket = ket / norm
        return np.outer(ket, ket.conj())
    if arr.shape != (dim, dim):
        raise ValueError(f"state must be a ket of length {dim} or a ({dim}, {dim}) density matrix.")
    rho = 0.5 * (arr + arr.conj().T)
    if np.linalg.norm(arr - arr.conj().T, ord="fro") > 1e-9:
        raise ValueError("density matrix must be Hermitian.")
    tr = np.trace(rho)
    if abs(tr - 1.0) > 1e-9:
        raise ValueError("density matrix must have trace 1.")
    if np.min(np.linalg.eigvalsh(rho).real) < -1e-9:
        raise ValueError("density matrix must be positive semidefinite.")
    return rho


def vec(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=complex).reshape(-1, order="F")


def maximally_entangled_state(dim: int) -> np.ndarray:
    dim = int(dim)
    ket = np.zeros(dim * dim, dtype=complex)
    for i in range(dim):
        ket[i * dim + i] = 1.0 / np.sqrt(dim)
    return ket


def phi_projector(dim: int) -> np.ndarray:
    phi = maximally_entangled_state(dim)
    return np.outer(phi, phi.conj())


def choi_from_kraus(
    kraus_ops: Sequence[np.ndarray],
    *,
    input_dim: int,
    output_dim: int,
) -> np.ndarray:
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    J = np.zeros((output_dim * input_dim, output_dim * input_dim), dtype=complex)
    for K in kraus_ops:
        K_arr = np.asarray(K, dtype=complex)
        if K_arr.shape != (output_dim, input_dim):
            raise ValueError(f"Kraus operator has shape {K_arr.shape}, expected {(output_dim, input_dim)}.")
        v = vec(K_arr)[:, None]
        J += v @ v.conj().T
    return hermitize(J)


def choi_from_action(
    action: Callable[[np.ndarray], np.ndarray],
    *,
    input_dim: int,
    output_dim: int,
) -> np.ndarray:
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    J = np.zeros((output_dim * input_dim, output_dim * input_dim), dtype=complex)
    for a in range(input_dim):
        for b in range(input_dim):
            basis = np.zeros((input_dim, input_dim), dtype=complex)
            basis[a, b] = 1.0
            block = np.asarray(action(basis), dtype=complex)
            if block.shape != (output_dim, output_dim):
                raise ValueError(
                    f"channel action returned shape {block.shape}, expected {(output_dim, output_dim)}."
                )
            row = output_dim * a
            col = output_dim * b
            J[row : row + output_dim, col : col + output_dim] = block
    return hermitize(J)


def apply_choi_to_density(J: np.ndarray, rho: np.ndarray, *, input_dim: int, output_dim: int) -> np.ndarray:
    J_arr = np.asarray(J, dtype=complex)
    rho_arr = np.asarray(rho, dtype=complex)
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    if J_arr.shape != (output_dim * input_dim, output_dim * input_dim):
        raise ValueError("J has incompatible shape.")
    if rho_arr.shape != (input_dim, input_dim):
        raise ValueError("rho has incompatible shape.")
    J4 = J_arr.reshape(input_dim, output_dim, input_dim, output_dim)
    return np.einsum("ab,aibj->ij", rho_arr, J4, optimize=True)


def kraus_from_choi(J: np.ndarray, *, input_dim: int, output_dim: int, atol: float = 1e-10) -> list[np.ndarray]:
    J_arr = hermitize(np.asarray(J, dtype=complex))
    if J_arr.shape != (output_dim * input_dim, output_dim * input_dim):
        raise ValueError("J has incompatible shape.")
    vals, vecs = np.linalg.eigh(J_arr)
    ops: list[np.ndarray] = []
    for value, vector in zip(vals, vecs.T):
        value = float(value.real)
        if value > atol:
            ops.append(np.sqrt(value) * vector.reshape((output_dim, input_dim), order="F"))
    return ops


def apply_kraus(rho: np.ndarray, kraus_ops: Sequence[np.ndarray]) -> np.ndarray:
    rho_arr = np.asarray(rho, dtype=complex)
    out_dim = int(np.asarray(kraus_ops[0]).shape[0])
    out = np.zeros((out_dim, out_dim), dtype=complex)
    for K in kraus_ops:
        K_arr = np.asarray(K, dtype=complex)
        out += K_arr @ rho_arr @ K_arr.conj().T
    return out


def hermitize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=complex)
    return 0.5 * (arr + arr.conj().T)


def ptrace_out_choi(J: np.ndarray, *, input_dim: int, output_dim: int) -> np.ndarray:
    J_arr = np.asarray(J, dtype=complex)
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    if J_arr.shape != (output_dim * input_dim, output_dim * input_dim):
        raise ValueError("J has incompatible shape.")
    J4 = J_arr.reshape(input_dim, output_dim, input_dim, output_dim)
    return np.einsum("aibi->ab", J4, optimize=True)


def check_choi_cptp(
    J: np.ndarray,
    *,
    input_dim: int,
    output_dim: int,
    atol: float = 1e-8,
) -> dict[str, Any]:
    J_arr = hermitize(np.asarray(J, dtype=complex))
    eigs = np.linalg.eigvalsh(J_arr).real
    tr_out = ptrace_out_choi(J_arr, input_dim=input_dim, output_dim=output_dim)
    tp_error = float(np.linalg.norm(tr_out - np.eye(input_dim), ord="fro"))
    min_eig = float(np.min(eigs))
    return {
        "is_cp": bool(min_eig >= -atol),
        "is_trace_preserving": bool(tp_error <= atol),
        "is_cptp": bool(min_eig >= -atol and tp_error <= atol),
        "min_choi_eig": min_eig,
        "tp_error": tp_error,
        "trace": float(np.trace(J_arr).real),
    }


def qiskit_choi(J: np.ndarray, *, input_dims: Sequence[int], output_dims: Sequence[int]) -> Any:
    try:
        from qiskit.quantum_info import Choi
    except ImportError as exc:  # pragma: no cover
        raise ImportError("qiskit is required for qiskit_choi().") from exc
    return Choi(np.asarray(J, dtype=complex), input_dims=tuple(input_dims), output_dims=tuple(output_dims))


def partial_trace_density(
    rho: np.ndarray,
    dims: Sequence[int],
    keep: int | Sequence[int],
) -> np.ndarray:
    dims_tuple = tuple(int(d) for d in dims)
    keep_tuple = (int(keep),) if isinstance(keep, int) else tuple(int(k) for k in keep)
    if not keep_tuple:
        raise ValueError("keep must contain at least one subsystem.")
    if len(set(keep_tuple)) != len(keep_tuple):
        raise ValueError("keep must not contain duplicate subsystems.")
    if any(k < 0 or k >= len(dims_tuple) for k in keep_tuple):
        raise ValueError("keep contains an out-of-range subsystem.")
    tensor = np.asarray(rho, dtype=complex).reshape(*dims_tuple, *dims_tuple)
    active_order = list(range(len(dims_tuple)))
    active_dims = list(dims_tuple)
    active_n = len(dims_tuple)
    for axis in sorted(set(range(len(dims_tuple))) - set(keep_tuple), reverse=True):
        tensor = np.trace(tensor, axis1=axis, axis2=axis + active_n)
        active_order.pop(axis)
        active_dims.pop(axis)
        active_n -= 1
    desired_order = list(keep_tuple)
    if active_order != desired_order:
        perm = [active_order.index(axis) for axis in desired_order]
        tensor = np.transpose(tensor, perm + [active_n + p for p in perm])
        active_dims = [dims_tuple[axis] for axis in desired_order]
    dim = prod(active_dims)
    return hermitize(tensor.reshape(dim, dim))


def apply_local_channel(
    rho: np.ndarray,
    kraus_ops: Sequence[np.ndarray],
    *,
    subsystem: int,
    dims: Sequence[int],
) -> np.ndarray:
    """Apply ``sum_k K_k rho K_k^dagger`` where each ``K_k`` acts on ``subsystem``.

    The local Kraus operators are contracted directly onto the subsystem index of
    ``rho`` -- reshaped as ``[left, d, right]`` row/column blocks -- so the dense
    full-dimension operator ``kron(I, K, I)`` is never materialized.  This is
    mathematically identical to ``full @ rho @ full.conj().T`` summed over Kraus
    but runs in ``O(d^2 D^2)`` time and ``O(D^2)``
    memory instead of ``O(D^3)`` / ``O(D^2)`` per Kraus, which matters because this
    routine is reused for every rail in the channel and once per basis element of
    the Choi construction.
    """
    rho_arr = np.asarray(rho, dtype=complex)
    dims_tuple = tuple(int(d) for d in dims)
    subsystem = int(subsystem)
    if not (0 <= subsystem < len(dims_tuple)):
        raise ValueError("subsystem is out of range.")
    dim = prod(dims_tuple)
    if rho_arr.shape != (dim, dim):
        raise ValueError(f"rho must have shape {(dim, dim)}.")

    d = dims_tuple[subsystem]
    left = prod(dims_tuple[:subsystem])
    right = prod(dims_tuple[subsystem + 1 :])

    out = np.zeros_like(rho_arr)
    if not kraus_ops:
        return out

    # rho axes:  (L, c, R) row block, (M, e, S) col block;  K[a, c], conj(K)[b, e].
    rho6 = rho_arr.reshape(left, d, right, left, d, right)
    for K in kraus_ops:
        K_arr = np.asarray(K, dtype=complex)
        if K_arr.shape != (d, d):
            raise ValueError(f"local operator must have shape {(d, d)}.")
        contracted = oe.contract(
            "ac,LcRMeS,be->LaRMbS",
            K_arr,
            rho6,
            K_arr.conj(),
            optimize="auto",
        )
        out += contracted.reshape(dim, dim)
    return out


def digits_from_index(index: int, dims: Sequence[int]) -> tuple[int, ...]:
    dims_tuple = tuple(int(d) for d in dims)
    return tuple(int(x) for x in np.unravel_index(int(index), dims_tuple))


def index_from_digits(digits: Sequence[int], dims: Sequence[int]) -> int:
    return int(np.ravel_multi_index(tuple(int(x) for x in digits), tuple(int(d) for d in dims)))
