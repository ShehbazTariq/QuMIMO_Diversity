from __future__ import annotations

import itertools
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

try:  # pragma: no cover
    from .utils import (
        _ATOL,
        apply_choi_to_density,
        hermitize,
        partial_trace_density,
        phi_projector,
        ptrace_out_choi,
    )
except ImportError:  # pragma: no cover
    from utils import (
        _ATOL,
        apply_choi_to_density,
        hermitize,
        partial_trace_density,
        phi_projector,
        ptrace_out_choi,
    )


_SDP_CHOI_CACHE_MAXSIZE = 32
_SDP_CHOI_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_ANALYTIC_CHOI_CACHE_MAXSIZE = 64
_ANALYTIC_CHOI_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_CLIFFORD_CACHE: list[np.ndarray] | None = None


@dataclass(frozen=True)
class CloneResult:
    joint_state: np.ndarray
    marginals: dict[int, np.ndarray]
    marginal_shrink: np.ndarray
    marginal_fidelities: np.ndarray
    gamma_vec: np.ndarray | None
    asymmetry: np.ndarray | None
    family: str


def _normalize_weights(
    values: Sequence[float] | np.ndarray,
    *,
    name: str,
    min_value: float = 0.0,
    atol: float = _ATOL,
) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size < 1:
        raise ValueError(f"{name} must contain at least one entry.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite entries.")
    if np.any(arr < min_value - atol):
        raise ValueError(f"{name} entries must be at least {min_value}.")
    arr = np.maximum(arr, min_value)
    total = float(np.sum(arr))
    if total <= atol:
        raise ValueError(f"{name} must contain at least one positive entry.")
    return arr / total


def _density_from_qubit(state: Any, *, atol: float = _ATOL) -> np.ndarray:
    if hasattr(state, "data") and not isinstance(state, np.ndarray):
        arr = np.asarray(state.data, dtype=complex)
    else:
        arr = np.asarray(state, dtype=complex)

    if arr.ndim == 1 or (arr.ndim == 2 and arr.size == 2 and 1 in arr.shape):
        ket = arr.reshape(2)
        norm = float(np.linalg.norm(ket))
        if norm <= atol:
            raise ValueError("input ket must be non-zero.")
        ket = ket / norm
        return np.outer(ket, ket.conj())

    if arr.shape != (2, 2):
        raise ValueError("input must be a qubit ket or a 2x2 density matrix.")
    rho = hermitize(arr)
    if np.linalg.norm(arr - arr.conj().T, ord="fro") > 1e-9:
        raise ValueError("density matrix must be Hermitian.")
    if abs(np.trace(rho) - 1.0) > 1e-9:
        raise ValueError("density matrix must have trace 1.")
    if np.min(np.linalg.eigvalsh(rho).real) < -1e-9:
        raise ValueError("density matrix must be positive semidefinite.")
    return rho


def _basis_index(bits: Sequence[int]) -> int:
    out = 0
    for bit in bits:
        out = 2 * out + int(bit)
    return out


def _kron_all(factors: Sequence[np.ndarray]) -> np.ndarray:
    if not factors:
        raise ValueError("factors must not be empty.")
    out = np.asarray(factors[0], dtype=complex)
    for factor in factors[1:]:
        out = np.kron(out, np.asarray(factor, dtype=complex))
    return out


def _sdp_cache_key(
    *,
    N: int,
    marginal_shrink: Sequence[float],
    solver: str,
    eps: float,
) -> tuple[Any, ...]:
    shrink = tuple(float(x) for x in np.round(np.asarray(marginal_shrink, dtype=float), 12))
    return (int(N), shrink, str(solver).upper(), float(eps))


def _analytic_cache_key(
    *,
    N: int,
    amplitudes: Sequence[float],
) -> tuple[Any, ...]:
    values = tuple(float(x) for x in np.round(np.asarray(amplitudes, dtype=float), 12))
    return (int(N), values)


def clear_cloner_sdp_cache() -> None:
    """Clear the process-local cache of solved N>2 cloner Choi matrices."""
    _SDP_CHOI_CACHE.clear()
    _ANALYTIC_CHOI_CACHE.clear()


def cloner_sdp_cache_info() -> dict[str, int]:
    return {
        "size": len(_SDP_CHOI_CACHE),
        "maxsize": _SDP_CHOI_CACHE_MAXSIZE,
        "analytic_size": len(_ANALYTIC_CHOI_CACHE),
        "analytic_maxsize": _ANALYTIC_CHOI_CACHE_MAXSIZE,
    }


def _pauli_action_key(U: np.ndarray) -> tuple[int, ...]:
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    paulis = (X, Y, Z)
    rotation = np.array(
        [
            [0.5 * np.trace(P @ U @ Q @ U.conj().T).real for Q in paulis]
            for P in paulis
        ]
    )
    return tuple(int(x) for x in np.rint(rotation).reshape(-1))


def _single_qubit_cliffords() -> list[np.ndarray]:
    global _CLIFFORD_CACHE
    if _CLIFFORD_CACHE is not None:
        return _CLIFFORD_CACHE

    I = np.eye(2, dtype=complex)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    S = np.diag([1.0, 1.0j]).astype(complex)
    group = [I]
    keys = {_pauli_action_key(I)}
    queue = [I]
    while queue:
        U = queue.pop(0)
        for generator in (H, S):
            candidate = generator @ U
            key = _pauli_action_key(candidate)
            if key not in keys:
                keys.add(key)
                group.append(candidate)
                queue.append(candidate)
    if len(group) != 24:
        raise RuntimeError("single-qubit Clifford generation failed.")
    _CLIFFORD_CACHE = group
    return group


def _kron_power(matrix: np.ndarray, exponent: int) -> np.ndarray:
    out = np.array([[1.0]], dtype=complex)
    for _ in range(int(exponent)):
        out = np.kron(out, np.asarray(matrix, dtype=complex))
    return out


def _clifford_twirl_choi(J: np.ndarray, *, N: int) -> np.ndarray:
    twirled = np.zeros_like(np.asarray(J, dtype=complex))
    cliffords = _single_qubit_cliffords()
    for U in cliffords:
        output_unitary = _kron_power(U.conj().T, int(N))
        transform = np.kron(U.T, output_unitary)
        twirled += transform @ J @ transform.conj().T
    return hermitize(twirled / len(cliffords))


def _partial_trace_operator(
    op: np.ndarray,
    *,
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

    tensor = np.asarray(op, dtype=complex).reshape(*dims_tuple, *dims_tuple)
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
    dim = int(np.prod(active_dims))
    return tensor.reshape(dim, dim)


class UniversalQubitCloner:
    """
    Universal 1-to-N qubit cloner parameterized by a cloning asymmetry vector.

    The output clone register is ordered the same way as ``gamma_vec``:
    a larger entry gives that clone a larger isotropic shrink factor and hence
    a stronger retained Bell-pair concurrence after cloning.
    """

    def __init__(
        self,
        N: int | None = None,
        *,
        gamma_vec: Sequence[float] | None = None,
        asymmetry: Sequence[float] | None = None,
        lambda_: Sequence[float] | None = None,
        marginal_shrink: Sequence[float] | None = None,
        dtype: np.dtype = np.complex128,
        atol: float = _ATOL,
        max_choi_dim: int = 4096,
        max_dense_bytes: int = 2_000_000_000,
        sdp_solver: str = "CVXOPT",
        sdp_eps: float = 1e-7,
        choi_backend: str = "analytic",
    ) -> None:
        if gamma_vec is not None and asymmetry is not None:
            raise ValueError("Provide only one of gamma_vec or asymmetry.")
        if gamma_vec is not None and lambda_ is not None:
            raise ValueError("Provide only one of gamma_vec or lambda_.")
        if asymmetry is not None and lambda_ is not None:
            raise ValueError("Provide only one of asymmetry or lambda_.")
        if gamma_vec is None:
            gamma_vec = asymmetry if asymmetry is not None else lambda_
        if gamma_vec is not None and marginal_shrink is not None:
            raise ValueError("Provide only one of gamma_vec or marginal_shrink.")
        if N is None:
            source = gamma_vec if gamma_vec is not None else marginal_shrink
            if source is None:
                raise ValueError("Provide N, gamma_vec, or marginal_shrink.")
            N = int(np.asarray(source).size)

        self.N = int(N)
        if self.N <= 0:
            raise ValueError("N must be positive.")
        self.input_dim = 2
        self.output_dim = 2**self.N
        self.input_dims = (2,)
        self.output_dims = tuple([2] * self.N)
        self.dtype = np.dtype(dtype)
        self.atol = float(atol)
        self.max_choi_dim = int(max_choi_dim)
        self.max_dense_bytes = int(max_dense_bytes)
        self.sdp_solver = str(sdp_solver)
        self.sdp_eps = float(sdp_eps)
        self.choi_backend = str(choi_backend)
        if self.choi_backend not in {"analytic", "sdp"}:
            raise ValueError("choi_backend must be 'analytic' or 'sdp'.")
        self._symmetric_projector_cache: np.ndarray | None = None
        self._cloning_isometry_cache: np.ndarray | None = None
        self._analytic_choi_cache: np.ndarray | None = None
        self._sdp_choi_cache: np.ndarray | None = None
        self._uses_sdp_choi = False

        if marginal_shrink is not None:
            self.gamma_vec = None
            self.asymmetry = None
            self.marginal_shrink = self._validate_manual_shrink(marginal_shrink)
            self._configure_from_manual_shrink()
        else:
            if gamma_vec is None:
                gamma_vec = np.ones(self.N, dtype=float)
            self.gamma_vec = _normalize_weights(
                gamma_vec,
                name="gamma_vec",
                atol=self.atol,
            )
            self.asymmetry = self.gamma_vec
            if self.gamma_vec.size != self.N:
                raise ValueError(f"gamma_vec must have shape ({self.N},).")
            self._configure_from_asymmetry()

    @property
    def marginal_fidelities(self) -> np.ndarray:
        return 0.5 * (1.0 + self.marginal_shrink)

    @property
    def lambda_(self) -> np.ndarray | None:
        if self.gamma_vec is None:
            return None
        return np.array(self.gamma_vec, copy=True)

    @staticmethod
    def _clone_amplitudes(gamma_vec: Sequence[float]) -> np.ndarray:
        weights = np.asarray(gamma_vec, dtype=float).reshape(-1)
        pair_sum = 0.5 * (float(np.sum(weights)) ** 2 - float(weights @ weights))
        norm = np.sqrt(float(weights @ weights) + pair_sum)
        if norm <= _ATOL:
            raise ValueError("gamma_vec must contain at least one positive entry.")
        return weights / norm

    @staticmethod
    def _marginal_shrink_from_amplitudes(beta_vec: Sequence[float]) -> np.ndarray:
        beta = np.asarray(beta_vec, dtype=float).reshape(-1)
        total = float(np.sum(beta))
        pair_total = 0.5 * (total * total - float(beta @ beta))
        pairs_with_i = beta * (total - beta)
        pairs_without_i = pair_total - pairs_with_i
        shrink = beta * beta + pairs_with_i + pairs_without_i / 3.0
        return np.clip(shrink, -1.0 / 3.0, 1.0)

    def _validate_manual_shrink(self, marginal_shrink: Sequence[float]) -> np.ndarray:
        shrink = np.asarray(marginal_shrink, dtype=float).reshape(-1)
        if shrink.shape != (self.N,):
            raise ValueError(f"marginal_shrink must have shape ({self.N},).")
        if not np.all(np.isfinite(shrink)):
            raise ValueError("marginal_shrink must contain finite entries.")
        if np.any(shrink < -1.0 / 3.0 - self.atol) or np.any(
            shrink > 1.0 + self.atol
        ):
            raise ValueError("qubit isotropic shrink values must be in [-1/3, 1].")
        return np.clip(shrink, -1.0 / 3.0, 1.0)

    def _configure_from_asymmetry(self) -> None:
        self.beta_vec = self._clone_amplitudes(self.gamma_vec)
        self.clone_amplitudes = self.beta_vec
        self.marginal_shrink = self._marginal_shrink_from_amplitudes(
            self.beta_vec
        )

        if self.N == 1:
            self.family = "identity_1_to_1"
            self.symmetric_weight = 0.0
            self.routing_weights = np.ones(1, dtype=float)
            self.symmetric_shrink = 1.0
            return

        if self.N == 2:
            self.family = "optimal_universal_1_to_2"
            self.symmetric_weight = np.nan
            self.routing_weights = np.zeros(2, dtype=float)
            self.symmetric_shrink = 2.0 / 3.0
            return

        self.family = "optimal_marginal_tradeoff_1_to_n"
        self.symmetric_weight = np.nan
        self.routing_weights = np.zeros(self.N, dtype=float)
        self.symmetric_shrink = float((self.N + 2.0) / (3.0 * self.N))
        self._uses_sdp_choi = True

    def _configure_from_manual_shrink(self) -> None:
        if self.N == 1:
            self.family = "manual_isotropic_1_to_1"
            self.symmetric_weight = 0.0
            self.routing_weights = np.ones(1, dtype=float)
            self.symmetric_shrink = float(self.marginal_shrink[0])
            return

        if self.N == 2 and self._try_configure_optimal_1_to_2_from_shrink():
            return

        self.family = "manual_conservative_universal_1_to_n"
        self.symmetric_shrink = float((self.N + 2.0) / (3.0 * self.N))
        denom = self.N * self.symmetric_shrink - 1.0
        if denom <= self.atol:
            raise ValueError("manual marginal_shrink is not supported for this N.")

        symmetric_weight = (float(np.sum(self.marginal_shrink)) - 1.0) / denom
        routing_weights = self.marginal_shrink - symmetric_weight * self.symmetric_shrink
        if (
            symmetric_weight < -1e-9
            or symmetric_weight > 1.0 + 1e-9
            or np.any(routing_weights < -1e-9)
        ):
            raise ValueError(
                "marginal_shrink is outside the conservative physical cloner polytope."
            )

        self.symmetric_weight = float(np.clip(symmetric_weight, 0.0, 1.0))
        self.routing_weights = np.clip(routing_weights, 0.0, None)
        total = self.symmetric_weight + float(np.sum(self.routing_weights))
        if not np.isclose(total, 1.0, atol=1e-8):
            self.symmetric_weight /= total
            self.routing_weights /= total

    def _try_configure_optimal_1_to_2_from_shrink(self) -> bool:
        s0, s1 = self.marginal_shrink
        total = float(s0 + s1)
        if total <= self.atol:
            return False

        denom = 2.0 / total
        p = 0.5 * (1.0 + (s0 - s1) * denom / 2.0)
        q = 1.0 - p
        if p < -1e-9 or q < -1e-9:
            return False

        test = UniversalQubitCloner(N=2, gamma_vec=[p, q], atol=self.atol)
        if not np.allclose(test.marginal_shrink, self.marginal_shrink, atol=1e-8):
            return False

        self.family = "manual_optimal_universal_1_to_2"
        self.gamma_vec = np.array([p, q], dtype=float)
        self.asymmetry = self.gamma_vec
        self.beta_vec = self._clone_amplitudes(self.gamma_vec)
        self.clone_amplitudes = self.beta_vec
        self.symmetric_weight = np.nan
        self.routing_weights = np.zeros(2, dtype=float)
        self.symmetric_shrink = 2.0 / 3.0
        return True

    def _symmetric_projector(self) -> np.ndarray:
        if self._symmetric_projector_cache is not None:
            return self._symmetric_projector_cache

        projector = np.zeros((self.output_dim, self.output_dim), dtype=self.dtype)
        for num_ones in range(self.N + 1):
            indices: list[int] = []
            for ones_positions in itertools.combinations(range(self.N), num_ones):
                bits = [0] * self.N
                for pos in ones_positions:
                    bits[pos] = 1
                indices.append(_basis_index(bits))

            dicke = np.zeros(self.output_dim, dtype=self.dtype)
            dicke[indices] = 1.0 / np.sqrt(len(indices))
            projector += np.outer(dicke, dicke.conj())

        self._symmetric_projector_cache = projector
        return projector

    def _optimal_1_to_2_isometry(self) -> np.ndarray:
        assert self.gamma_vec is not None
        p, q = self.gamma_vec
        norm = np.sqrt(1.0 + p**2 + q**2)
        V = np.zeros((8, 2), dtype=self.dtype)

        V[_basis_index([0, 0, 0]), 0] = 1.0 / norm
        V[_basis_index([0, 1, 1]), 0] = p / norm
        V[_basis_index([1, 0, 1]), 0] = q / norm

        V[_basis_index([1, 1, 1]), 1] = 1.0 / norm
        V[_basis_index([1, 0, 0]), 1] = p / norm
        V[_basis_index([0, 1, 0]), 1] = q / norm
        return V

    def _cloning_isometry(self) -> np.ndarray:
        if self._cloning_isometry_cache is not None:
            return self._cloning_isometry_cache
        if self.N < 2:
            raise ValueError("the cloning isometry is only used for N >= 2.")
        if not hasattr(self, "clone_amplitudes"):
            raise ValueError("the cloning isometry requires asymmetry amplitudes.")

        total_subsystems = 2 * self.N - 1
        row_dim = 2**total_subsystems
        V = np.zeros((row_dim, 2), dtype=self.dtype)
        bell_norm = 1.0 / np.sqrt(2.0 ** (self.N - 1))
        for input_bit in (0, 1):
            for clone, amplitude in enumerate(self.clone_amplitudes):
                if abs(amplitude) <= self.atol:
                    continue
                paired_clones = [idx for idx in range(self.N) if idx != clone]
                for bell_bits in itertools.product((0, 1), repeat=self.N - 1):
                    clone_bits = [0] * self.N
                    clone_bits[clone] = input_bit
                    for pos, paired_clone in enumerate(paired_clones):
                        clone_bits[paired_clone] = int(bell_bits[pos])
                    digits = [*clone_bits, *[int(bit) for bit in bell_bits]]
                    V[_basis_index(digits), input_bit] += amplitude * bell_norm

        self._cloning_isometry_cache = V
        return V

    def _symmetric_joint_from_operator(self, op: np.ndarray) -> np.ndarray:
        projector = self._symmetric_projector()
        embedded = np.kron(
            np.asarray(op, dtype=self.dtype),
            np.eye(2 ** (self.N - 1), dtype=self.dtype),
        )
        return (2.0 / (self.N + 1.0)) * (projector @ embedded @ projector)

    def _routed_joint_from_operator(self, op: np.ndarray, clone: int) -> np.ndarray:
        tau = np.eye(2, dtype=self.dtype) / 2.0
        factors = [tau] * self.N
        factors[int(clone)] = np.asarray(op, dtype=self.dtype)
        return _kron_all(factors)

    def _single_output_depolarizing_operator(self, op: np.ndarray) -> np.ndarray:
        shrink = float(self.marginal_shrink[0])
        return (
            shrink * op
            + (1.0 - shrink) * np.trace(op) * np.eye(2, dtype=self.dtype) / 2.0
        )

    @staticmethod
    def _basis(n: int, i: int) -> np.ndarray:
        v = np.zeros((int(n), 1), dtype=complex)
        v[int(i), 0] = 1.0
        return v

    @staticmethod
    def _depolarizing_choi_from_shrink(shrink: float) -> np.ndarray:
        s = float(shrink)
        return hermitize(2.0 * s * phi_projector(2) + (1.0 - s) * np.eye(4) / 2.0)

    @staticmethod
    def _permute_output_k_to_end(N: int, k: int) -> np.ndarray:
        N = int(N)
        k = int(k)
        n_out = 2**N
        P = np.zeros((n_out, n_out), dtype=complex)
        for flat in range(n_out):
            digits = list(np.unravel_index(flat, tuple([2] * N)))
            selected = digits[k]
            rest = [digits[j] for j in range(N) if j != k]
            new_digits = [*rest, selected]
            target = int(np.ravel_multi_index(tuple(new_digits), tuple([2] * N)))
            P[target, flat] = 1.0
        return P

    @classmethod
    def _trace_outputs_expr(cls, J: Any, *, N: int) -> Any:
        import cvxpy as cp

        n_out = 2**int(N)
        rows: list[list[Any]] = []
        for a in range(2):
            row: list[Any] = []
            for b in range(2):
                entry = 0
                for out_index in range(n_out):
                    entry = entry + J[a * n_out + out_index, b * n_out + out_index]
                row.append(entry)
            rows.append(row)
        return cp.bmat(rows)

    @classmethod
    def _reduce_clone_choi_expr(cls, J: Any, *, N: int, clone: int) -> Any:
        import cvxpy as cp

        N = int(N)
        n_out = 2**N
        clone = int(clone)
        other_clones = [idx for idx in range(N) if idx != clone]
        other_configs = list(itertools.product((0, 1), repeat=N - 1))
        output_dims = tuple([2] * N)
        rows: list[list[Any]] = []
        for a in range(2):
            for s in range(2):
                row: list[Any] = []
                for b in range(2):
                    for t in range(2):
                        entry = 0
                        for other in other_configs:
                            row_digits = [0] * N
                            col_digits = [0] * N
                            row_digits[clone] = s
                            col_digits[clone] = t
                            for port, value in zip(other_clones, other):
                                row_digits[port] = int(value)
                                col_digits[port] = int(value)
                            row_out = int(np.ravel_multi_index(tuple(row_digits), output_dims))
                            col_out = int(np.ravel_multi_index(tuple(col_digits), output_dims))
                            entry = entry + J[a * n_out + row_out, b * n_out + col_out]
                        row.append(entry)
                rows.append(row)
        return cp.bmat(rows)

    def _sdp_choi_matrix(self) -> np.ndarray:
        if self._sdp_choi_cache is not None:
            return np.array(self._sdp_choi_cache, copy=True)

        key = _sdp_cache_key(
            N=self.N,
            marginal_shrink=self.marginal_shrink,
            solver=self.sdp_solver,
            eps=self.sdp_eps,
        )
        cached = _SDP_CHOI_CACHE.get(key)
        if cached is not None:
            _SDP_CHOI_CACHE.move_to_end(key)
            self._sdp_choi_cache = np.asarray(cached, dtype=self.dtype)
            return np.array(self._sdp_choi_cache, copy=True)

        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "cvxpy is required for the N>2 asymmetric cloner Choi construction."
            ) from exc

        n = self.output_dim * self.input_dim
        J = cp.Variable((n, n), hermitian=True)
        constraints = [
            J >> 0,
            self._trace_outputs_expr(J, N=self.N) == np.eye(2, dtype=complex),
        ]
        for clone, shrink in enumerate(self.marginal_shrink):
            constraints.append(
                self._reduce_clone_choi_expr(J, N=self.N, clone=clone)
                == self._depolarizing_choi_from_shrink(float(shrink))
            )

        problem = cp.Problem(cp.Minimize(0), constraints)
        kwargs: dict[str, Any] = {}
        if self.sdp_solver.upper() == "SCS":
            kwargs["eps"] = self.sdp_eps
        problem.solve(solver=self.sdp_solver, verbose=False, **kwargs)
        if problem.status not in {"optimal", "optimal_inaccurate"} or J.value is None:
            raise RuntimeError(f"cloner Choi SDP failed with status {problem.status!r}.")

        self._sdp_choi_cache = hermitize(np.asarray(J.value, dtype=self.dtype))
        _SDP_CHOI_CACHE[key] = np.array(self._sdp_choi_cache, copy=True)
        _SDP_CHOI_CACHE.move_to_end(key)
        while len(_SDP_CHOI_CACHE) > _SDP_CHOI_CACHE_MAXSIZE:
            _SDP_CHOI_CACHE.popitem(last=False)
        return np.array(self._sdp_choi_cache, copy=True)

    def _telecloning_resource_state(self) -> np.ndarray:
        if self.N <= 2:
            raise ValueError("the telecloning resource is only used for N > 2.")
        if not hasattr(self, "clone_amplitudes"):
            raise ValueError("the telecloning resource requires asymmetry amplitudes.")

        state = np.zeros(2 * self.output_dim, dtype=self.dtype)
        for clone, amplitude in enumerate(self.clone_amplitudes):
            if abs(amplitude) <= self.atol:
                continue
            for input_bit in (0, 1):
                for rest_bit in (0, 1):
                    output_bits = [rest_bit] * self.N
                    output_bits[clone] = input_bit
                    output_index = _basis_index(output_bits)
                    state[input_bit * self.output_dim + output_index] += amplitude / 2.0
        return state

    def _analytic_choi_matrix(self) -> np.ndarray:
        if self._analytic_choi_cache is not None:
            return np.array(self._analytic_choi_cache, copy=True)

        key = _analytic_cache_key(N=self.N, amplitudes=self.clone_amplitudes)
        cached = _ANALYTIC_CHOI_CACHE.get(key)
        if cached is not None:
            _ANALYTIC_CHOI_CACHE.move_to_end(key)
            self._analytic_choi_cache = np.asarray(cached, dtype=self.dtype)
            return np.array(self._analytic_choi_cache, copy=True)

        resource = self._telecloning_resource_state()
        norm = float(np.vdot(resource, resource).real)
        if not np.isclose(norm, 1.0, atol=1e-9):
            raise RuntimeError("analytic cloner resource is not normalized.")
        pure_choi = 2.0 * np.outer(resource, resource.conj())
        self._analytic_choi_cache = _clifford_twirl_choi(pure_choi, N=self.N).astype(
            self.dtype,
            copy=False,
        )
        _ANALYTIC_CHOI_CACHE[key] = np.array(self._analytic_choi_cache, copy=True)
        _ANALYTIC_CHOI_CACHE.move_to_end(key)
        while len(_ANALYTIC_CHOI_CACHE) > _ANALYTIC_CHOI_CACHE_MAXSIZE:
            _ANALYTIC_CHOI_CACHE.popitem(last=False)
        return np.array(self._analytic_choi_cache, copy=True)

    def apply_operator(self, op: np.ndarray) -> np.ndarray:
        op_arr = np.asarray(op, dtype=self.dtype)
        if op_arr.shape != (2, 2):
            raise ValueError("op must have shape (2, 2).")

        if self.N == 1:
            if self.family == "identity_1_to_1":
                return np.asarray(op_arr, dtype=self.dtype)
            return np.asarray(self._single_output_depolarizing_operator(op_arr), dtype=self.dtype)

        if self._uses_sdp_choi:
            return np.asarray(
                apply_choi_to_density(
                    self.choi_matrix(),
                    op_arr,
                    input_dim=self.input_dim,
                    output_dim=self.output_dim,
                ),
                dtype=self.dtype,
            )

        if self.family in {
            "optimal_universal_1_to_2",
            "manual_optimal_universal_1_to_2",
        }:
            V = self._cloning_isometry()
            encoded = V @ op_arr @ V.conj().T
            all_dims = tuple([2] * (2 * self.N - 1))
            out = _partial_trace_operator(
                encoded,
                dims=all_dims,
                keep=tuple(range(self.N)),
            )
            return np.asarray(out, dtype=self.dtype)

        out = np.zeros((self.output_dim, self.output_dim), dtype=self.dtype)
        if self.symmetric_weight > self.atol:
            out += self.symmetric_weight * self._symmetric_joint_from_operator(op_arr)
        for clone, weight in enumerate(self.routing_weights):
            if weight > self.atol:
                out += weight * self._routed_joint_from_operator(op_arr, clone)
        return out

    def joint_state(self, state: Any) -> np.ndarray:
        rho = _density_from_qubit(state, atol=self.atol)
        return hermitize(self.apply_operator(rho))

    output_state = joint_state
    apply = joint_state

    def marginal(self, state: Any, clone: int, *, already_joint: bool = False) -> np.ndarray:
        clone = int(clone)
        if not (0 <= clone < self.N):
            raise ValueError("clone index out of range.")
        if already_joint:
            rho_joint = np.asarray(state, dtype=self.dtype)
            return partial_trace_density(rho_joint, dims=self.output_dims, keep=clone)
        return self.depolarized_marginal(state, clone)

    def marginals(self, state: Any, *, already_joint: bool = False) -> dict[int, np.ndarray]:
        return {
            clone: self.marginal(state, clone, already_joint=already_joint)
            for clone in range(self.N)
        }

    def depolarized_marginal(self, state: Any, clone: int) -> np.ndarray:
        rho = _density_from_qubit(state, atol=self.atol)
        clone = int(clone)
        if not (0 <= clone < self.N):
            raise ValueError("clone index out of range.")
        tau = np.eye(2, dtype=self.dtype) / 2.0
        shrink = float(self.marginal_shrink[clone])
        return hermitize(shrink * rho + (1.0 - shrink) * tau)

    def clone(self, state: Any) -> CloneResult:
        joint = self.joint_state(state)
        return CloneResult(
            joint_state=joint,
            marginals=self.marginals(joint, already_joint=True),
            marginal_shrink=np.array(self.marginal_shrink, copy=True),
            marginal_fidelities=self.marginal_fidelities,
            gamma_vec=(
                None if self.gamma_vec is None else np.array(self.gamma_vec, copy=True)
            ),
            asymmetry=(
                None if self.asymmetry is None else np.array(self.asymmetry, copy=True)
            ),
            family=self.family,
        )

    def apply_to_second_subsystem(self, rho_ref_qubit: np.ndarray) -> np.ndarray:
        """
        Apply ``I_ref tensor cloner`` to a reference-qubit/transmitted-qubit state.

        The returned density matrix has subsystem dimensions
        ``(2, *self.output_dims)``: one kept TX reference qubit followed by the
        N cloned qubits that can be launched into the channel rails.
        """
        rho = hermitize(np.asarray(rho_ref_qubit, dtype=self.dtype))
        if rho.shape != (4, 4):
            raise ValueError("rho_ref_qubit must be a two-qubit density matrix.")
        J4 = self.choi_matrix().reshape(self.input_dim, self.output_dim, self.input_dim, self.output_dim)
        rho4 = rho.reshape(2, self.input_dim, 2, self.input_dim)
        out = np.einsum("rasb,aibj->risj", rho4, J4, optimize=True)
        return hermitize(out.reshape(2 * self.output_dim, 2 * self.output_dim))

    def clone_entangled_pair(self, rho_pair: np.ndarray | None = None) -> np.ndarray:
        """
        Clone the transmitted half of an entangled pair.

        If ``rho_pair`` is omitted, the input is ``|Phi+><Phi+|``. The output
        can be passed directly as ``rho_ref_input`` to
        ``joint_entangled_pair_channel_kpis``.
        """
        if rho_pair is None:
            rho_pair = phi_projector(2)
        return self.apply_to_second_subsystem(rho_pair)

    def reference_clone_marginal(self, rho_ref_clones: np.ndarray, clone: int) -> np.ndarray:
        clone = int(clone)
        if not (0 <= clone < self.N):
            raise ValueError("clone index out of range.")
        rho = hermitize(np.asarray(rho_ref_clones, dtype=self.dtype))
        expected = (2 * self.output_dim, 2 * self.output_dim)
        if rho.shape != expected:
            raise ValueError(f"rho_ref_clones must have shape {expected}.")
        return partial_trace_density(
            rho,
            dims=(2, *self.output_dims),
            keep=(0, clone + 1),
        )

    def _guard_choi(self) -> None:
        matrix_dim = self.input_dim * self.output_dim
        entries = matrix_dim * matrix_dim
        bytes_needed = entries * np.dtype(np.complex128).itemsize
        if matrix_dim > self.max_choi_dim or bytes_needed > self.max_dense_bytes:
            raise ValueError(
                "Requested dense cloner Choi matrix is too large. Increase "
                "max_choi_dim/max_dense_bytes explicitly if needed."
            )

    def choi_matrix(self) -> np.ndarray:
        if self._uses_sdp_choi:
            if self.choi_backend == "sdp":
                return self._sdp_choi_matrix()
            return self._analytic_choi_matrix()

        self._guard_choi()
        J = np.zeros((self.output_dim * 2, self.output_dim * 2), dtype=self.dtype)
        for a in range(2):
            for b in range(2):
                basis = np.zeros((2, 2), dtype=self.dtype)
                basis[a, b] = 1.0
                block = self.apply_operator(basis)
                row = self.output_dim * a
                col = self.output_dim * b
                J[row : row + self.output_dim, col : col + self.output_dim] = block
        return hermitize(J)

    def kraus_ops(self, *, atol: float = 1e-12) -> list[np.ndarray]:
        vals, vecs = np.linalg.eigh(self.choi_matrix())
        ops: list[np.ndarray] = []
        for val, vec in zip(vals, vecs.T):
            val = float(val.real)
            if val > atol:
                ops.append(np.sqrt(val) * vec.reshape((self.output_dim, 2), order="F"))
        return ops

    def kraus(self) -> Any:
        try:
            from qiskit.quantum_info import Kraus
        except ImportError as exc:  # pragma: no cover
            raise ImportError("qiskit is required for UniversalQubitCloner.kraus().") from exc
        return Kraus(
            self.kraus_ops(),
            input_dims=self.input_dims,
            output_dims=self.output_dims,
        )

    def choi(self) -> Any:
        try:
            from qiskit.quantum_info import Choi
        except ImportError as exc:  # pragma: no cover
            raise ImportError("qiskit is required for UniversalQubitCloner.choi().") from exc
        return Choi(
            self.choi_matrix(),
            input_dims=self.input_dims,
            output_dims=self.output_dims,
        )

    def check_cptp(self, *, atol: float = 1e-6) -> dict[str, Any]:
        J = hermitize(self.choi_matrix())
        eigs = np.linalg.eigvalsh(J).real
        tr_out = ptrace_out_choi(J, input_dim=self.input_dim, output_dim=self.output_dim)
        tp_error = float(np.linalg.norm(tr_out - np.eye(self.input_dim), ord="fro"))
        min_eig = float(np.min(eigs))
        return {
            "is_cp": bool(min_eig >= -atol),
            "is_trace_preserving": bool(tp_error <= atol),
            "is_cptp": bool(min_eig >= -atol and tp_error <= atol),
            "min_choi_eig": min_eig,
            "tp_error": tp_error,
            "trace": float(np.trace(J).real),
            "num_kraus": int(np.count_nonzero(eigs > atol)),
        }


AsymmetricUniversalCloner = UniversalQubitCloner
OneToNAsymmetricCloner = UniversalQubitCloner


def clone_1_to_n(
    state: Any,
    asymmetry: Sequence[float] | None = None,
    *,
    gamma_vec: Sequence[float] | None = None,
    lambda_: Sequence[float] | None = None,
    marginal_shrink: Sequence[float] | None = None,
) -> CloneResult:
    cloner = UniversalQubitCloner(
        gamma_vec=gamma_vec,
        asymmetry=asymmetry,
        lambda_=lambda_,
        marginal_shrink=marginal_shrink,
    )
    return cloner.clone(state)


def clone_entangled_pair(
    asymmetry: Sequence[float] | None = None,
    *,
    gamma_vec: Sequence[float] | None = None,
    N: int | None = None,
    rho_pair: np.ndarray | None = None,
    lambda_: Sequence[float] | None = None,
) -> np.ndarray:
    cloner = UniversalQubitCloner(N=N, gamma_vec=gamma_vec, asymmetry=asymmetry, lambda_=lambda_)
    return cloner.clone_entangled_pair(rho_pair)


__all__ = [
    "AsymmetricUniversalCloner",
    "CloneResult",
    "OneToNAsymmetricCloner",
    "UniversalQubitCloner",
    "clear_cloner_sdp_cache",
    "cloner_sdp_cache_info",
    "clone_1_to_n",
    "clone_entangled_pair",
]
