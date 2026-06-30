from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from typing import Any, Literal, Mapping, Sequence

import numpy as np

try:  # pragma: no cover
    from .utils import (
        _ATOL,
        apply_local_channel,
        as_density,
        check_choi_cptp,
        choi_from_action,
        choi_from_kraus,
        digits_from_index,
        hermitize,
        index_from_digits,
        prod,
        qiskit_choi,
    )
except ImportError:  # pragma: no cover
    from utils import (
        _ATOL,
        apply_local_channel,
        as_density,
        check_choi_cptp,
        choi_from_action,
        choi_from_kraus,
        digits_from_index,
        hermitize,
        index_from_digits,
        prod,
        qiskit_choi,
    )


DistanceModel = Literal["line", "ring"]
RoutingMode = Literal["collision_erasure", "occupancy_preserving"]
RoutingAssignment = tuple[int, ...]


def _as_probability_vector(value: Sequence[float] | float | None, N: int, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(int(N), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(int(N), float(arr), dtype=float)
    arr = arr.reshape(-1)
    if arr.shape != (int(N),):
        raise ValueError(f"{name} must be a scalar or have shape ({int(N)},).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite entries.")
    if np.any(arr < -_ATOL) or np.any(arr > 1.0 + _ATOL):
        raise ValueError(f"{name} entries must be in [0, 1].")
    return np.clip(arr, 0.0, 1.0)


def _coalesce_alias(
    preferred: Any,
    legacy: Any,
    *,
    preferred_name: str,
    legacy_name: str,
) -> Any:
    if preferred is not None and legacy is not None:
        raise ValueError(f"Provide only one of {preferred_name} or {legacy_name}.")
    return preferred if preferred is not None else legacy


def crosstalk_matrix_from_eta(
    eta_vec: Sequence[float] | float,
    *,
    N: int | None = None,
    decay: float = 1.0,
    distance_model: DistanceModel = "line",
    offdiag_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build a column-stochastic routing matrix.

    ``C[j, i]`` is the probability that the carrier launched on rail ``i`` is
    routed to receiver port ``j`` before receiver-side erasure is applied.
    ``eta_vec[i]`` is the total leakage probability away from the intended rail.
    """
    arr = np.asarray(eta_vec, dtype=float)
    if N is None:
        if arr.ndim == 0:
            raise ValueError("N is required when eta_vec is a scalar.")
        N = int(arr.reshape(-1).size)
    N = int(N)
    if N <= 0:
        raise ValueError("N must be positive.")
    decay = float(decay)
    if not (0.0 <= decay <= 1.0):
        raise ValueError("decay must be in [0, 1].")
    if distance_model not in {"line", "ring"}:
        raise ValueError("distance_model must be 'line' or 'ring'.")
    eta = _as_probability_vector(eta_vec, N, "eta_vec")
    if N == 1:
        if eta[0] > _ATOL:
            raise ValueError("N=1 has no off-diagonal crosstalk ports.")
        return np.ones((1, 1), dtype=float)

    C = np.zeros((N, N), dtype=float)
    if offdiag_weights is None:
        for src, eta_i in enumerate(eta):
            idx = np.arange(N)
            distances = np.abs(idx - src)
            if distance_model == "ring":
                distances = np.minimum(distances, N - distances)
            weights = np.zeros(N, dtype=float)
            mask = distances > 0
            weights[mask] = decay ** (distances[mask] - 1)
            total = float(np.sum(weights))
            C[:, src] = eta_i * weights / total
            C[src, src] = 1.0 - eta_i
        return C

    weights = np.asarray(offdiag_weights, dtype=float)
    if weights.shape != (N, N):
        raise ValueError(f"offdiag_weights must have shape ({N}, {N}).")
    if np.any(weights < -_ATOL):
        raise ValueError("offdiag_weights must be nonnegative.")
    for src, eta_i in enumerate(eta):
        C[src, src] = 1.0 - eta_i
        w = np.array(weights[:, src], copy=True)
        w[src] = 0.0
        total = float(np.sum(w))
        if eta_i > _ATOL and total <= _ATOL:
            raise ValueError("offdiag_weights column has no positive off-diagonal entries.")
        if total > _ATOL:
            C[:, src] += eta_i * w / total
    return C


def validate_routing_matrix(C: np.ndarray, *, allow_loss: bool = True, atol: float = 1e-9) -> np.ndarray:
    arr = np.asarray(C, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("C must be a square matrix.")
    if np.any(arr < -atol):
        raise ValueError("C must be nonnegative.")
    col_sums = np.sum(arr, axis=0)
    if allow_loss:
        if np.any(col_sums > 1.0 + atol):
            raise ValueError("C columns must sum to at most 1 when allow_loss=True.")
    elif not np.allclose(col_sums, np.ones(arr.shape[1]), atol=atol):
        raise ValueError("C columns must sum to 1.")
    return np.clip(arr, 0.0, None)


def _validate_joint_routing(
    joint_routing: Mapping[Sequence[int], float],
    *,
    N: int,
    atol: float = 1e-9,
) -> dict[RoutingAssignment, float]:
    rows: dict[RoutingAssignment, float] = {}
    for raw_assignment, raw_probability in joint_routing.items():
        assignment = tuple(int(item) for item in raw_assignment)
        if len(assignment) != int(N):
            raise ValueError(f"Each joint-routing assignment must have length {int(N)}.")
        if any(destination < -1 or destination >= int(N) for destination in assignment):
            raise ValueError("Routing destinations must be -1 (loss) or an RX index in [0, N).")
        probability = float(raw_probability)
        if not np.isfinite(probability) or probability < -atol:
            raise ValueError("Joint-routing probabilities must be finite and nonnegative.")
        if probability > atol:
            rows[assignment] = rows.get(assignment, 0.0) + probability

    total = float(sum(rows.values()))
    if total <= atol:
        raise ValueError("joint_routing must contain positive total probability.")
    if abs(total - 1.0) > atol:
        raise ValueError("joint_routing probabilities must sum to 1.")
    return {assignment: probability / total for assignment, probability in rows.items()}


def _routing_marginal_from_joint(
    joint_routing: Mapping[RoutingAssignment, float],
    *,
    N: int,
) -> np.ndarray:
    C = np.zeros((int(N), int(N)), dtype=float)
    for assignment, probability in joint_routing.items():
        for src, destination in enumerate(assignment):
            if destination >= 0:
                C[int(destination), src] += float(probability)
    return C


def swap_crosstalk_kernel(
    N: int,
    *,
    delta: float = 1.0,
    distance_model: DistanceModel = "ring",
) -> np.ndarray:
    """
    Pairwise spatial coupling kernel for the permutation crosstalk model.

    ``K[j, i]`` is proportional to ``exp(-delta * d(i, j))`` and each source
    column sums to one. The default ring distance follows the swap/permutation
    model in the manuscript definition.
    """
    N = int(N)
    if N <= 0:
        raise ValueError("N must be positive.")
    delta = float(delta)
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError("delta must be finite and nonnegative.")
    if distance_model not in {"line", "ring"}:
        raise ValueError("distance_model must be 'line' or 'ring'.")

    K = np.zeros((N, N), dtype=float)
    idx = np.arange(N)
    for src in range(N):
        distances = np.abs(idx - src)
        if distance_model == "ring":
            distances = np.minimum(distances, N - distances)
        weights = np.exp(-delta * distances.astype(float))
        total = float(np.sum(weights))
        if total <= _ATOL:
            raise ValueError("swap crosstalk kernel has zero normalization.")
        K[:, src] = weights / total
    return K


def swap_crosstalk_joint_routing(
    N: int,
    *,
    eta: float | None = None,
    gamma: float | None = None,
    delta: float = 1.0,
    distance_model: DistanceModel = "ring",
) -> dict[RoutingAssignment, float]:
    """
    Correlated permutation routing law for swap-based crosstalk.

    The returned distribution represents
    ``(1 - eta) I + eta * sum_pi c_pi U_pi (.) U_pi^dagger`` using the
    existing ``joint_routing`` API. Each key maps source rail ``i`` to
    destination rail ``assignment[i]``.
    """
    N = int(N)
    if N <= 0:
        raise ValueError("N must be positive.")
    eta_value = _coalesce_alias(eta, gamma, preferred_name="eta", legacy_name="gamma")
    if eta_value is None:
        raise ValueError("eta is required.")
    eta_value = float(eta_value)
    if not np.isfinite(eta_value) or eta_value < -_ATOL or eta_value > 1.0 + _ATOL:
        raise ValueError("eta must be in [0, 1].")
    eta_value = float(np.clip(eta_value, 0.0, 1.0))

    identity = tuple(range(N))
    if N == 1 or eta_value <= _ATOL:
        return {identity: 1.0}

    kernel = swap_crosstalk_kernel(N, delta=delta, distance_model=distance_model)
    unnormalized: dict[RoutingAssignment, float] = {}
    total = 0.0
    for assignment in permutations(range(N)):
        weight = 1.0
        for src, destination in enumerate(assignment):
            weight *= float(kernel[int(destination), src])
        if weight > _ATOL:
            assignment_tuple = tuple(int(destination) for destination in assignment)
            unnormalized[assignment_tuple] = weight
            total += weight

    if total <= _ATOL:
        raise ValueError("swap crosstalk permutation weights have zero normalization.")

    rows: dict[RoutingAssignment, float] = {}
    if eta_value < 1.0 - _ATOL:
        rows[identity] = 1.0 - eta_value
    for assignment, weight in unnormalized.items():
        probability = eta_value * weight / total
        rows[assignment] = rows.get(assignment, 0.0) + probability

    norm = float(sum(rows.values()))
    return {
        assignment: probability / norm
        for assignment, probability in rows.items()
        if probability > _ATOL
    }


def swap_crosstalk_matrix(
    N: int,
    *,
    eta: float | None = None,
    gamma: float | None = None,
    delta: float = 1.0,
    distance_model: DistanceModel = "ring",
) -> np.ndarray:
    """One-carrier marginal routing matrix induced by swap crosstalk."""
    joint = swap_crosstalk_joint_routing(
        N,
        eta=eta,
        gamma=gamma,
        delta=delta,
        distance_model=distance_model,
    )
    return _routing_marginal_from_joint(joint, N=int(N))


def flagged_depolarizing_kraus(
    lambda_value: float | None = None,
    *,
    lam: float | None = None,
) -> list[np.ndarray]:
    lambda_value = _coalesce_alias(lambda_value, lam, preferred_name="lambda_value", legacy_name="lam")
    if lambda_value is None:
        raise ValueError("lambda_value is required.")
    lambda_value = float(np.clip(lambda_value, 0.0, 1.0))
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def embed(block: np.ndarray) -> np.ndarray:
        out = np.zeros((3, 3), dtype=complex)
        out[:2, :2] = block
        return out

    K0 = embed(np.sqrt(1.0 - lambda_value) * I2)
    K0[2, 2] = 1.0
    return [
        K0,
        embed(np.sqrt(lambda_value / 3.0) * X),
        embed(np.sqrt(lambda_value / 3.0) * Y),
        embed(np.sqrt(lambda_value / 3.0) * Z),
    ]


def flagged_erasure_kraus(
    epsilon: float | None = None,
    *,
    mu: float | None = None,
) -> list[np.ndarray]:
    epsilon = _coalesce_alias(epsilon, mu, preferred_name="epsilon", legacy_name="mu")
    if epsilon is None:
        raise ValueError("epsilon is required.")
    epsilon = float(np.clip(epsilon, 0.0, 1.0))
    K_keep = np.diag([np.sqrt(1.0 - epsilon), np.sqrt(1.0 - epsilon), 1.0]).astype(complex)
    K0 = np.zeros((3, 3), dtype=complex)
    K1 = np.zeros((3, 3), dtype=complex)
    K0[2, 0] = np.sqrt(epsilon)
    K1[2, 1] = np.sqrt(epsilon)
    return [K_keep, K0, K1]


def _located_depolarizing_kraus(lambda_vec: Sequence[float]) -> list[np.ndarray]:
    """Depolarization conditioned on the RX-location label of one carrier register."""
    lambda_arr = np.asarray(lambda_vec, dtype=float).reshape(-1)
    N = int(lambda_arr.size)
    local_dim = 1 + 2 * N
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    K0 = np.zeros((local_dim, local_dim), dtype=complex)
    K0[0, 0] = 1.0
    for rx, lambda_value in enumerate(lambda_arr):
        start = 1 + 2 * rx
        K0[start : start + 2, start : start + 2] = np.sqrt(1.0 - lambda_value) * np.eye(2)

    operators = [K0]
    for rx, lambda_value in enumerate(lambda_arr):
        start = 1 + 2 * rx
        for pauli in (X, Y, Z):
            K = np.zeros((local_dim, local_dim), dtype=complex)
            K[start : start + 2, start : start + 2] = np.sqrt(lambda_value / 3.0) * pauli
            operators.append(K)
    return operators


def _located_erasure_kraus(epsilon_vec: Sequence[float]) -> list[np.ndarray]:
    """Receiver erasure conditioned on the RX-location label of one carrier register."""
    epsilon_arr = np.asarray(epsilon_vec, dtype=float).reshape(-1)
    N = int(epsilon_arr.size)
    local_dim = 1 + 2 * N

    K_keep = np.zeros((local_dim, local_dim), dtype=complex)
    K_keep[0, 0] = 1.0
    for rx, epsilon in enumerate(epsilon_arr):
        start = 1 + 2 * rx
        K_keep[start : start + 2, start : start + 2] = np.sqrt(1.0 - epsilon) * np.eye(2)

    operators = [K_keep]
    for rx, epsilon in enumerate(epsilon_arr):
        start = 1 + 2 * rx
        for bit in (0, 1):
            K = np.zeros((local_dim, local_dim), dtype=complex)
            K[0, start + bit] = np.sqrt(epsilon)
            operators.append(K)
    return operators


@dataclass(frozen=True)
class ChannelOutput:
    density: np.ndarray
    dims: tuple[int, ...]


class QuMIMOQERChannel:
    """
    Register QuMIMO channel for DV free-space optical links.

    Two routing models are available.

    ``collision_erasure`` (legacy):
        The output is one qutrit per RX rail. Empty and collided ports are
        represented by local erasure level ``|2>``.

    ``occupancy_preserving`` (recommended for joint recovery):
        The output is one register per launched carrier. Local level ``0`` is
        loss/erasure and level ``1 + 2*j + b`` means that the carrier arrived
        at RX port ``j`` with logical qubit value ``b``. Multiple carriers may
        therefore carry the same RX-location label without being discarded.
        A global receiver acting on all output registers can exploit their
        multipartite correlations and collision occupancy pattern.

    The occupancy-preserving model treats the carriers as distinguishable or
    receiver-resolved. It preserves quantum correlations between surviving
    carriers but does not model coherent bosonic/Hong--Ou--Mandel interference.

    If ``allow_vacuum_input=True``, each TX rail is a qutrit with local level
    ``|2>`` representing no launched carrier. This allows direct transmission
    and active-rail subsets without an external vacuum-input adapter.
    """

    def __init__(
        self,
        N: int,
        *,
        C: np.ndarray | None = None,
        eta_vec: Sequence[float] | float | None = None,
        decay: float = 1.0,
        distance_model: DistanceModel = "line",
        lambda_vec: Sequence[float] | float | None = None,
        epsilon_vec: Sequence[float] | float | None = None,
        depol_vec: Sequence[float] | float | None = None,
        erasure_vec: Sequence[float] | float | None = None,
        allow_routing_loss: bool = True,
        routing_mode: RoutingMode = "collision_erasure",
        joint_routing: Mapping[Sequence[int], float] | None = None,
        allow_vacuum_input: bool = False,
        max_choi_dim: int = 4096,
        max_dense_bytes: int = 2_000_000_000,
        name: str = "qumimo_qer_channel",
    ) -> None:
        self.N = int(N)
        if self.N <= 0:
            raise ValueError("N must be positive.")
        if routing_mode not in {"collision_erasure", "occupancy_preserving"}:
            raise ValueError("routing_mode must be 'collision_erasure' or 'occupancy_preserving'.")
        self.routing_mode: RoutingMode = routing_mode
        self.allow_vacuum_input = bool(allow_vacuum_input)
        self.vacuum_level = 2 if self.allow_vacuum_input else None

        if C is not None and eta_vec is not None:
            raise ValueError("Provide either C or eta_vec, not both.")
        lambda_input = _coalesce_alias(
            lambda_vec,
            depol_vec,
            preferred_name="lambda_vec",
            legacy_name="depol_vec",
        )
        epsilon_input = _coalesce_alias(
            epsilon_vec,
            erasure_vec,
            preferred_name="epsilon_vec",
            legacy_name="erasure_vec",
        )

        self._joint_routing: dict[RoutingAssignment, float] | None = None
        if joint_routing is not None:
            self._joint_routing = _validate_joint_routing(joint_routing, N=self.N)
            joint_C = _routing_marginal_from_joint(self._joint_routing, N=self.N)
            if C is None and eta_vec is None:
                C = joint_C
            elif C is not None:
                checked_C = validate_routing_matrix(C, allow_loss=allow_routing_loss)
                if not np.allclose(checked_C, joint_C, atol=1e-9):
                    raise ValueError("C is inconsistent with the marginals of joint_routing.")
                C = checked_C
            else:
                eta_C = crosstalk_matrix_from_eta(
                    eta_vec,
                    N=self.N,
                    decay=decay,
                    distance_model=distance_model,
                )
                if not np.allclose(eta_C, joint_C, atol=1e-9):
                    raise ValueError("eta_vec is inconsistent with the marginals of joint_routing.")
                C = eta_C

        if C is None:
            if eta_vec is None:
                C = np.eye(self.N, dtype=float)
            else:
                C = crosstalk_matrix_from_eta(
                    eta_vec,
                    N=self.N,
                    decay=decay,
                    distance_model=distance_model,
                )

        self.C = validate_routing_matrix(C, allow_loss=allow_routing_loss)
        self.lambda_vec = _as_probability_vector(lambda_input, self.N, "lambda_vec")
        self.epsilon_vec = _as_probability_vector(epsilon_input, self.N, "epsilon_vec")
        self.depol_vec = self.lambda_vec
        self.erasure_vec = self.epsilon_vec
        self.name = str(name)
        self.max_choi_dim = int(max_choi_dim)
        self.max_dense_bytes = int(max_dense_bytes)
        if self.max_choi_dim <= 0 or self.max_dense_bytes <= 0:
            raise ValueError("max_choi_dim and max_dense_bytes must be positive.")

        self.input_dims = tuple([3 if self.allow_vacuum_input else 2] * self.N)
        self.input_dim = prod(self.input_dims)
        if self.routing_mode == "collision_erasure":
            self.output_dims = tuple([3] * self.N)
        else:
            self.output_dims = tuple([1 + 2 * self.N] * self.N)
        self.output_dim = prod(self.output_dims)

        self._routing_cache: dict[tuple[bool, ...], list[tuple[RoutingAssignment, float]]] = {}
        self._choi_cache: np.ndarray | None = None

    @classmethod
    def from_eta(
        cls,
        eta_vec: Sequence[float] | float,
        *,
        N: int | None = None,
        decay: float = 1.0,
        distance_model: DistanceModel = "line",
        lambda_vec: Sequence[float] | float | None = None,
        epsilon_vec: Sequence[float] | float | None = None,
        depol_vec: Sequence[float] | float | None = None,
        erasure_vec: Sequence[float] | float | None = None,
        routing_mode: RoutingMode = "collision_erasure",
        **kwargs: Any,
    ) -> "QuMIMOQERChannel":
        if N is None:
            arr = np.asarray(eta_vec)
            if arr.ndim == 0:
                raise ValueError("N is required when eta_vec is scalar.")
            N = int(arr.reshape(-1).size)
        C = crosstalk_matrix_from_eta(
            eta_vec,
            N=int(N),
            decay=decay,
            distance_model=distance_model,
        )
        return cls(
            N=int(N),
            C=C,
            lambda_vec=lambda_vec,
            epsilon_vec=epsilon_vec,
            depol_vec=depol_vec,
            erasure_vec=erasure_vec,
            routing_mode=routing_mode,
            **kwargs,
        )

    @classmethod
    def from_swap_crosstalk(
        cls,
        N: int,
        *,
        eta: float | None = None,
        gamma: float | None = None,
        delta: float = 1.0,
        distance_model: DistanceModel = "ring",
        lambda_vec: Sequence[float] | float | None = None,
        epsilon_vec: Sequence[float] | float | None = None,
        depol_vec: Sequence[float] | float | None = None,
        erasure_vec: Sequence[float] | float | None = None,
        routing_mode: RoutingMode = "collision_erasure",
        **kwargs: Any,
    ) -> "QuMIMOQERChannel":
        joint_routing = swap_crosstalk_joint_routing(
            int(N),
            eta=eta,
            gamma=gamma,
            delta=delta,
            distance_model=distance_model,
        )
        return cls(
            N=int(N),
            joint_routing=joint_routing,
            lambda_vec=lambda_vec,
            epsilon_vec=epsilon_vec,
            depol_vec=depol_vec,
            erasure_vec=erasure_vec,
            routing_mode=routing_mode,
            **kwargs,
        )

    def _routing_assignments(
        self,
        active_mask: Sequence[bool] | None = None,
    ) -> list[tuple[RoutingAssignment, float]]:
        active = (
            tuple([True] * self.N)
            if active_mask is None
            else tuple(bool(item) for item in active_mask)
        )
        if len(active) != self.N:
            raise ValueError(f"active_mask must have length {self.N}.")
        cached = self._routing_cache.get(active)
        if cached is not None:
            return cached

        if self._joint_routing is not None:
            aggregated: dict[RoutingAssignment, float] = {}
            for full_assignment, probability in self._joint_routing.items():
                projected = tuple(
                    int(full_assignment[src]) if active[src] else -2
                    for src in range(self.N)
                )
                aggregated[projected] = aggregated.get(projected, 0.0) + float(probability)
            rows = [
                (assignment, probability)
                for assignment, probability in aggregated.items()
                if probability > _ATOL
            ]
            self._routing_cache[active] = rows
            return rows

        options: list[list[tuple[int, float]]] = []
        for src in range(self.N):
            if not active[src]:
                options.append([(-2, 1.0)])
                continue
            column = self.C[:, src]
            src_options = [(out, float(prob)) for out, prob in enumerate(column) if prob > _ATOL]
            loss_prob = float(max(0.0, 1.0 - np.sum(column)))
            if loss_prob > _ATOL:
                src_options.append((-1, loss_prob))
            options.append(src_options)

        rows: list[tuple[RoutingAssignment, float]] = []
        for event in product(*options):
            assignment = tuple(int(destination) for destination, _ in event)
            probability = float(np.prod([probability for _, probability in event]))
            if probability > _ATOL:
                rows.append((assignment, probability))

        self._routing_cache[active] = rows
        return rows

    def _active_mask_from_basis_pair(
        self,
        x_digits: Sequence[int],
        y_digits: Sequence[int],
    ) -> tuple[bool, ...] | None:
        if not self.allow_vacuum_input:
            return tuple([True] * self.N)
        active: list[bool] = []
        for x_digit, y_digit in zip(x_digits, y_digits):
            x_vacuum = int(x_digit) == int(self.vacuum_level)
            y_vacuum = int(y_digit) == int(self.vacuum_level)
            if x_vacuum != y_vacuum:
                return None
            active.append(not x_vacuum)
        return tuple(active)

    def _routing_terms(
        self,
        x_digits: Sequence[int],
        y_digits: Sequence[int],
    ) -> list[tuple[int, int, float]]:
        """Linear routing terms ``(out_row, out_col, weight)`` for input pair ``(x, y)``.

        ``_apply_routing`` *scatters* ``rho[x, y]`` into ``out[ox, oy]`` with these
        weights; ``_apply_routing_adjoint`` *gathers* ``M[ox, oy]`` back with the
        same weights.  Single source of truth so forward and adjoint cannot drift.
        """
        active_mask = self._active_mask_from_basis_pair(x_digits, y_digits)
        if active_mask is None:
            return []
        terms: list[tuple[int, int, float]] = []
        for assignment, probability in self._routing_assignments(active_mask):
            if self.routing_mode == "collision_erasure":
                inputs_by_output: dict[int, list[int]] = {out_port: [] for out_port in range(self.N)}
                lost_inputs = {src for src, destination in enumerate(assignment) if destination == -1}
                for src, destination in enumerate(assignment):
                    if destination >= 0:
                        inputs_by_output[destination].append(src)

                singleton_output_to_input: dict[int, int] = {}
                for out_port, sources in inputs_by_output.items():
                    if len(sources) == 1:
                        singleton_output_to_input[out_port] = sources[0]
                    elif len(sources) > 1:
                        lost_inputs.update(sources)

                if lost_inputs and any(x_digits[src] != y_digits[src] for src in lost_inputs):
                    continue

                out_x = [2] * self.N
                out_y = [2] * self.N
                for out_port, src in singleton_output_to_input.items():
                    out_x[out_port] = x_digits[src]
                    out_y[out_port] = y_digits[src]
            else:
                directly_lost = tuple(src for src, destination in enumerate(assignment) if destination == -1)
                if directly_lost and any(x_digits[src] != y_digits[src] for src in directly_lost):
                    continue

                out_x = [0] * self.N
                out_y = [0] * self.N
                for src, destination in enumerate(assignment):
                    if destination >= 0:
                        out_x[src] = 1 + 2 * destination + x_digits[src]
                        out_y[src] = 1 + 2 * destination + y_digits[src]

            ox = index_from_digits(out_x, self.output_dims)
            oy = index_from_digits(out_y, self.output_dims)
            terms.append((ox, oy, probability))
        return terms

    def _input_digit_table(self) -> list[tuple[int, ...]]:
        return [digits_from_index(index, self.input_dims) for index in range(self.input_dim)]

    def _apply_routing(self, rho: np.ndarray) -> np.ndarray:
        rho_arr = np.asarray(rho, dtype=complex)
        if rho_arr.shape != (self.input_dim, self.input_dim):
            raise ValueError(f"rho must have shape {(self.input_dim, self.input_dim)}.")

        out = np.zeros((self.output_dim, self.output_dim), dtype=complex)
        in_digits = self._input_digit_table()
        for x in range(self.input_dim):
            for y in range(self.input_dim):
                value = rho_arr[x, y]
                if abs(value) <= _ATOL:
                    continue
                for ox, oy, probability in self._routing_terms(in_digits[x], in_digits[y]):
                    out[ox, oy] += probability * value
        return out

    def _apply_routing_adjoint(self, M: np.ndarray) -> np.ndarray:
        M_arr = np.asarray(M, dtype=complex)
        if M_arr.shape != (self.output_dim, self.output_dim):
            raise ValueError(f"M must have shape {(self.output_dim, self.output_dim)}.")

        out = np.zeros((self.input_dim, self.input_dim), dtype=complex)
        in_digits = self._input_digit_table()
        for x in range(self.input_dim):
            for y in range(self.input_dim):
                acc = 0.0 + 0.0j
                for ox, oy, probability in self._routing_terms(in_digits[x], in_digits[y]):
                    acc += probability * M_arr[ox, oy]
                if acc != 0.0:
                    out[x, y] = acc
        return out

    def apply_to_density(self, rho: np.ndarray) -> np.ndarray:
        out = self._apply_routing(rho)
        if self.routing_mode == "collision_erasure":
            for rail, lambda_value in enumerate(self.lambda_vec):
                if lambda_value > _ATOL:
                    out = apply_local_channel(
                        out,
                        flagged_depolarizing_kraus(float(lambda_value)),
                        subsystem=rail,
                        dims=self.output_dims,
                    )
            for rail, epsilon in enumerate(self.epsilon_vec):
                if epsilon > _ATOL:
                    out = apply_local_channel(
                        out,
                        flagged_erasure_kraus(float(epsilon)),
                        subsystem=rail,
                        dims=self.output_dims,
                    )
            return out

        if np.any(self.lambda_vec > _ATOL):
            depol_kraus = _located_depolarizing_kraus(self.lambda_vec)
            for carrier in range(self.N):
                out = apply_local_channel(
                    out,
                    depol_kraus,
                    subsystem=carrier,
                    dims=self.output_dims,
                )
        if np.any(self.epsilon_vec > _ATOL):
            erasure_kraus = _located_erasure_kraus(self.epsilon_vec)
            for carrier in range(self.N):
                out = apply_local_channel(
                    out,
                    erasure_kraus,
                    subsystem=carrier,
                    dims=self.output_dims,
                )
        return out

    def output_state(self, state: Any) -> ChannelOutput:
        rho = as_density(state, self.input_dim)
        out = self.apply_to_density(rho)
        return ChannelOutput(density=hermitize(out), dims=self.output_dims)

    apply = apply_to_density

    def apply_adjoint(self, M: np.ndarray) -> np.ndarray:
        """Adjoint (dual) channel ``N^dagger``: ``C^{d_out x d_out} -> C^{d_in x d_in}``.

        Defined by ``Tr[N(rho) M] = Tr[rho N^dagger(M)]``.  Computed matrix-free by
        composing the per-rail Kraus adjoints in reverse stage order, then the
        routing adjoint -- it never forms the dense ``(d_in d_out) x (d_in d_out)``
        channel Choi.  This lets the encoder objective be built in
        ``O(N d_out^2)`` instead of ``O((d_in d_out)^2)`` memory/time; see
        ``seesaw_optimization._encoder_objective_coefficients``.
        """
        out = np.asarray(M, dtype=complex)
        if out.shape != (self.output_dim, self.output_dim):
            raise ValueError(f"M must have shape {(self.output_dim, self.output_dim)}.")

        # Forward is  N = (erasure) . (depol) . (routing);  adjoint reverses the
        # stage order and uses the adjoint Kraus of each local channel.
        if self.routing_mode == "collision_erasure":
            for rail, epsilon in enumerate(self.epsilon_vec):
                if epsilon > _ATOL:
                    out = apply_local_channel(
                        out,
                        [K.conj().T for K in flagged_erasure_kraus(float(epsilon))],
                        subsystem=rail,
                        dims=self.output_dims,
                    )
            for rail, lambda_value in enumerate(self.lambda_vec):
                if lambda_value > _ATOL:
                    out = apply_local_channel(
                        out,
                        [K.conj().T for K in flagged_depolarizing_kraus(float(lambda_value))],
                        subsystem=rail,
                        dims=self.output_dims,
                    )
        else:
            if np.any(self.epsilon_vec > _ATOL):
                erasure_kraus = _located_erasure_kraus(self.epsilon_vec)
                for carrier in range(self.N):
                    out = apply_local_channel(
                        out,
                        [K.conj().T for K in erasure_kraus],
                        subsystem=carrier,
                        dims=self.output_dims,
                    )
            if np.any(self.lambda_vec > _ATOL):
                depol_kraus = _located_depolarizing_kraus(self.lambda_vec)
                for carrier in range(self.N):
                    out = apply_local_channel(
                        out,
                        [K.conj().T for K in depol_kraus],
                        subsystem=carrier,
                        dims=self.output_dims,
                    )
        return self._apply_routing_adjoint(out)

    def _guard_choi(self) -> None:
        matrix_dim = self.input_dim * self.output_dim
        entries = matrix_dim * matrix_dim
        bytes_needed = entries * np.dtype(np.complex128).itemsize
        if matrix_dim > self.max_choi_dim or bytes_needed > self.max_dense_bytes:
            raise ValueError(
                "Requested dense channel Choi matrix is too large. Reduce N, use "
                "routing_mode='collision_erasure', or explicitly increase "
                "max_choi_dim/max_dense_bytes."
            )

    def choi_matrix(self, copy: bool = True) -> np.ndarray:
        if self._choi_cache is None:
            self._guard_choi()
            self._choi_cache = choi_from_action(
                self.apply_to_density,
                input_dim=self.input_dim,
                output_dim=self.output_dim,
            )
        return np.array(self._choi_cache) if copy else self._choi_cache

    def qiskit_choi(self) -> Any:
        return qiskit_choi(self.choi_matrix(), input_dims=self.input_dims, output_dims=self.output_dims)

    def check_cptp(self, *, atol: float = 1e-7) -> dict[str, Any]:
        return check_choi_cptp(
            self.choi_matrix(),
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            atol=atol,
        )

    def collision_probability(self) -> float:
        """Probability that at least two launched carriers are routed to one RX port."""
        total = 0.0
        for assignment, probability in self._routing_assignments(tuple([True] * self.N)):
            arrivals = [destination for destination in assignment if destination >= 0]
            if len(arrivals) != len(set(arrivals)):
                total += probability
        return float(np.clip(total, 0.0, 1.0))

    def receiver_survival_vector(self) -> np.ndarray:
        """
        Per-port probability that at least one usable carrier remains after routing
        and receiver-side erasure.

        In legacy mode, collided carriers have already been discarded. In
        occupancy-preserving mode, all carriers arriving at the same port are
        retained and the event is counted as usable when at least one survives.
        """
        values = np.zeros(self.N, dtype=float)
        for assignment, probability in self._routing_assignments(tuple([True] * self.N)):
            for rx in range(self.N):
                arrivals = sum(destination == rx for destination in assignment)
                if arrivals == 0:
                    continue
                if self.routing_mode == "collision_erasure" and arrivals != 1:
                    continue
                survival_given_event = 1.0 - float(self.epsilon_vec[rx]) ** arrivals
                values[rx] += probability * survival_given_event
        return np.clip(values, 0.0, 1.0)


def rail_mask_kraus(
    N: int,
    *,
    keep_rails: int | Sequence[int],
    local_dim: int = 3,
    erasure_symbol: int = 2,
) -> list[np.ndarray]:
    N = int(N)
    dims = tuple([int(local_dim)] * N)
    dim = prod(dims)
    keep = (int(keep_rails),) if isinstance(keep_rails, int) else tuple(int(k) for k in keep_rails)
    if len(set(keep)) != len(keep):
        raise ValueError("keep_rails must not contain duplicates.")
    if any(k < 0 or k >= N for k in keep):
        raise ValueError("keep_rails contains an out-of-range rail.")
    discard = tuple(idx for idx in range(N) if idx not in keep)
    if not discard:
        return [np.eye(dim, dtype=complex)]

    kraus_ops: list[np.ndarray] = []
    for discarded_digits in product(range(local_dim), repeat=len(discard)):
        K = np.zeros((dim, dim), dtype=complex)
        fixed = dict(zip(discard, discarded_digits))
        for col in range(dim):
            digits = list(digits_from_index(col, dims))
            if any(digits[rail] != fixed[rail] for rail in discard):
                continue
            out_digits = list(digits)
            for rail in discard:
                out_digits[rail] = int(erasure_symbol)
            row = index_from_digits(out_digits, dims)
            K[row, col] = 1.0
        kraus_ops.append(K)
    return kraus_ops


def rail_mask_choi(
    N: int,
    *,
    keep_rails: int | Sequence[int],
    local_dim: int = 3,
    erasure_symbol: int = 2,
) -> np.ndarray:
    dim = int(local_dim) ** int(N)
    return choi_from_kraus(
        rail_mask_kraus(
            N,
            keep_rails=keep_rails,
            local_dim=local_dim,
            erasure_symbol=erasure_symbol,
        ),
        input_dim=dim,
        output_dim=dim,
    )
