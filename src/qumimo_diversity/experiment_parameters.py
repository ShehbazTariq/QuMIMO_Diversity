from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

NoiseRegime = Literal["fixed_z", "scaling_z", "stochastic_depolarization"]
ChannelSymmetry = Literal["asymmetric", "symmetric"]

DEFAULT_DELTA = 1.0
DEFAULT_ROUTING_MODE = "collision_erasure"
DEFAULT_DISTANCE_MODEL = "ring"
PAPER_MEAN_VECTOR_COUNT = 50
PAPER_STOCHASTIC_SAMPLE_COUNT = 50
DEMO_MEAN_VECTOR_COUNT = 4
DEMO_STOCHASTIC_SAMPLE_COUNT = 3


@dataclass(frozen=True)
class ExperimentParameters:
    """One channel/noise realization used by the QuMIMO diversity experiments."""

    preset: str
    experiment: str
    regime: NoiseRegime
    channel_symmetry: ChannelSymmetry
    N: int
    M: int
    eta: float
    delta: float
    lambda_vec: tuple[float, ...]
    mean_lambda_vec: tuple[float, ...]
    Z: float
    figure: str | None = None
    lambda_x: float | None = None
    success_probability: float | None = None
    fluctuation_mu: float | None = None
    mean_index: int = 0
    stochastic_index: int | None = None
    routing_mode: str = DEFAULT_ROUTING_MODE
    distance_model: str = DEFAULT_DISTANCE_MODEL
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.N <= 0:
            raise ValueError("N must be positive.")
        if self.M <= 0 or self.M > self.N:
            raise ValueError("M must satisfy 1 <= M <= N.")
        if not (0.0 <= float(self.eta) <= 1.0):
            raise ValueError("eta must be in [0, 1].")
        if float(self.delta) < 0.0:
            raise ValueError("delta must be nonnegative.")
        if self.success_probability is not None and not (0.0 <= self.success_probability <= 1.0):
            raise ValueError("success_probability must be in [0, 1].")
        if self.lambda_x is not None and self.lambda_x < 0.0:
            raise ValueError("lambda_x must be nonnegative.")
        if self.fluctuation_mu is not None and self.fluctuation_mu < 0.0:
            raise ValueError("fluctuation_mu must be nonnegative.")
        if self.regime not in ("fixed_z", "scaling_z", "stochastic_depolarization"):
            raise ValueError("unknown noise regime.")
        if self.channel_symmetry not in ("asymmetric", "symmetric"):
            raise ValueError("channel_symmetry must be 'asymmetric' or 'symmetric'.")

        lambda_arr = _as_probability_tuple(self.lambda_vec, self.N, "lambda_vec")
        mean_lambda_arr = _as_probability_tuple(self.mean_lambda_vec, self.N, "mean_lambda_vec")
        notes = tuple(str(item) for item in self.notes)
        object.__setattr__(self, "lambda_vec", lambda_arr)
        object.__setattr__(self, "mean_lambda_vec", mean_lambda_arr)
        object.__setattr__(self, "notes", notes)

        total = float(self.Z)
        if not (0.0 <= total <= self.N + 1e-12):
            raise ValueError("Z must be in [0, N].")
        if not np.isclose(sum(lambda_arr), total, atol=1e-10):
            raise ValueError("lambda_vec must sum to Z.")
        if not np.isclose(sum(mean_lambda_arr), total, atol=1e-10):
            raise ValueError("mean_lambda_vec must sum to Z.")
        if self.regime == "scaling_z":
            if self.lambda_x is None:
                raise ValueError("scaling_z records require lambda_x.")
            if not np.isclose(total, self.M * self.lambda_x, atol=1e-10):
                raise ValueError("scaling_z requires Z = M * lambda_x.")
        if self.regime == "stochastic_depolarization":
            if self.fluctuation_mu is None:
                raise ValueError("stochastic_depolarization records require fluctuation_mu.")
            if self.stochastic_index is None:
                raise ValueError("stochastic_depolarization records require stochastic_index.")

    @property
    def depol_vec(self) -> tuple[float, ...]:
        """Backward-compatible alias for ``lambda_vec``."""

        return self.lambda_vec

    @property
    def mean_depol_vec(self) -> tuple[float, ...]:
        """Backward-compatible alias for ``mean_lambda_vec``."""

        return self.mean_lambda_vec

    @property
    def total_depolarization(self) -> float:
        """Backward-compatible alias for ``Z``."""

        return float(self.Z)

    def channel_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``QuMIMOQERChannel.from_swap_crosstalk``."""

        return {
            "N": int(self.N),
            "eta": float(self.eta),
            "delta": float(self.delta),
            "distance_model": self.distance_model,
            "lambda_vec": list(self.lambda_vec),
            "routing_mode": self.routing_mode,
        }

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-serializable representation using paper-aligned notation."""

        return {
            "preset": self.preset,
            "experiment": self.experiment,
            "figure": self.figure,
            "regime": self.regime,
            "channel_symmetry": self.channel_symmetry,
            "N": self.N,
            "M": self.M,
            "eta": self.eta,
            "delta": self.delta,
            "lambda_vec": list(self.lambda_vec),
            "mean_lambda_vec": list(self.mean_lambda_vec),
            "Z": self.Z,
            "lambda_x": self.lambda_x,
            "success_probability": self.success_probability,
            "fluctuation_mu": self.fluctuation_mu,
            "mean_index": self.mean_index,
            "stochastic_index": self.stochastic_index,
            "routing_mode": self.routing_mode,
            "distance_model": self.distance_model,
            "channel_kwargs": self.channel_kwargs(),
            "notes": list(self.notes),
        }


def sample_mean_depolarization_vectors(
    N: int,
    Z: float,
    count: int,
    *,
    channel_symmetry: ChannelSymmetry = "asymmetric",
    alpha: float | Sequence[float] = 1.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    max_attempts: int = 100_000,
) -> tuple[tuple[float, ...], ...]:
    """Sample mean depolarization vectors from the capped simplex A_Z."""

    n = int(N)
    total = float(Z)
    c = int(count)
    _validate_budget(n, total)
    if c <= 0:
        raise ValueError("count must be positive.")
    if channel_symmetry == "symmetric":
        vec = tuple(float(total / n) for _ in range(n))
        return tuple(vec for _ in range(c))
    if channel_symmetry != "asymmetric":
        raise ValueError("channel_symmetry must be 'asymmetric' or 'symmetric'.")
    if total == 0.0:
        vec = tuple(0.0 for _ in range(n))
        return tuple(vec for _ in range(c))
    if np.isclose(total, float(n), atol=1e-12):
        vec = tuple(1.0 for _ in range(n))
        return tuple(vec for _ in range(c))

    rng = _coerce_rng(seed=seed, rng=rng)
    alpha_vec = np.asarray(alpha, dtype=float)
    if alpha_vec.ndim == 0:
        alpha_vec = np.full(n, float(alpha_vec))
    alpha_vec = alpha_vec.reshape(-1)
    if alpha_vec.shape != (n,) or np.any(alpha_vec <= 0.0):
        raise ValueError("alpha must be positive and scalar or length N.")

    accepted: list[tuple[float, ...]] = []
    attempts = 0
    while len(accepted) < c and attempts < max_attempts:
        remaining = c - len(accepted)
        batch_size = max(128, 4 * remaining)
        raw = rng.dirichlet(alpha_vec, size=batch_size) * total
        attempts += batch_size
        mask = np.all(raw <= 1.0 + 1e-12, axis=1)
        for row in raw[mask]:
            accepted.append(_clean_vector(row, total))
            if len(accepted) == c:
                break
    if len(accepted) < c:
        raise RuntimeError("could not sample enough depolarization vectors from the capped simplex.")
    return tuple(accepted)


def gamma_gamma_shape(fluctuation_mu: float) -> float:
    """Shape parameter c(mu) used by the paper's Gamma-Gamma perturbation model."""

    fluctuation = float(fluctuation_mu)
    if fluctuation <= 0.0:
        raise ValueError("fluctuation_mu must be positive.")
    return float((1.0 + np.sqrt(1.0 + fluctuation * fluctuation)) / (fluctuation * fluctuation))


def sample_stochastic_depolarization_vectors(
    mean_lambda_vec: Sequence[float],
    fluctuation_mu: float,
    count: int,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Apply Gamma-Gamma perturbations and project back onto A_Z."""

    mean = np.asarray(mean_lambda_vec, dtype=float).reshape(-1)
    if mean.size == 0:
        raise ValueError("mean_lambda_vec must not be empty.")
    total = float(np.sum(mean))
    _validate_budget(int(mean.size), total)
    if np.any(mean < -1e-12) or np.any(mean > 1.0 + 1e-12):
        raise ValueError("mean_lambda_vec entries must be in [0, 1].")
    c = int(count)
    if c <= 0:
        raise ValueError("count must be positive.")
    fluctuation = float(fluctuation_mu)
    if fluctuation < 0.0:
        raise ValueError("fluctuation_mu must be nonnegative.")
    if fluctuation == 0.0 or total == 0.0:
        vec = _clean_vector(mean, total)
        return tuple(vec for _ in range(c))

    rng = _coerce_rng(seed=seed, rng=rng)
    shape = gamma_gamma_shape(fluctuation)
    g1 = rng.gamma(shape=shape, scale=1.0 / shape, size=(c, mean.size))
    g2 = rng.gamma(shape=shape, scale=1.0 / shape, size=(c, mean.size))
    raw = mean.reshape(1, -1) * g1 * g2
    projected = tuple(_clean_vector(_project_capped_simplex(row, total), total) for row in raw)
    return projected


def generate_fixed_z_parameters(
    *,
    dimensions: Sequence[int],
    total_z_values: Sequence[float],
    eta_values: Sequence[float],
    num_mean_vectors: int,
    preset: str,
    experiment: str,
    figure: str | None = None,
    channel_symmetries: Sequence[ChannelSymmetry] = ("asymmetric", "symmetric"),
    delta: float = DEFAULT_DELTA,
    success_probability: float | None = None,
    seed: int | None = None,
) -> tuple[ExperimentParameters, ...]:
    """Generate records for the fixed cumulative depolarization regime."""

    rng = np.random.default_rng(seed)
    records: list[ExperimentParameters] = []
    for M in dimensions:
        N = int(M)
        for Z in total_z_values:
            for eta in eta_values:
                for symmetry in channel_symmetries:
                    means = sample_mean_depolarization_vectors(
                        N,
                        float(Z),
                        int(num_mean_vectors),
                        channel_symmetry=symmetry,
                        rng=rng,
                    )
                    for mean_index, lambda_vec in enumerate(means):
                        records.append(
                            ExperimentParameters(
                                preset=preset,
                                experiment=experiment,
                                figure=figure,
                                regime="fixed_z",
                                channel_symmetry=symmetry,
                                N=N,
                                M=N,
                                eta=float(eta),
                                delta=float(delta),
                                lambda_vec=lambda_vec,
                                mean_lambda_vec=lambda_vec,
                                Z=float(Z),
                                success_probability=success_probability,
                                mean_index=mean_index,
                            )
                        )
    return tuple(records)


def generate_scaling_z_parameters(
    *,
    dimensions: Sequence[int],
    lambda_x_values: Sequence[float],
    eta_values: Sequence[float],
    num_mean_vectors: int,
    preset: str,
    experiment: str,
    figure: str | None = None,
    channel_symmetries: Sequence[ChannelSymmetry] = ("asymmetric", "symmetric"),
    delta: float = DEFAULT_DELTA,
    success_probability: float | None = None,
    seed: int | None = None,
) -> tuple[ExperimentParameters, ...]:
    """Generate records for the scaling budget regime Z = M * Lambda_x."""

    rng = np.random.default_rng(seed)
    records: list[ExperimentParameters] = []
    for M in dimensions:
        N = int(M)
        for lambda_x in lambda_x_values:
            Z = N * float(lambda_x)
            for eta in eta_values:
                for symmetry in channel_symmetries:
                    means = sample_mean_depolarization_vectors(
                        N,
                        Z,
                        int(num_mean_vectors),
                        channel_symmetry=symmetry,
                        rng=rng,
                    )
                    for mean_index, lambda_vec in enumerate(means):
                        records.append(
                            ExperimentParameters(
                                preset=preset,
                                experiment=experiment,
                                figure=figure,
                                regime="scaling_z",
                                channel_symmetry=symmetry,
                                N=N,
                                M=N,
                                eta=float(eta),
                                delta=float(delta),
                                lambda_vec=lambda_vec,
                                mean_lambda_vec=lambda_vec,
                                Z=Z,
                                lambda_x=float(lambda_x),
                                success_probability=success_probability,
                                mean_index=mean_index,
                            )
                        )
    return tuple(records)


def generate_stochastic_parameters(
    *,
    N: int,
    total_z: float,
    eta_values: Sequence[float],
    success_probability_values: Sequence[float],
    fluctuation_mu_values: Sequence[float],
    num_mean_vectors: int,
    num_stochastic_samples: int,
    preset: str,
    experiment: str,
    figure: str | None = None,
    channel_symmetry: ChannelSymmetry = "asymmetric",
    delta: float = DEFAULT_DELTA,
    seed: int | None = None,
) -> tuple[ExperimentParameters, ...]:
    """Generate mean and instantaneous Gamma-Gamma depolarization records."""

    rng = np.random.default_rng(seed)
    means = sample_mean_depolarization_vectors(
        int(N),
        float(total_z),
        int(num_mean_vectors),
        channel_symmetry=channel_symmetry,
        rng=rng,
    )

    records: list[ExperimentParameters] = []
    for mean_index, mean in enumerate(means):
        for fluctuation_mu in fluctuation_mu_values:
            samples = sample_stochastic_depolarization_vectors(
                mean,
                float(fluctuation_mu),
                int(num_stochastic_samples),
                rng=rng,
            )
            for stochastic_index, lambda_vec in enumerate(samples):
                for eta in eta_values:
                    for success_probability in success_probability_values:
                        records.append(
                            ExperimentParameters(
                                preset=preset,
                                experiment=experiment,
                                figure=figure,
                                regime="stochastic_depolarization",
                                channel_symmetry=channel_symmetry,
                                N=int(N),
                                M=int(N),
                                eta=float(eta),
                                delta=float(delta),
                                lambda_vec=lambda_vec,
                                mean_lambda_vec=mean,
                                Z=float(total_z),
                                success_probability=float(success_probability),
                                fluctuation_mu=float(fluctuation_mu),
                                mean_index=mean_index,
                                stochastic_index=stochastic_index,
                            )
                        )
    return tuple(records)


def generate_paper_presets(*, seed: int = 2026) -> tuple[ExperimentParameters, ...]:
    """Paper-scale parameter records. This does not run the expensive SDPs."""

    records: list[ExperimentParameters] = []
    records.extend(
        generate_fixed_z_parameters(
            dimensions=(2, 3, 4, 5),
            total_z_values=(0.25, 0.5, 1.0),
            eta_values=(0.8,),
            num_mean_vectors=PAPER_MEAN_VECTOR_COUNT,
            preset="paper-fig4-fixed-z",
            experiment="fixed-z-fidelity-scaling",
            figure="Fig. 4",
            success_probability=0.8,
            seed=seed + 1,
        )
    )
    records.extend(
        generate_fixed_z_parameters(
            dimensions=(2, 3, 4),
            total_z_values=(0.5, 1.5),
            eta_values=(0.0, 0.5, 0.8),
            num_mean_vectors=PAPER_MEAN_VECTOR_COUNT,
            preset="paper-fig5-fixed-z-asymmetry-density",
            experiment="fixed-z-asymmetry-density",
            figure="Fig. 5",
            success_probability=0.8,
            seed=seed + 2,
        )
    )
    records.extend(
        generate_scaling_z_parameters(
            dimensions=(2, 3, 4, 5),
            lambda_x_values=(0.2, 0.6, 0.8),
            eta_values=(0.8,),
            num_mean_vectors=PAPER_MEAN_VECTOR_COUNT,
            preset="paper-fig6-scaling-z",
            experiment="scaling-z-fidelity-scaling",
            figure="Fig. 6",
            success_probability=0.8,
            seed=seed + 3,
        )
    )
    records.extend(
        generate_scaling_z_parameters(
            dimensions=(2, 3, 4),
            lambda_x_values=(0.2, 0.8),
            eta_values=(0.0, 0.5, 0.8),
            num_mean_vectors=PAPER_MEAN_VECTOR_COUNT,
            preset="paper-fig7-scaling-z-asymmetry-density",
            experiment="scaling-z-asymmetry-density",
            figure="Fig. 7",
            success_probability=0.8,
            seed=seed + 4,
        )
    )
    records.extend(
        generate_stochastic_parameters(
            N=3,
            total_z=1.2,
            eta_values=(0.8,),
            success_probability_values=(0.8,),
            fluctuation_mu_values=(0.25, 0.5, 0.75, 1.0),
            num_mean_vectors=PAPER_MEAN_VECTOR_COUNT,
            num_stochastic_samples=PAPER_STOCHASTIC_SAMPLE_COUNT,
            preset="paper-fig8-stochastic-operating-point",
            experiment="stochastic-depolarization-operating-point",
            figure="Fig. 8",
            seed=seed + 5,
        )
    )
    return tuple(records)


def generate_demo_presets(*, seed: int = 2026) -> tuple[ExperimentParameters, ...]:
    """Small N=2/3 presets intended for public-repository demos and tests."""

    records: list[ExperimentParameters] = []
    records.extend(
        generate_fixed_z_parameters(
            dimensions=(2, 3),
            total_z_values=(0.25, 0.5),
            eta_values=(0.0, 0.8),
            num_mean_vectors=DEMO_MEAN_VECTOR_COUNT,
            preset="demo-fixed-z",
            experiment="fixed-z-demo",
            figure="demo",
            success_probability=0.8,
            seed=seed + 1,
        )
    )
    records.extend(
        generate_scaling_z_parameters(
            dimensions=(2, 3),
            lambda_x_values=(0.2, 0.6),
            eta_values=(0.8,),
            num_mean_vectors=DEMO_MEAN_VECTOR_COUNT,
            preset="demo-scaling-z",
            experiment="scaling-z-demo",
            figure="demo",
            success_probability=0.8,
            seed=seed + 2,
        )
    )
    records.extend(
        generate_stochastic_parameters(
            N=3,
            total_z=1.2,
            eta_values=(0.8,),
            success_probability_values=(0.8,),
            fluctuation_mu_values=(0.25, 0.75),
            num_mean_vectors=DEMO_MEAN_VECTOR_COUNT,
            num_stochastic_samples=DEMO_STOCHASTIC_SAMPLE_COUNT,
            preset="demo-stochastic",
            experiment="stochastic-demo",
            figure="demo",
            seed=seed + 3,
        )
    )
    return tuple(records)


def generate_preset(name: str, *, seed: int = 2026) -> tuple[ExperimentParameters, ...]:
    """Dispatch helper for CLI and notebooks."""

    key = name.lower().replace("_", "-")
    if key == "demo":
        return generate_demo_presets(seed=seed)
    if key == "paper":
        return generate_paper_presets(seed=seed)
    if key == "paper-fixed-z":
        return tuple(
            item
            for item in generate_paper_presets(seed=seed)
            if item.regime == "fixed_z"
        )
    if key == "paper-scaling-z":
        return tuple(
            item
            for item in generate_paper_presets(seed=seed)
            if item.regime == "scaling_z"
        )
    if key == "paper-stochastic":
        return tuple(
            item
            for item in generate_paper_presets(seed=seed)
            if item.regime == "stochastic_depolarization"
        )
    raise ValueError("preset must be one of: demo, paper, paper-fixed-z, paper-scaling-z, paper-stochastic.")


def _as_probability_tuple(values: Sequence[float], N: int, name: str) -> tuple[float, ...]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.shape != (int(N),):
        raise ValueError(f"{name} must have shape ({N},).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values.")
    if np.any(arr < -1e-12) or np.any(arr > 1.0 + 1e-12):
        raise ValueError(f"{name} entries must be in [0, 1].")
    return tuple(float(x) for x in np.clip(arr, 0.0, 1.0))


def _validate_budget(N: int, Z: float) -> None:
    if int(N) <= 0:
        raise ValueError("N must be positive.")
    total = float(Z)
    if not np.isfinite(total):
        raise ValueError("Z must be finite.")
    if total < -1e-12 or total > int(N) + 1e-12:
        raise ValueError("Z must be in [0, N].")


def _coerce_rng(
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Provide either seed or rng, not both.")
    return rng if rng is not None else np.random.default_rng(seed)


def _project_capped_simplex(values: Sequence[float], Z: float) -> np.ndarray:
    values_arr = np.asarray(values, dtype=float).reshape(-1)
    total = float(Z)
    _validate_budget(int(values_arr.size), total)
    if not np.all(np.isfinite(values_arr)):
        raise ValueError("values must be finite.")
    if total == 0.0:
        return np.zeros_like(values_arr)

    lower_tau = float(np.min(values_arr - 1.0))
    upper_tau = float(np.max(values_arr))
    for _ in range(100):
        tau = 0.5 * (lower_tau + upper_tau)
        projected = np.clip(values_arr - tau, 0.0, 1.0)
        if float(np.sum(projected)) > total:
            lower_tau = tau
        else:
            upper_tau = tau
    return np.clip(values_arr - upper_tau, 0.0, 1.0)


def _clean_vector(values: Sequence[float], Z: float) -> tuple[float, ...]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    total = float(Z)
    arr = np.clip(arr, 0.0, 1.0)
    residual = total - float(np.sum(arr))
    if abs(residual) > 1e-10:
        if residual > 0:
            adjustable = np.where(arr < 1.0 - 1e-12)[0]
            for idx in adjustable:
                delta = min(residual, 1.0 - float(arr[idx]))
                arr[idx] += delta
                residual -= delta
                if abs(residual) <= 1e-10:
                    break
        else:
            adjustable = np.where(arr > 1e-12)[0]
            for idx in adjustable:
                delta = min(-residual, float(arr[idx]))
                arr[idx] -= delta
                residual += delta
                if abs(residual) <= 1e-10:
                    break
        if abs(residual) > 1e-9:
            raise ValueError("cannot clean vector to requested total.")
    return tuple(float(x) for x in arr)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate QuMIMO diversity experiment parameters.")
    parser.add_argument(
        "--preset",
        default="demo",
        choices=("demo", "paper", "paper-fixed-z", "paper-scaling-z", "paper-stochastic"),
        help="Parameter preset to emit.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for deterministic sampling.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of records to emit.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    records = list(generate_preset(args.preset, seed=args.seed))
    if args.limit is not None:
        if args.limit < 0:
            parser.error("--limit must be nonnegative.")
        records = records[: args.limit]
    payload = [record.to_json_dict() for record in records]
    text = json.dumps(payload, indent=args.indent)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
