from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qumimo_diversity.demo import run_demo_records, write_demo_results
from qumimo_diversity.experiment_parameters import generate_stochastic_parameters


def _output_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a small stochastic-depolarization QuMIMO demo.")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--total-z", type=float, default=1.2)
    parser.add_argument("--eta", nargs="+", type=float, default=[0.8])
    parser.add_argument("--success-probability", nargs="+", type=float, default=[0.8])
    parser.add_argument("--fluctuation-mu", nargs="+", type=float, default=[0.25, 1.0])
    parser.add_argument("--num-mean-vectors", type=int, default=2)
    parser.add_argument("--num-stochastic-samples", type=int, default=3)
    parser.add_argument("--symmetry", choices=["asymmetric", "symmetric"], default="asymmetric")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--recovery", choices=["first-rail", "optimized"], default="first-rail")
    parser.add_argument("--solver", default="SCS")
    parser.add_argument("--min-conditional-bell-fidelity", type=float, default=None)
    parser.add_argument("--output", default="results/demo_stochastic.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = generate_stochastic_parameters(
        N=args.n,
        total_z=args.total_z,
        eta_values=args.eta,
        success_probability_values=args.success_probability,
        fluctuation_mu_values=args.fluctuation_mu,
        num_mean_vectors=args.num_mean_vectors,
        num_stochastic_samples=args.num_stochastic_samples,
        preset="demo-stochastic",
        experiment="stochastic-depolarization-demo",
        figure="demo-stochastic",
        channel_symmetry=args.symmetry,
        seed=args.seed,
    )
    results = run_demo_records(
        records,
        recovery=args.recovery,
        solver=args.solver,
        min_conditional_bell_fidelity=args.min_conditional_bell_fidelity,
    )
    output = write_demo_results(results, _output_path(args.output))
    print(f"wrote {len(results)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
