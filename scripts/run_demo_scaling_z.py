from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qumimo_diversity.demo import run_demo_records, write_demo_results
from qumimo_diversity.experiment_parameters import generate_scaling_z_parameters


def _output_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a small scaling-Z QuMIMO diversity demo.")
    parser.add_argument("--dimensions", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--lambda-x", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--eta", nargs="+", type=float, default=[0.5])
    parser.add_argument("--num-mean-vectors", type=int, default=2)
    parser.add_argument("--symmetry", nargs="+", choices=["asymmetric", "symmetric"], default=["asymmetric"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--recovery", choices=["first-rail", "optimized"], default="first-rail")
    parser.add_argument("--solver", default="SCS")
    parser.add_argument("--min-conditional-bell-fidelity", type=float, default=None)
    parser.add_argument("--output", default="results/demo_scaling_z.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = generate_scaling_z_parameters(
        dimensions=args.dimensions,
        lambda_x_values=args.lambda_x,
        eta_values=args.eta,
        num_mean_vectors=args.num_mean_vectors,
        preset="demo-scaling-z",
        experiment="scaling-z-demo",
        figure="demo-scaling-z",
        channel_symmetries=tuple(args.symmetry),
        success_probability=0.8,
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
