# QuMIMO Diversity

Public reproducibility code for:

**Design and optimization of adaptive diversity schemes in quantum MIMO channels**  
Shehbaz Tariq and Symeon Chatzinotas, *npj Quantum Information* (2026).  
DOI: https://doi.org/10.1038/s41534-026-01308-w

The reference PDF is stored at `Paper/s41534-026-01308-w_reference.pdf`.

## Repository Layout

```text
src/qumimo_diversity/   Public Python package
scripts/                Small fixed-Z, scaling-Z, and stochastic demos
notebooks/              Lightweight walkthrough notebook
tests/                  Scientific and smoke tests
results/                Generated CSV outputs, ignored by Git
figures/                Generated figures, ignored by Git
data/                   Optional generated data, ignored by Git
Paper/                  Reference paper PDF
```

## Installation

Create or activate a Python environment, then install the package from this folder:

```powershell
python -m pip install -e .
```

For development tests:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

The package depends on `numpy`, `scipy`, `opt-einsum`, `cvxpy`, and `matplotlib`. The demo scripts default to a fast baseline decoder. Use `--recovery optimized` to run the SCS recovery SDP on small cases.

## Quick Demos

Fixed cumulative depolarization budget:

```powershell
python scripts\run_demo_fixed_z.py --dimensions 2 --z 0.25 0.5 --eta 0.0 0.5
```

Scaling budget, where `Z = M * lambda_x`:

```powershell
python scripts\run_demo_scaling_z.py --dimensions 2 3 --lambda-x 0.1 0.2 --eta 0.5
```

Stochastic Gamma-Gamma depolarization samples:

```powershell
python scripts\run_demo_stochastic.py --n 3 --total-z 1.2 --fluctuation-mu 0.25 1.0
```

Optional optimized recovery on one small case:

```powershell
python scripts\run_demo_fixed_z.py --dimensions 2 --z 0.25 --eta 0.0 --num-mean-vectors 1 --recovery optimized
```

Outputs are written to `results/`. The default settings are intentionally small. Paper-scale sweeps use larger dimensions, many mean depolarization vectors, and many SDP solves, so they are computationally expensive.

## Channel Model

The public channel implementation is `QuMIMOQERChannel`. It models `N` transmit and receiver rails with:

- `eta`: crosstalk strength in the swap-crosstalk routing model,
- `delta`: distance-decay exponent for crosstalk,
- `lambda_vec`: receiver-rail depolarization vector,
- `epsilon_vec`: receiver-rail erasure/loss vector.

Two noise-budget regimes are used in the paper experiments:

- fixed `Z`: `sum(lambda_vec) = Z`,
- scaling `Z`: `Z = M * lambda_x`, where `M` is the active diversity dimension.

The parameter generator exposes both demo-scale and paper-scale records:

```powershell
python src\qumimo_diversity\experiment_parameters.py --preset demo --limit 2 --indent 2
```

## Cloning Asymmetry

The universal asymmetric qubit cloner is `UniversalQubitCloner`. The cloning asymmetry vector is:

- `gamma_vec`: nonnegative cloning-asymmetry weights, normalized internally,
- `beta_vec`: analytic cloner amplitudes derived from `gamma_vec`.

For demo scripts, the default is a uniform `gamma_vec`. For custom experiments, construct the cloner directly:

```python
from qumimo_diversity import UniversalQubitCloner

cloner = UniversalQubitCloner(N=3, gamma_vec=[0.5, 0.3, 0.2])
```

## Objective

The paper reports quantum state-transfer fidelity. The implementation can compute it through an equivalent entanglement/Choi route.

Let `rho_ref_rx` be the state obtained by cloning one half of `Phi+` and sending the clones through the QuMIMO channel. Let `J` be a receiver recovery Choi matrix. The public code forms two coefficient matrices:

- `Q_bell`: weighted Bell-fidelity coefficient,
- `R_success`: heralded success-probability coefficient.

For qubit state transfer:

```text
Q_haar = (2 Q_bell + R_success) / 3
F_avg_conditional = (2 F_entanglement + 1) / 3
```

This identity is validated in `tests/test_state_transfer_equivalence.py` by comparing:

- random-state state transfer,
- the Q/R coefficient route,
- the entangled-state route.

## Paper-Scale Parameters

The paper-scale parameter records can be generated without running SDPs:

```python
from qumimo_diversity import generate_paper_presets

records = generate_paper_presets(seed=2026)
```

These records include fixed-`Z`, scaling-`Z`, stochastic depolarization, and asymmetry-density settings aligned with the paper figures. Running all paper-scale optimizations is intentionally not the default.

## Citation

```bibtex
@article{Tariq2026QuMIMODiversity,
  author  = {Tariq, Shehbaz and Chatzinotas, Symeon},
  title   = {Design and optimization of adaptive diversity schemes in quantum MIMO channels},
  journal = {npj Quantum Information},
  year    = {2026},
  doi     = {10.1038/s41534-026-01308-w},
  note    = {Article in Press}
}
```
