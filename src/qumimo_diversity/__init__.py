"""Public reproducibility package for the QuMIMO diversity paper."""

from .channel import (
    QuMIMOQERChannel,
    crosstalk_matrix_from_eta,
    flagged_depolarizing_kraus,
    flagged_erasure_kraus,
    swap_crosstalk_joint_routing,
    swap_crosstalk_kernel,
    swap_crosstalk_matrix,
    validate_routing_matrix,
)
from .cloner import CloneResult, UniversalQubitCloner, clone_1_to_n, clone_entangled_pair
from .demo import DemoResult, run_demo_record, run_demo_records, uniform_gamma_vec, write_demo_results
from .experiment_parameters import (
    ExperimentParameters,
    generate_demo_presets,
    generate_fixed_z_parameters,
    generate_paper_presets,
    generate_preset,
    generate_scaling_z_parameters,
    generate_stochastic_parameters,
    sample_mean_depolarization_vectors,
    sample_stochastic_depolarization_vectors,
)
from .recovery import (
    HeraldedRecoveryResult,
    apply_channel_to_second_subsystem,
    apply_recovery_choi_to_rx,
    bell_fidelity_two_qubit,
    concurrence_two_qubit,
    evaluate_recovery_objective,
    first_rail_recovery_choi,
    optimize_heralded_recovery_choi,
    recovery_objective_coefficients,
)
from .state_transfer import (
    StateTransferMonteCarloResult,
    conditional_haar_average_from_entanglement,
    haar_average_from_bell_success,
    haar_fidelity_from_entangled_state,
    haar_fidelity_from_recovery_objective,
    monte_carlo_state_transfer_fidelity,
    state_transfer_fidelity_with_mixed_failure,
)

QuMIMOChannel = QuMIMOQERChannel

__version__ = "0.1.0"

__all__ = [
    "CloneResult",
    "DemoResult",
    "ExperimentParameters",
    "HeraldedRecoveryResult",
    "QuMIMOChannel",
    "QuMIMOQERChannel",
    "StateTransferMonteCarloResult",
    "UniversalQubitCloner",
    "__version__",
    "apply_channel_to_second_subsystem",
    "apply_recovery_choi_to_rx",
    "bell_fidelity_two_qubit",
    "clone_1_to_n",
    "clone_entangled_pair",
    "concurrence_two_qubit",
    "conditional_haar_average_from_entanglement",
    "crosstalk_matrix_from_eta",
    "evaluate_recovery_objective",
    "first_rail_recovery_choi",
    "flagged_depolarizing_kraus",
    "flagged_erasure_kraus",
    "generate_demo_presets",
    "generate_fixed_z_parameters",
    "generate_paper_presets",
    "generate_preset",
    "generate_scaling_z_parameters",
    "generate_stochastic_parameters",
    "haar_average_from_bell_success",
    "haar_fidelity_from_entangled_state",
    "haar_fidelity_from_recovery_objective",
    "monte_carlo_state_transfer_fidelity",
    "optimize_heralded_recovery_choi",
    "recovery_objective_coefficients",
    "run_demo_record",
    "run_demo_records",
    "sample_mean_depolarization_vectors",
    "sample_stochastic_depolarization_vectors",
    "state_transfer_fidelity_with_mixed_failure",
    "swap_crosstalk_joint_routing",
    "swap_crosstalk_kernel",
    "swap_crosstalk_matrix",
    "uniform_gamma_vec",
    "validate_routing_matrix",
    "write_demo_results",
]
