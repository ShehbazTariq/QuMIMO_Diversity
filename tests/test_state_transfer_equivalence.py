from __future__ import annotations

import numpy as np

from qumimo_diversity import (
    QuMIMOQERChannel,
    UniversalQubitCloner,
    apply_channel_to_second_subsystem,
    evaluate_recovery_objective,
    first_rail_recovery_choi,
    haar_average_from_bell_success,
    haar_fidelity_from_entangled_state,
    haar_fidelity_from_recovery_objective,
    monte_carlo_state_transfer_fidelity,
)
from qumimo_diversity.utils import check_choi_cptp


def test_state_transfer_qr_and_entanglement_routes_match() -> None:
    channel = QuMIMOQERChannel.from_swap_crosstalk(
        2,
        eta=0.25,
        lambda_vec=[0.05, 0.15],
        epsilon_vec=[0.01, 0.02],
    )
    cloner = UniversalQubitCloner(N=2, gamma_vec=[0.70, 0.30])
    recovery_choi = first_rail_recovery_choi(channel.output_dims)
    assert check_choi_cptp(
        recovery_choi,
        input_dim=channel.output_dim,
        output_dim=2,
        atol=1e-9,
    )["is_cptp"]

    rho_ref_rx = apply_channel_to_second_subsystem(cloner.clone_entangled_pair(), channel)
    objective = evaluate_recovery_objective(
        rho_ref_rx,
        recovery_choi,
        input_dim=channel.output_dim,
    )
    q_haar = haar_average_from_bell_success(
        objective["weighted_bell_fidelity"],
        objective["success_probability"],
    )

    assert np.isclose(
        haar_fidelity_from_recovery_objective(
            rho_ref_rx,
            recovery_choi,
            input_dim=channel.output_dim,
        ),
        q_haar,
        atol=1e-12,
    )
    assert np.isclose(
        haar_fidelity_from_entangled_state(
            rho_ref_rx,
            recovery_choi,
            input_dim=channel.output_dim,
        ),
        q_haar,
        atol=1e-12,
    )

    monte_carlo = monte_carlo_state_transfer_fidelity(
        cloner,
        channel,
        recovery_choi,
        num_states=128,
        seed=11,
    )
    assert np.isclose(monte_carlo.mean_weighted_fidelity, q_haar, atol=1e-10)
