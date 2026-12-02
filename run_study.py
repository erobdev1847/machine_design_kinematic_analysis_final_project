"""Run the full study: kinematic checks, baseline dynamics and the bonus friction study.
Writes study_summary.json and prints the summary.
"""
import json

import numpy as np

from analyze import (
    JOINT_NAMES, LOADS, OMEGA, PROJECT_DIR, RPM, TORQUE_COLUMN,
    kinematic_analysis, force_analysis, pin_force_magnitudes,
)
from bonus_friction import COEFFICIENTS, bonus_link_properties, main as run_bonus
from kinematic_checks import numerical_validation


def rms(values):
    #Root-mean-square over the cycle
    return np.sqrt(np.mean(values**2))


def baseline_results(state):
    """Frictionless results at each load, and how large the inertia effects are.
    At rest, only gravity and the piston load act. Subtracting the static
    solution from the 300 rpm solution at the same crank angles leaves only the
    inertia contribution. RMS size relative to the static part, for the
    drive torque and for the pin forces.
    """
    load_cases = {str(load): force_analysis(state, RPM, load) for load in LOADS}
    dynamic = load_cases['1']
    static = force_analysis(state, 0, 1)
    torque_ratio = rms(dynamic['drive_torque'] - static['drive_torque']) / rms(static['drive_torque'])
    dynamic_force = dynamic['unknowns'][:, :TORQUE_COLUMN]
    static_force = static['unknowns'][:, :TORQUE_COLUMN]
    force_ratio = rms(dynamic_force - static_force) / rms(static_force)
    return load_cases, torque_ratio, force_ratio


def friction_crossover():
    #Crank speed where the RMS inertia torque equals the RMS friction loss torque at 1 N.
    properties, _, _ = bonus_link_properties()
    state = kinematic_analysis(link_properties=properties)
    static_torque = force_analysis(state, 0, 1)['drive_torque']

    def inertia_minus_friction(rpm):
        ideal = force_analysis(state, rpm, 1)
        with_friction = force_analysis(state, rpm, 1, COEFFICIENTS['Mixed'])
        return rms(ideal['drive_torque'] - static_torque) - rms(with_friction['friction_loss_torque'])

    lower, upper = 0., 4000.
    assert inertia_minus_friction(lower) < 0 < inertia_minus_friction(upper)
    for _ in range(21):
        speed = (lower + upper) / 2
        if inertia_minus_friction(speed) < 0:
            lower = speed
        else:
            upper = speed
    return (lower + upper) / 2


def main():
    state = kinematic_analysis()
    load_cases, torque_ratio, force_ratio = baseline_results(state)
    # Combine each pin's x and y force before taking the peak over the cycle
    peak_forces = pin_force_magnitudes(load_cases['1']['unknowns']).max(axis=0)
    summary = {
        'kinematic_checks': numerical_validation(state),
        'loads': {
            name: {
                'min_torque_Nm': float(result['drive_torque'].min()),
                'max_torque_Nm': float(result['drive_torque'].max()),
                'peak_power_W': float(result['drive_torque'].max() * OMEGA),
                'power_equation_error_Nm': result['power_check_error'],
            } for name, result in load_cases.items()
        },
        'torque_crossover_rpm': float(RPM / np.sqrt(torque_ratio)),
        'joint_crossover_rpm': float(RPM / np.sqrt(force_ratio)),
        'friction_crossover_rpm': friction_crossover(),
        'peak_pin_forces_N': dict(zip(JOINT_NAMES, peak_forces.tolist())),
    }
    summary_text = json.dumps(summary, indent=2)
    (PROJECT_DIR / 'study_summary.json').write_text(summary_text)
    run_bonus()
    print(summary_text)


if __name__ == '__main__':
    main()
