"""Bonus study:
Changes to frictionless model:
1. Mass properties. The pins are treated as massless, and each receiving bore is
   opened up from its CAD size to the clearance-fit size
2. Pin friction, using the friction-circle model in analyze.force_analysis, for
   several sets of friction coefficients and piston loads.
"""
import json
import numpy as np
from analyze import (
    PROJECT_DIR, PIN_RADIUS_M, METERS_PER_INCH, RPM, OMEGA, LOADS, JOINT_NAMES,
    O_A, O_B, G, C_BUILT, D_BUILT, E_BUILT, S_BUILT, LINK_MASS_PROPERTIES, MassProperties,
    kinematic_analysis, force_analysis, pin_force_magnitudes,
)

# Pin and bore sizes

DIAMETRAL_CLEARANCE_M = .005 * METERS_PER_INCH
PIN_DIAMETER_M = 2 * PIN_RADIUS_M
BORE_DIAMETER_M = PIN_DIAMETER_M + DIAMETRAL_CLEARANCE_M
BORE_RADIUS_M = BORE_DIAMETER_M / 2
CAD_BORE_RADIUS_M = .00022
STEEL_DENSITY = 7850 

# Pins modelled as separate solids in Fusion, and counted in the carrying link's
# totals
PINS_CARRIED = {
    3: [(D_BUILT, .0034), (C_BUILT, .0034), (E_BUILT, .0034)],
    6: [(S_BUILT, .0020)],
}
# Through-bores in the receiving links, opened from the CAD size to the bore size
BORES_ENLARGED = {
    2: [(O_B, .00055), (C_BUILT, .00055)],
    4: [(O_A, .00055), (E_BUILT, .00055)],
    5: [(C_BUILT, .00055), (S_BUILT, .00055)],
    6: [(G, .0006)],
}

# Each removed pin is a solid cylinder:   I = ½ m r²
PIN_AREA = np.pi * PIN_RADIUS_M**2
PIN_INERTIA_PER_MASS = .5 * PIN_RADIUS_M**2
# Each bore enlargement removes an annulus:  I = ½ m (r_outer² + r_inner²)
BORE_ANNULUS_AREA = np.pi * (BORE_RADIUS_M**2 - CAD_BORE_RADIUS_M**2)
BORE_INERTIA_PER_MASS = .5 * (BORE_RADIUS_M**2 + CAD_BORE_RADIUS_M**2)

# Study settings

LOAD_N = 1.0   # baseline piston load
# Studied friction coefficients for each pin, in PIN_JOINTS order
COEFFICIENTS = {
    'Frictionless': [0] * 7,
    'Low': [.10] * 7,
    'Mixed': [.10, .12, .20, .15, .10, .20, .25],
    'High': [.25] * 7,
}


def bonus_link_properties():
    #Link mass properties with massless pins and clearance-fit bores
    #
    #For every removed piece:
    #    new mass   m_new = m_link - Σ m
    #    new CG     from first moments: m_new G_new = m_link G_link - Σ m c
    #    new I      parallel-axis theorem. Remove each piece about the old CG, then
    #               move the remainder to the new CG:
    #               I_new = I_link - Σ m (k + |c - G_link|²) - m_new |G_new - G_link|²
    properties = dict(LINK_MASS_PROPERTIES)
    removed_pin_mass, removed_bore_mass = {}, {}
    for link in sorted(PINS_CARRIED.keys() | BORES_ENLARGED.keys()):
        full = LINK_MASS_PROPERTIES[link]
        pins = [(STEEL_DENSITY * PIN_AREA * length, center, PIN_INERTIA_PER_MASS)
                for center, length in PINS_CARRIED.get(link, [])]
        bores = [(STEEL_DENSITY * BORE_ANNULUS_AREA * thickness, center, BORE_INERTIA_PER_MASS)
                 for center, thickness in BORES_ENLARGED.get(link, [])]
        if pins:
            removed_pin_mass[str(link)] = sum(m for m, _, _ in pins)
        if bores:
            removed_bore_mass[str(link)] = sum(m for m, _, _ in bores)
        pieces = pins + bores

        mass = full.mass - sum(m for m, _, _ in pieces)
        cg = (full.mass * full.cg - sum(m * c for m, c, _ in pieces)) / mass
        removed_inertia = sum(m * (k + np.sum((c - full.cg)**2)) for m, c, k in pieces)
        inertia = full.inertia - removed_inertia - mass * np.sum((cg - full.cg)**2)
        if mass <= 0 or inertia <= 0:
            raise ValueError(f'Invalid bonus properties for link {link}')
        properties[link] = MassProperties(mass, cg, inertia)
    return properties, removed_pin_mass, removed_bore_mass


def mean_loss_mW(result):
    #Average friction power over one revolution: mean loss torque × ω6
    return float(result['friction_loss_torque'].mean() * OMEGA * 1000)


def summarize(result):
    #Drive torque and power, peak pin forces, and the energy lost to friction
    torque = result['drive_torque']
    loss = result['friction_loss_torque']
    peak_pin_force = pin_force_magnitudes(result['unknowns']).max(axis=0)
    joint_mean_power = result['joint_loss_torque'].mean(axis=0) * OMEGA
    return {
        'torque_min_mNm': float(torque.min() * 1000),
        'torque_max_mNm': float(torque.max() * 1000),
        'peak_positive_power_W': float(torque.max() * OMEGA),
        'mean_input_power_mW': float(torque.mean() * OMEGA * 1000),
        'peak_loss_torque_mNm': float(loss.max() * 1000),
        # Work per revolution = mean torque × 2π
        'work_loss_mJ_rev': float(loss.mean() * 2 * np.pi * 1000),
        'joint_peak_N': dict(zip(JOINT_NAMES, peak_pin_force.tolist())),
        'joint_mean_loss_mW': dict(zip(JOINT_NAMES, (joint_mean_power * 1000).tolist())),
        'power_error_Nm': result['power_check_error'],
        'equation_residual_mixed_SI': result['residual'],
        # Over a full revolution kinetic and potential energy return to their start,
        # and the frictionless load torque averages to zero, so the input work
        # must equal the friction work.
        'cycle_work_error_J': float((torque - loss).mean() * 2 * np.pi),
        'iterations': result['friction_iterations'],
    }


def main():
    properties, removed_pin_mass, removed_bore_mass = bonus_link_properties()
    state = kinematic_analysis(link_properties=properties)
    mixed = COEFFICIENTS['Mixed']

    # Sweep the friction coefficients at the baseline load.
    solved = {name: force_analysis(state, RPM, LOAD_N, mu) for name, mu in COEFFICIENTS.items()}
    cases = {name: summarize(result) for name, result in solved.items()}
    # Sweep the piston load with the mixed coefficients, reusing the baseline-load case.
    loads = {
        str(load): cases['Mixed'] if load == LOAD_N
        else summarize(force_analysis(state, RPM, load, mixed))
        for load in LOADS
    }
    # Refine the crank-angle grid to check that the mean friction loss has converged.
    # The baseline 1440-sample grid is listed first, then the coarser and finer grids.
    convergence = {
        str(samples): mean_loss_mW(
            solved['Mixed'] if samples == len(state['theta6'])
            else force_analysis(kinematic_analysis(samples, properties), RPM, LOAD_N, mixed))
        for samples in (1440, 360, 720, 2880)
    }

    # Checks: friction only ever removes energy at each pin, the matrix torque agrees
    # with the power equation, input work matches friction work over a revolution,
    # loss rises with μ, and the grid is fine enough.
    for result in solved.values():
        assert np.min(result['joint_loss_torque']) >= 0
    for row in [*cases.values(), *loads.values()]:
        assert row['power_error_Nm'] < 1e-12 and abs(row['cycle_work_error_J']) < 1e-12
    assert cases['Low']['mean_input_power_mW'] < cases['Mixed']['mean_input_power_mW'] < cases['High']['mean_input_power_mW']
    assert abs(convergence['2880'] - convergence['1440']) < .001
    assert np.max(abs(solved['Frictionless']['friction_loss_torque'])) == 0

    summary = {
        'diametral_clearance_mm': DIAMETRAL_CLEARANCE_M * 1000,
        'radial_clearance_mm': DIAMETRAL_CLEARANCE_M / 2 * 1000,
        'pin_diameter_mm': PIN_DIAMETER_M * 1000,
        'bore_diameter_mm': BORE_DIAMETER_M * 1000,
        'rpm': RPM, 'baseline_load_N': LOAD_N,
        'joint_order': JOINT_NAMES,
        'coefficients': COEFFICIENTS,
        'removed_pin_mass_kg': removed_pin_mass,
        'removed_bore_material_kg': removed_bore_mass,
        'adjusted_link_properties': {
            str(link): {'mass_kg': p.mass, 'cg_reference_m': p.cg.tolist(),
                        'centroidal_Izz_kg_m2': p.inertia}
            for link, p in properties.items()
        },
        'cases': cases, 'mixed_load_cases': loads,
        'mixed_grid_mean_power_mW': convergence,
    }
    (PROJECT_DIR / 'bonus_results.json').write_text(json.dumps(summary, indent=2))
    # Figure 10 plots one loss-torque curve per friction case
    loss_curves = np.array([result['friction_loss_torque'] for result in solved.values()])
    np.savez(PROJECT_DIR / 'bonus_arrays.npz', loss_torque_Nm=loss_curves)


if __name__ == '__main__':
    main()
