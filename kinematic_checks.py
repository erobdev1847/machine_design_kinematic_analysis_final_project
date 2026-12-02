"""Checks on the position and KC solutions
Compares:

1. Newton-Raphson position solution.
2. Fusion motion study.
3. Finite differences. Numerical derivatives of the solved positions, compared with
   the KCs.
It also reports the piston stroke, the time ratio, MA with the crank
as the input, and the transmission angle.
"""
import json
import numpy as np

from analyze import (
    PROJECT_DIR, CM, METERS_PER_INCH, THETA6_BUILT, O_A, O_B, G, C_BUILT, E_BUILT,
    R_GS, R_SC, R_OBC, R_CE, R_OAE, kinematic_analysis, position_analysis,
)


def newton_pin_position(center_a, length_a, center_b, length_b, initial_guess):
    #Find a pin a fixed distance from two other points by Newton-Raphson.
    #
    #Solves |P - a|² = length_a² and |P - b|² = length_b² for P, starting from a guess.
    point = initial_guess.copy()
    for step in range(15):
        v_a, v_b = point - center_a, point - center_b
        residual = np.array([v_a @ v_a - length_a**2, v_b @ v_b - length_b**2])
        jacobian = 2 * np.stack([v_a, v_b])
        change = np.linalg.solve(jacobian, residual)
        point -= change
        if np.linalg.norm(change, np.inf) < 1e-14:
            return point, step + 1
    raise RuntimeError('Newton pin position did not converge')


def link_angles(state):
    #θ2 to θ6 computed from the solved pin positions
    vectors = {
        2: state['C'] - O_B,
        3: state['E'] - state['C'],
        4: state['E'] - O_A,
        5: state['C'] - state['S'],
        6: state['S'] - G,
    }
    return {i: np.unwrap(np.arctan2(v[:, 1], v[:, 0])) for i, v in vectors.items()}


def fusion_position_errors(frames):
    #Largest distance between the Fusion motion study and this analysis, for pins S and D.
    #
    #Fusion measures the crank angle from the drawing pose, so add θ6 in the drawing pose.
    slot_height_cm = 1.778  # vertical distance from the piston center up to pin D
    theta6 = THETA6_BUILT + np.radians([frame['degrees'] for frame in frames])
    S, _, _, D, _ = position_analysis(theta6)
    crank_pin = np.array([frame['crank_J'][:2] for frame in frames]) * CM
    # Pin D slides sideways in the piston slot. Fusion reports the piston center and
    # the slide, so D = piston center + slide sideways + slot height upward.
    center_cm = np.array([frame['piston_center'][:2] for frame in frames])
    slide_cm = np.array([frame['slot_displacement_cm'] for frame in frames])
    beam_pin = np.column_stack([center_cm[:, 0] + slide_cm, center_cm[:, 1] + slot_height_cm]) * CM
    return {
        'crank': float(np.linalg.norm(crank_pin - S, axis=1).max()),
        'beam_pin': float(np.linalg.norm(beam_pin - D, axis=1).max()),
    }


def finite_difference_errors(samples):
    #Largest gap between the KCs and central differences of the positions.
    state = kinematic_analysis(samples)
    step = 2 * np.pi / samples

    def central_differences(values):
        # Estimates the first and second derivative using a Taylor series
        #using only solved positions and not the h or h' formulas
        #serves as another check, which finite_difference_errors compares
        #the KCs found from the closed-form equations against
        before = np.roll(values, 1, axis=0)
        after = np.roll(values, -1, axis=0)
        first_derivative = (after - before) / (2 * step)
        second_derivative = (after - 2 * values + before) / step**2
        return first_derivative, second_derivative

    h_errors, h_prime_errors, cg_errors = [], [], []
    angles = link_angles(state)
    for link in range(2, 6):
        dtheta, d2theta = central_differences(angles[link])
        h_errors.append(np.max(abs(dtheta - state['h'][link])))
        h_prime_errors.append(np.max(abs(d2theta - state['h_prime'][link])))
    for link in range(2, 8):
        _, d2r = central_differences(state['r_G'][link])
        cg_errors.append(np.max(abs(d2r - state['f_G_prime'][link])))
    return [samples, max(h_errors), max(h_prime_errors), max(cg_errors)]


def numerical_validation(state=None):
    #Run the position and KC checks and compute the linkage performance measures
    if state is None:
        state = kinematic_analysis()

    # 1. Newton-Raphson. Start each solve from the previous pose so it stays on
    #    the assembled branch of the linkage.
    newton_error = 0.
    newton_iterations = 0
    C_guess, E_guess = C_BUILT, E_BUILT
    for index, S in enumerate(state['S']):
        C_guess, steps_c = newton_pin_position(O_B, R_OBC, S, R_SC, C_guess)        # Loop A
        E_guess, steps_e = newton_pin_position(C_guess, R_CE, O_A, R_OAE, E_guess)  # Loop B
        newton_error = max(newton_error,
                           np.linalg.norm(C_guess - state['C'][index]),
                           np.linalg.norm(E_guess - state['E'][index]))
        newton_iterations = max(newton_iterations, steps_c, steps_e)

    # 2. Fusion motion study.
    fusion_frames = json.loads((PROJECT_DIR / 'motion_validation.json').read_text())['samples']
    cad_errors = fusion_position_errors(fusion_frames)

    # 3. Finite differences on three grids.
    errors = [finite_difference_errors(samples) for samples in (360, 720, 1440)]

    # Piston stroke and time ratio. The piston reverses where f_yD changes sign. 
    crank_degrees = np.degrees(state['theta6'])
    step_degrees = 360 / len(crank_degrees)
    piston_height = state['D'][:, 1]
    f_yD = state['f_D'][:, 1]
    next_f_yD = np.roll(f_yD, -1)
    crossings = np.flatnonzero(f_yD * next_f_yD < 0)
    fraction = f_yD[crossings] / (f_yD[crossings] - next_f_yD[crossings])
    reversal_degrees = (crank_degrees[crossings] + step_degrees * fraction) % 360
    # Time ratio = crank rotation during the slower stroke / during the faster stroke
    span = reversal_degrees[1] - reversal_degrees[0]
    time_ratio = max(span, 360 - span) / min(span, 360 - span)
    # Mechanical advantage when treating the crank position as the input
    advantage = abs(f_yD) / R_GS

    # Transmission angle of Loop A: the angle between the connecting rod (S to C) and
    # the radius link (O_B to C)
    radius_link = state['C'] - O_B
    connecting_rod = state['C'] - state['S']
    cosine = np.sum(radius_link * connecting_rod, axis=1) / (R_OBC * R_SC)
    transmission_angle = np.degrees(np.arccos(np.clip(abs(cosine), 0, 1)))

    summary = {
        'newton_error_m': newton_error, 'newton_iterations': newton_iterations,
        'cad_samples': len(fusion_frames), 'cad_errors_m': cad_errors,
        'finite_difference': errors, 'stroke_in': np.ptp(piston_height) / METERS_PER_INCH,
        'drift_in': np.ptp(state['D'][:, 0]) / METERS_PER_INCH,
        'reversal_deg': reversal_degrees.tolist(), 'time_ratio': time_ratio,
        'advantage_max': float(advantage.max()), 'advantage_angle': crank_degrees[advantage.argmax()],
        'transmission_min': float(transmission_angle.min()),
    }
    assert newton_error < 1e-12 and max(cad_errors.values()) < 1e-6
    assert errors[-1][2] < errors[0][2] / 10
    return summary


if __name__ == '__main__':
    print(json.dumps(numerical_validation(), indent=2))
