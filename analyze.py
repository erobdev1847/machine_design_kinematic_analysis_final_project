"""Beam engine: position, kinematic-coefficient (KC) and dynamic force analysis.
    link 1  frame
    link 2  radius link       O_B to C
    link 3  beam              C to E
    link 4  rocking pillar    O_A to E
    link 5  connecting rod    S to C
    link 6  crank (input)     G to S
    link 7  piston            slides vertically, slot carries pin D


Two vector loops:
    Loop A, crank, connecting rod and radius link, gives θ2 and θ5:
        G + r_GS e^(iθ6) + r_SC e^(iθ5) - r_OBC e^(iθ2) = 0
    Loop B, radius link, beam and rocking pillar, gives θ3 and θ4:
        r_OBC e^(iθ2) + r_CE e^(iθ3) - r_OAE e^(iθ4) - O_A = 0


    θ6                    crank angle, the input
    h_i  = dθ_i/dθ6       first-order KC of link i       
    h_i' = d²θ_i/dθ6²     second-order KC of link i      
    f_P  = dr_P/dθ6       first-order KC of point P 
    f_P' = d²r_P/dθ6²     second-order KC of point P                  
    G_i                   centre of gravity (CG) of link i


Units are SI throughout (m, kg, N, s, rad).
"""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent

# Units, physical constants, operating point
CM = .01                     # m per cm
MM = 1e-3                    # m per mm
GRAM = 1e-3                  # kg per g
GRAM_MM2 = 1e-9              # kg·m² per g·mm²
METERS_PER_INCH = .0254
GRAV = 9.80665               # standard gravity, m/s²
PIN_RADIUS_M = 0.00021       # radius of every revolute pin


def rpm_to_rad_per_s(rpm):
    return rpm * 2 * np.pi / 60


RPM = 300                    # constant crank speed for both studies
OMEGA = rpm_to_rad_per_s(RPM)
LOADS = (0, .5, 1, 2)        # downward piston loads in N

LINK_NAMES = {
    1: 'frame', 2: 'radius link', 3: 'beam', 4: 'rocking pillar',
    5: 'connecting rod', 6: 'crank', 7: 'piston',
}
FRAME = 1
# Links joined by pins. The piston (7) slides in a guide
PINNED_LINKS = (2, 3, 4, 5, 6)

# Geometry, measured in Fusion in the as-built pose, θ6 = 247°

O_B = np.array([0., 0.])                    # radius-link pivot and the origin
O_A = np.array([2.605532, -2.19075]) * CM   # rocking-pillar pivot
G = np.array([.711708, -2.144522]) * CM     # crank pivot
S_BUILT = np.array([.5735579763623044, -2.4699830600254726]) * CM
C_BUILT = np.array([.7206774268564036, -.2821419399232118]) * CM
E_BUILT = np.array([2.4994458133449737, -.009181878139718923]) * CM
D_BUILT = np.array([-.011165882475167659, -.39444660895622286]) * CM

# Link lengths
R_GS = np.linalg.norm(S_BUILT - G)          # crank
R_SC = np.linalg.norm(C_BUILT - S_BUILT)    # connecting rod
R_OBC = np.linalg.norm(C_BUILT - O_B)       # radius link
R_CE = np.linalg.norm(E_BUILT - C_BUILT)    # beam, C to E
R_CD = np.linalg.norm(C_BUILT - D_BUILT)    # beam, C to D
R_OAE = np.linalg.norm(E_BUILT - O_A)       # rocking pillar


def angle_of(vector):
    #Angle of a planar vector, CCW from +x
    return np.arctan2(vector[..., 1], vector[..., 0])


def polar(length, angle):
    #The vector r e^(iθ) as cartesian components
    return length * np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def rotate_90(vector):
    #Multiply by i
    return np.stack([-vector[..., 1], vector[..., 0]], axis=-1)


THETA6_BUILT = angle_of(S_BUILT - G)
# Each link's angle θ_i is measured along the link from its reference point.
# Reference points and angles in the as-built pose.
REFERENCE_BUILT = {2: O_B, 3: C_BUILT, 4: O_A, 5: S_BUILT, 6: G}
THETA_BUILT = {
    2: angle_of(C_BUILT - O_B),
    3: angle_of(E_BUILT - C_BUILT),
    4: angle_of(E_BUILT - O_A),
    5: angle_of(C_BUILT - S_BUILT),
    6: THETA6_BUILT,
}

# Position analysis 
def circle_intersection(center_1, radius_1, center_2, radius_2):
    #Solve two links: the point radius_1 from center_1 and radius_2 from center_2.
    #L is the distance between the centers, a is the distance from center_1 along that line,
    # and h is the perpendicular offset.
    
    line = center_2 - center_1
    L = np.linalg.norm(line, axis=-1)
    along = line / L[..., None]
    a = (radius_1**2 - radius_2**2 + L**2) / (2 * L)
    h = np.sqrt(radius_1**2 - a**2)
    return center_1 + a[..., None] * along + h[..., None] * rotate_90(along)


def position_analysis(theta6):
    #Locate the moving pins and the link angles for one crank angle or an array of them
    S = G + polar(R_GS, theta6)                     # crank pin, known directly
    C = circle_intersection(O_B, R_OBC, S, R_SC)    # Loop A
    E = circle_intersection(C, R_CE, O_A, R_OAE)    # Loop B
    D = C - R_CD * (E - C) / R_CE                   # C minus r_CD along the beam
    theta = {
        2: angle_of(C - O_B),
        3: angle_of(E - C),
        4: angle_of(E - O_A),
        5: angle_of(C - S),
        6: theta6,
    }
    return S, C, E, D, theta


# Kinematic coefficients (walkthrough steps 5 to 12)

def link_kinematic_coefficients(theta):
    #First and second order KCs of links 2 to 5, from loop equations.

    #Differentiate loop equation with respect to θ6. Multiply through by e^(-iθ), 
    #leaving one equation and one unknown.
    #Differentiating again gives h'
    sin, cos = np.sin, np.cos
    theta2, theta3, theta4, theta5, theta6 = (theta[i] for i in (2, 3, 4, 5, 6))

    # Loop A: the crank drives the radius link (2) through the connecting rod (5).
    h2 = R_GS * sin(theta6 - theta5) / (R_OBC * sin(theta2 - theta5))
    h5 = R_GS * sin(theta6 - theta2) / (R_SC * sin(theta2 - theta5))
    h2_prime = (R_GS * cos(theta6 - theta5) + R_SC * h5**2
                - R_OBC * h2**2 * cos(theta2 - theta5)) / (R_OBC * sin(theta2 - theta5))
    h5_prime = (R_OBC * h2**2 - R_GS * cos(theta6 - theta2)
                - R_SC * h5**2 * cos(theta5 - theta2)) / (R_SC * sin(theta5 - theta2))

    # Loop B: the radius link drives the beam (3) and the rocking pillar (4).
    h3 = -R_OBC * h2 * sin(theta2 - theta4) / (R_CE * sin(theta3 - theta4))
    h4 = R_OBC * h2 * sin(theta2 - theta3) / (R_OAE * sin(theta4 - theta3))
    h3_prime = (R_OAE * h4**2 - R_OBC * h2_prime * sin(theta2 - theta4)
                - R_OBC * h2**2 * cos(theta2 - theta4)
                - R_CE * h3**2 * cos(theta3 - theta4)) / (R_CE * sin(theta3 - theta4))
    h4_prime = (R_OBC * h2_prime * sin(theta2 - theta3)
                + R_OBC * h2**2 * cos(theta2 - theta3) + R_CE * h3**2
                - R_OAE * h4**2 * cos(theta4 - theta3)) / (R_OAE * sin(theta4 - theta3))

    return {2: h2, 3: h3, 4: h4, 5: h5}, {2: h2_prime, 3: h3_prime, 4: h4_prime, 5: h5_prime}


def point_kinematic_coefficients(f_Q, f_Q_prime, r_QP, h, h_prime):
    #KCs of a point P fixed to link i, at vector r_QP from a point Q on the same link.
    #
    #This is the rigid-body relative-motion rule, divided by ω6 and ω6²:
    #    v_P = v_Q + ω_i × r_QP                  ->  f_P  = f_Q  + h_i (i r_QP)
    #    a_P = a_Q + α_i × r_QP - ω_i² r_QP      ->  f_P' = f_Q' + h_i' (i r_QP) - h_i² r_QP
    f_P = f_Q + h[:, None] * rotate_90(r_QP)
    f_P_prime = f_Q_prime + h_prime[:, None] * rotate_90(r_QP) - h[:, None]**2 * r_QP
    return f_P, f_P_prime


def cg_offset(link, cg_built):
    #Distance r_CG and angle γ that fix a CG to its link
    arm = cg_built - REFERENCE_BUILT[link]
    return np.linalg.norm(arm), angle_of(arm) - THETA_BUILT[link]

# Mass properties from Fusion

class MassProperties(NamedTuple):
    mass: float          # kg
    cg: np.ndarray       # CG position in the as_build pose, m
    inertia: float       # moment of inertia about the CG, z axis, kg·m²


def read_fusion_mass_properties():
    #Bring Fusion's reported mass properties into the as-built pose.
    #
    #Fusion reported each CG with the assembly turned to some other crank angle.
    #Rebuild each CG in the as-built pose.
    rows = json.loads((PROJECT_DIR / 'fusion_properties.json').read_text())['rows']

    # Find the captured crank angle. Every component origin sat at O_B in the
    # as-built pose and moves rigidly with its link. The crank turns about G by δ,
    # so G - (crank origin) is G - O_B turned through δ.
    crank_origin = np.array(rows['6']['origin'][:2]) * MM
    delta = angle_of(G - crank_origin) - angle_of(G - O_B)
    theta6_captured = THETA6_BUILT + delta
    S, C, E, D, theta = position_analysis(theta6_captured)
    reference_captured = {2: O_B, 3: C, 4: O_A, 5: S, 6: G}

    properties, origin_errors_mm = {}, {}
    for link in PINNED_LINKS:
        row = rows[str(link)]
        arm = np.array(row['cg'][:2]) * MM - reference_captured[link]
        r_CG, gamma = np.linalg.norm(arm), angle_of(arm) - theta[link]
        cg_built = REFERENCE_BUILT[link] + polar(r_CG, THETA_BUILT[link] + gamma)
        properties[link] = MassProperties(row['mass'] * GRAM, cg_built, row['Izz'] * GRAM_MM2)

        # Check the captured pose. Carry the component origin
        # with its link and compare with where Fusion reports it.
        r_origin, gamma_origin = cg_offset(link, O_B)
        origin = reference_captured[link] + polar(r_origin, theta[link] + gamma_origin)
        origin_errors_mm[str(link)] = float(np.max(abs(origin / MM - row['origin'][:2])))

    # The piston only translates, so its CG keeps a fixed x and a fixed height above D.
    piston = rows['7']
    piston_cg_x, piston_cg_y = np.array(piston['cg'][:2]) * MM
    origin_errors_mm['7'] = float(abs((D[1] - D_BUILT[1]) / MM - piston['origin'][1]))
    return (properties, piston['mass'] * GRAM, piston_cg_x, piston_cg_y - D[1],
            float(np.degrees(theta6_captured) % 360), origin_errors_mm)


(LINK_MASS_PROPERTIES, PISTON_MASS, PISTON_CG_X, PISTON_CG_ABOVE_D,
 CAD_CAPTURE_ANGLE_DEG, CAD_ORIGIN_ERRORS_MM) = read_fusion_mass_properties()


# Kinematic analysis over one revolution

def kinematic_analysis(samples=1440, link_properties=None):
    #Positions and KCs of every pin and CG at evenly spaced crank angles
    if link_properties is None:
        link_properties = LINK_MASS_PROPERTIES
    theta6 = np.arange(samples) * 2 * np.pi / samples
    S, C, E, D, theta = position_analysis(theta6)
    h, h_prime = link_kinematic_coefficients(theta)
    # The frame is fixed, the crank turns at the input speed, and the piston only translates.
    zero, one = np.zeros(samples), np.ones(samples)
    h.update({FRAME: zero, 6: one, 7: zero})
    h_prime.update({FRAME: zero, 6: zero, 7: zero})

    # Pin KCs
    at_rest = np.zeros_like(C)
    f_S, f_S_prime = point_kinematic_coefficients(at_rest, at_rest, S - G, h[6], h_prime[6])
    f_C, f_C_prime = point_kinematic_coefficients(at_rest, at_rest, C - O_B, h[2], h_prime[2])
    f_D, f_D_prime = point_kinematic_coefficients(f_C, f_C_prime, D - C, h[3], h_prime[3])

    # CG of each pinned link: its reference point, plus r_CG at angle θ_i + γ_i.
    reference = {
        2: (O_B, at_rest, at_rest),
        3: (C, f_C, f_C_prime),
        4: (O_A, at_rest, at_rest),
        5: (S, f_S, f_S_prime),
        6: (G, at_rest, at_rest),
    }
    r_G, f_G, f_G_prime = {}, {}, {}
    for link, (point, f_point, f_point_prime) in reference.items():
        r_CG, gamma = cg_offset(link, link_properties[link].cg)
        r_point_to_cg = polar(r_CG, theta[link] + gamma)
        r_G[link] = point + r_point_to_cg
        f_G[link], f_G_prime[link] = point_kinematic_coefficients(
            f_point, f_point_prime, r_point_to_cg, h[link], h_prime[link])
    # The piston CG moves straight up and down with pin D
    r_G[7] = np.column_stack([np.full(samples, PISTON_CG_X), D[:, 1] + PISTON_CG_ABOVE_D])
    f_G[7] = np.column_stack([zero, f_D[:, 1]])
    f_G_prime[7] = np.column_stack([zero, f_D_prime[:, 1]])

    return {
        'theta6': theta6, 'theta': theta, 'link_properties': link_properties,
        'S': S, 'C': C, 'E': E, 'D': D, 'f_D': f_D, 'f_D_prime': f_D_prime,
        'h': h, 'h_prime': h_prime, 'r_G': r_G, 'f_G': f_G, 'f_G_prime': f_G_prime,
    }


# Dynamic force analysis (matrix method)

class PinJoint(NamedTuple):
    name: str     # label used in the result tables
    on: int       # the solved force acts on this link,
    by: int       # and is applied by this link


PIN_JOINTS = [
    PinJoint('B', on=2, by=FRAME),    # radius link to frame, at O_B
    PinJoint('C23', on=2, by=3),      # radius link to beam, at C
    PinJoint('C53', on=5, by=3),      # connecting rod to beam, at C
    PinJoint('E', on=3, by=4),        # beam to rocking pillar, at E
    PinJoint('A', on=4, by=FRAME),    # rocking pillar to frame, at O_A
    PinJoint('S', on=5, by=6),        # connecting rod to crank, at S
    PinJoint('G', on=6, by=FRAME),    # crank to frame, at G
]
JOINT_NAMES = [joint.name for joint in PIN_JOINTS]

# Unknowns: F_x and F_y at each pin joint, crank drive torque T6.
# Equations: ΣF_x, ΣF_y and ΣM_G for each pinned link.
# 15 equations, 15 unknowns.
TORQUE_COLUMN = 2 * len(PIN_JOINTS)
UNKNOWN_COUNT = TORQUE_COLUMN + 1
EQUATION_COUNT = 3 * len(PINNED_LINKS)


def equation_rows(link):
    #Rows of the ΣF_x, ΣF_y and ΣM_G equations for one pinned link
    first = 3 * PINNED_LINKS.index(link)
    return first, first + 1, first + 2


def pin_forces(unknowns):
    #(F_x, F_y) at each pin joint (crank angle, joint, component)
    return unknowns[:, :TORQUE_COLUMN].reshape(-1, len(PIN_JOINTS), 2)


def pin_force_magnitudes(unknowns):
    return np.linalg.norm(pin_forces(unknowns), axis=2)


def friction_torque_directions():
    #Which moment equations a pin's friction torque enters, and with what sign.
    directions = np.zeros((len(PIN_JOINTS), EQUATION_COUNT))
    for j, joint in enumerate(PIN_JOINTS):
        directions[j, equation_rows(joint.on)[2]] = 1
        if joint.by != FRAME:
            directions[j, equation_rows(joint.by)[2]] = -1
    return directions


FRICTION_TORQUE_DIRECTIONS = friction_torque_directions()


def force_analysis(state, rpm, piston_load, mu=0.0):
    #Pin forces and crank drive torque at every sampled crank angle.
    #
    #state = result of kinematic_analysis
    #rpm = crank speed
    #piston_load  
    #mu = pin friction coefficient
    mus = np.broadcast_to(mu, (len(PIN_JOINTS),))
    if not np.all(np.isfinite(mus)) or np.any(mus < 0):
        raise ValueError('Friction coefficients must be finite and nonnegative')
    omega = rpm_to_rad_per_s(rpm)
    samples = len(state['theta6'])
    r_G, properties = state['r_G'], state['link_properties']

    # Right-hand side: Newton's second law for each pinned link
    #     ΣF_x = m a_Gx        ΣF_y = m (a_Gy + g)        ΣM_G = I α
    rhs = np.zeros((samples, EQUATION_COUNT))
    for link in PINNED_LINKS:
        mass, _, inertia = properties[link]
        fx, fy, moment = equation_rows(link)
        rhs[:, fx:fy + 1] = mass * state['f_G_prime'][link] * omega * omega
        rhs[:, fy] += mass * GRAV
        rhs[:, moment] = inertia * state['h_prime'][link] * omega * omega

    # The piston only moves vertically, and its guide takes all horizontal load.
    # Pin D carries the vertical force N that accelerates the piston,
    # holds up its weight and pushes against the load F:
    #     N = m7 (a_yD + g) + F
    # Pin D pushes back down on the beam with N
    piston_force = PISTON_MASS * (state['f_D_prime'][:, 1] * omega * omega + GRAV) + piston_load
    _, beam_fy, beam_moment = equation_rows(3)
    rhs[:, beam_fy] += piston_force
    rhs[:, beam_moment] += (state['D'][:, 0] - r_G[3][:, 0]) * piston_force

    # Coefficients of the unknowns. Newton's third law
    pin_location = {
        'B': O_B, 'C23': state['C'], 'C53': state['C'], 'E': state['E'],
        'A': O_A, 'S': state['S'], 'G': G,
    }
    coefficients = np.zeros((samples, EQUATION_COUNT, UNKNOWN_COUNT))
    for j, joint in enumerate(PIN_JOINTS):
        fx_column, fy_column = 2 * j, 2 * j + 1
        for link, sign in ((joint.on, 1), (joint.by, -1)):
            if link == FRAME:
                continue
            fx, fy, moment = equation_rows(link)
            r = np.broadcast_to(pin_location[joint.name], (samples, 2)) - r_G[link]
            coefficients[:, fx, fx_column] = sign
            coefficients[:, fy, fy_column] = sign
            # Moment of the pin force about the link's CG: r × F = r_x F_y - r_y F_x
            coefficients[:, moment, fx_column] = -sign * r[:, 1]
            coefficients[:, moment, fy_column] = sign * r[:, 0]
    coefficients[:, equation_rows(6)[2], TORQUE_COLUMN] = 1

    # Solve the frictionless system
    inverse = np.linalg.inv(coefficients)
    unknowns = (inverse @ rhs[..., None])[..., 0]

    # Pin friction, by the friction circle. A pin's contact force passes the pin
    # center. The pin then resists rotation with a torque, opposing the relative
    # rotation of the two links
    friction_circle_radius = PIN_RADIUS_M * mus / np.sqrt(1 + mus**2)
    relative_h = np.column_stack([state['h'][joint.on] - state['h'][joint.by]
                                  for joint in PIN_JOINTS])
    torque_per_newton = -friction_circle_radius * np.sign(relative_h)
    # The friction torques depend on the pin forces they change, so must iterate
    for iteration in range(100):
        friction_torque = torque_per_newton * pin_force_magnitudes(unknowns)
        rhs_with_friction = rhs - friction_torque @ FRICTION_TORQUE_DIRECTIONS
        updated = (inverse @ rhs_with_friction[..., None])[..., 0]
        if np.max(np.abs(updated - unknowns)) < 1e-12:
            unknowns = updated
            break
        unknowns = .5 * unknowns + .5 * updated
    else:
        raise RuntimeError('Friction iteration failed')

    # Independent check of T6 from the power equation. The drive power T6 ω6 equals
    # the rate of change of kinetic and potential energy, plus the power delivered to
    # the piston load and the power lost to pin friction. Dividing by ω6:
    #     T6 = ω6^2 Σ (m_i f_Gi · f_Gi' + I_i h_i h_i') + g Σ m_i f_yGi + F f_yD + losses
    inertia_coefficient = np.zeros(samples)
    gravity_torque = np.zeros(samples)
    for link in (*PINNED_LINKS, 7):
        mass, inertia = (properties[link].mass, properties[link].inertia) if link != 7 else (PISTON_MASS, 0)
        inertia_coefficient += (
            mass * np.sum(state['f_G_prime'][link] * state['f_G'][link], axis=1)
            + inertia * state['h_prime'][link] * state['h'][link]
        )
        gravity_torque += mass * GRAV * state['f_G'][link][:, 1]
    # Friction loss at each pin, as a torque at the crank
    joint_loss_torque = -friction_torque * relative_h
    friction_loss_torque = joint_loss_torque.sum(axis=1)
    drive_torque = (
        inertia_coefficient * omega * omega
        + gravity_torque
        + piston_load * state['f_D'][:, 1]
        + friction_loss_torque
    )
    residual = coefficients @ unknowns[..., None] - rhs_with_friction[..., None]
    guide_moment = -(state['D'][:, 0] - PISTON_CG_X) * piston_force
    return {
        'unknowns': unknowns,                         # pin forces, then T6 from the matrix
        'piston_force': piston_force,                 # N at pin D
        'guide_moment': guide_moment,
        'drive_torque': drive_torque,                 # T6 from the power equation
        'inertia_coefficient': inertia_coefficient,   # times ω6^2 gives the inertia torque
        'gravity_torque': gravity_torque,
        'friction_loss_torque': friction_loss_torque,
        'joint_loss_torque': joint_loss_torque,
        'joint_friction_torque': friction_torque,
        'friction_iterations': iteration + 1,
        'power_check_error': float(np.max(np.abs(drive_torque - unknowns[:, TORQUE_COLUMN]))),
        'residual': float(np.max(np.abs(residual))),
    }
