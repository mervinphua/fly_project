from pathlib import Path
import os

import matplotlib
from matplotlib import animation
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import solve_ivp

if os.environ.get('FLY_PROJECT_HEADLESS') == '1':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

_ = Axes3D

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / 'run'

TARGET_X = 30.0
DRONE_PLACEMENT_X = TARGET_X
ROPE_LENGTH = 3.0
CRUISE_DRONE_HEIGHT = 10.0
CRUISE_PAYLOAD_HEIGHT = CRUISE_DRONE_HEIGHT - ROPE_LENGTH

ROPE_TAUTEN_END = 2.5
PAYLOAD_LIFT_END = 6.5
MOVE_START = 7.0
X_ARRIVAL_TIME = 20.0
DESCENT_START = 20.0
DESCENT_END = 34.0
DESCENT_VELOCITY_LEAD = 0.3
PAYLOAD_FLARE_START_HEIGHT = 1.4
FINAL_PAYLOAD_HEIGHT = 0.0
FINAL_DRONE_HEIGHT = 2.9
SIM_END = 36.5

WIND_DURATION = 3.0
WIND_MID_TIME = 0.5 * (MOVE_START + X_ARRIVAL_TIME)
WIND_START = WIND_MID_TIME - 0.5 * WIND_DURATION
WIND_END = WIND_MID_TIME + 0.5 * WIND_DURATION
WIND_FORCE = 2.5
WIND_COMPENSATION_GAIN = 0.65

# 姿态环抗摆增益（模块级可调，便于参数扫描）
ATTITUDE_SWING_GAIN = 0.025
ATTITUDE_SWING_RATE_GAIN = 0.01

# 质量估计最小比例（绷绳时 effective_mass 中 payload_mass 占比下限）
MIN_PAYLOAD_MASS_RATIO_TAUT = 0.45


# ---------------------------------------------------------------------------
# 风扰动模型 — 支持多种风剖面，可通过工厂函数创建可调用对象
# ---------------------------------------------------------------------------

class WindProfile:
    """风扰动剖面基类。子类实现 __call__(t) -> float 即可。"""

    def __call__(self, t):
        raise NotImplementedError


class NoWind(WindProfile):
    """无风。"""

    def __call__(self, t):
        return 0.0


class ConstantWind(WindProfile):
    """恒定方向、矩形窗口的风。等价于原有硬编码行为。"""

    def __init__(self, force=2.5, t_start=12.0, t_end=15.0):
        self.force = force
        self.t_start = t_start
        self.t_end = t_end

    def __call__(self, t):
        return self.force if self.t_start < t < self.t_end else 0.0


class SineGustWind(WindProfile):
    """正弦阵风：在窗口内按正弦包络变化，起止平滑。"""

    def __init__(self, amplitude=2.5, t_start=12.0, t_end=15.0, cycles=1.5):
        self.amplitude = amplitude
        self.t_start = t_start
        self.t_end = t_end
        self.cycles = cycles

    def __call__(self, t):
        if t <= self.t_start or t >= self.t_end:
            return 0.0
        tau = (t - self.t_start) / (self.t_end - self.t_start)
        envelope = np.sin(np.pi * tau)  # 0→1→0 包络
        oscillation = np.sin(2.0 * np.pi * self.cycles * tau)
        return self.amplitude * envelope * oscillation


class RandomGustWind(WindProfile):
    """随机阵风：基于时间种子的伪随机序列 + 正弦包络，每次运行相同 seed 则结果可复现。"""

    def __init__(self, amplitude=2.5, t_start=12.0, t_end=15.0, seed=42,
                 update_interval=0.2):
        self.amplitude = amplitude
        self.t_start = t_start
        self.t_end = t_end
        self.seed = seed
        self.update_interval = update_interval
        self._rng = np.random.RandomState(seed)
        self._values = None

    def __call__(self, t):
        if t <= self.t_start or t >= self.t_end:
            return 0.0
        if self._values is None:
            n = int((self.t_end - self.t_start) / self.update_interval) + 1
            self._values = self._rng.uniform(-1.0, 1.0, n)
        idx = min(int((t - self.t_start) / self.update_interval), len(self._values) - 1)
        tau = (t - self.t_start) / (self.t_end - self.t_start)
        envelope = np.sin(np.pi * tau)
        return self.amplitude * self._values[idx] * envelope


def make_wind_profile(kind='constant', **kwargs):
    """工厂函数，根据名称创建风剖面。

    kind 可选:
        'none'       — NoWind()
        'constant'   — ConstantWind(force, t_start, t_end)
        'sine_gust'  — SineGustWind(amplitude, t_start, t_end, cycles)
        'random'     — RandomGustWind(amplitude, t_start, t_end, seed)
    """
    registry = {
        'none': NoWind,
        'constant': ConstantWind,
        'sine_gust': SineGustWind,
        'random': RandomGustWind,
    }
    cls = registry.get(kind)
    if cls is None:
        raise ValueError(f"Unknown wind kind '{kind}', choose from {list(registry.keys())}")
    return cls(**kwargs)


# 默认风剖面实例（向后兼容）
_default_wind_profile = ConstantWind(
    force=WIND_FORCE, t_start=WIND_START, t_end=WIND_END,
)


def wind_disturbance(t):
    """向后兼容的包装函数，调用默认风剖面。"""
    return _default_wind_profile(t)

DRONE_X_KP = 1.6
DRONE_X_KD = 2.4
DRONE_Z_KP = 10.0
DRONE_Z_KD = 3.4
TERMINAL_BRAKE_ACCEL = 0.42
MAX_DESCENT_SPEED = 2.25
TOUCHDOWN_HEIGHT_BUFFER = 0.015
PAYLOAD_BRAKE_KD = 11.0
MAX_TERMINAL_Z_ACC = 6.5


def wind_disturbance(t):
    return WIND_FORCE if WIND_START < t < WIND_END else 0.0


def terminal_descent_speed(height):
    remaining_height = max(height - TOUCHDOWN_HEIGHT_BUFFER, 0.0)
    stopping_speed = np.sqrt(2.0 * TERMINAL_BRAKE_ACCEL * remaining_height)
    return min(MAX_DESCENT_SPEED, stopping_speed)


def smooth_polynomial(t, start_time, end_time, start_value, end_value):
    if t <= start_time:
        return start_value, 0.0, 0.0
    if t >= end_time:
        return end_value, 0.0, 0.0

    duration = end_time - start_time
    tau = (t - start_time) / duration
    position_scale = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    velocity_scale = 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
    acceleration_scale = 60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3
    delta = end_value - start_value

    position = start_value + delta * position_scale
    velocity = delta * velocity_scale / duration
    acceleration = delta * acceleration_scale / duration**2
    return position, velocity, acceleration


def braking_descent_reference(t, start_time, end_time, start_value, end_value):
    return smooth_polynomial(t, start_time, end_time, start_value, end_value)


class ContinuousQuadrotorPayloadSim:
    def __init__(self, payload_mass=1.0, wind_profile=None):
        self.drone_mass = 1.5
        self.payload_mass = payload_mass
        self.rope_length = ROPE_LENGTH
        self.inertia = 0.015
        self.gravity = 9.81

        self.rope_stiffness = 180.0
        self.rope_damping = 8.0
        self.ground_stiffness = 4000.0
        self.ground_damping = 320.0
        self.friction_coeff = 0.8
        self.surface_damping = 120.0

        self.wind_profile = wind_profile if wind_profile is not None else _default_wind_profile

        # ---- 质量比自适应增益调度 (实验校准版, mu=1.0=基线) ----
        mu = self.payload_mass / self.drone_mass
        mu_c = np.clip(mu, 0.33, 3.33)

        # 关键约束: mu=1.0 处必须等于原始基线值
        #              mu=0.33(轻载)    mu=1.0(标载)    mu=3.33(重载)
        self.anti_swing_gain = float(np.interp(mu_c,
            [0.33, 1.0, 3.33], [0.0,  2.0, 1.0]))
        self.anti_swing_rate_gain = float(np.interp(mu_c,
            [0.33, 1.0, 3.33], [2.0,  1.2, 1.8]))
        self.kp_x = float(np.interp(mu_c,
            [0.33, 1.0, 3.33], [2.0,  1.6, 3.5]))
        self.kd_x = float(np.interp(mu_c,
            [0.33, 1.0, 3.33], [3.0,  2.4, 5.0]))

        # 姿态环: 跟随主增益缩放
        self.att_swing_gain = ATTITUDE_SWING_GAIN * (self.anti_swing_gain / 2.0)
        self.att_swing_rate_gain = ATTITUDE_SWING_RATE_GAIN * (self.anti_swing_rate_gain / 1.2)

        self.min_mass_ratio = float(np.interp(mu_c,
            [0.33, 1.0, 3.33], [0.35, 0.45, 0.75]))
        self.wind_comp_gain = 0.95

    def drone_reference(self, t):
        if t < ROPE_TAUTEN_END:
            z, vz, az = smooth_polynomial(t, 0.0, ROPE_TAUTEN_END, 0.0, self.rope_length)
        elif t < PAYLOAD_LIFT_END:
            z, vz, az = smooth_polynomial(
                t,
                ROPE_TAUTEN_END,
                PAYLOAD_LIFT_END,
                self.rope_length,
                CRUISE_DRONE_HEIGHT,
            )
        elif t < DESCENT_START:
            z, vz, az = CRUISE_DRONE_HEIGHT, 0.0, 0.0
        elif t < DESCENT_END:
            payload_z_ref, payload_z_dot_ref, payload_z_ddot_ref = braking_descent_reference(
                t,
                DESCENT_START,
                DESCENT_END,
                CRUISE_PAYLOAD_HEIGHT,
                FINAL_PAYLOAD_HEIGHT,
            )
            static_rope_extension = self.payload_mass * self.gravity / self.rope_stiffness
            speed_lead = DESCENT_VELOCITY_LEAD * max(0.0, -payload_z_dot_ref)
            z = payload_z_ref + self.rope_length + static_rope_extension + speed_lead
            vz = payload_z_dot_ref - DESCENT_VELOCITY_LEAD * payload_z_ddot_ref
            az = payload_z_ddot_ref
        else:
            z, vz, az = FINAL_DRONE_HEIGHT, 0.0, 0.0

        if t < MOVE_START:
            x, vx, ax = 0.0, 0.0, 0.0
        elif t < X_ARRIVAL_TIME:
            x, vx, ax = smooth_polynomial(t, MOVE_START, X_ARRIVAL_TIME, 0.0, DRONE_PLACEMENT_X)
        else:
            x, vx, ax = DRONE_PLACEMENT_X, 0.0, 0.0

        return np.array([x, vx, ax, z, vz, az], dtype=float)

    def payload_reference(self, t):
        if t < ROPE_TAUTEN_END:
            z, vz, az = 0.0, 0.0, 0.0
        elif t < PAYLOAD_LIFT_END:
            z, vz, az = smooth_polynomial(
                t, ROPE_TAUTEN_END, PAYLOAD_LIFT_END, 0.0, CRUISE_PAYLOAD_HEIGHT
            )
        elif t < DESCENT_START:
            z, vz, az = CRUISE_PAYLOAD_HEIGHT, 0.0, 0.0
        elif t < DESCENT_END:
            z, vz, az = braking_descent_reference(
                t,
                DESCENT_START,
                DESCENT_END,
                CRUISE_PAYLOAD_HEIGHT,
                FINAL_PAYLOAD_HEIGHT,
            )
        else:
            z, vz, az = FINAL_PAYLOAD_HEIGHT, 0.0, 0.0

        if t < MOVE_START:
            x, vx, ax = 0.0, 0.0, 0.0
        elif t < X_ARRIVAL_TIME:
            x, vx, ax = smooth_polynomial(t, MOVE_START, X_ARRIVAL_TIME, 0.0, TARGET_X)
        else:
            x, vx, ax = TARGET_X, 0.0, 0.0

        return np.array([x, vx, ax, z, vz, az], dtype=float)

    def rope_geometry(self, state):
        drone_x, drone_x_dot, drone_z, drone_z_dot, _, _, payload_x, payload_x_dot, payload_z, payload_z_dot = state
        rope_dx = payload_x - drone_x
        rope_dz = payload_z - drone_z
        distance = max(np.hypot(rope_dx, rope_dz), 1e-6)

        rope_unit_x = rope_dx / distance
        rope_unit_z = rope_dz / distance
        rel_vel_x = payload_x_dot - drone_x_dot
        rel_vel_z = payload_z_dot - drone_z_dot
        rel_speed_along_rope = rel_vel_x * rope_unit_x + rel_vel_z * rope_unit_z

        swing_angle = np.arctan2(rope_dx, -rope_dz)
        swing_rate = ((-rope_dz) * rel_vel_x + rope_dx * rel_vel_z) / distance**2
        return distance, rope_unit_x, rope_unit_z, rel_speed_along_rope, swing_angle, swing_rate

    def interaction_forces(self, state):
        distance, rope_unit_x, rope_unit_z, rel_speed_along_rope, swing_angle, swing_rate = self.rope_geometry(state)

        rope_extension = distance - self.rope_length
        spring_tension = max(0.0, self.rope_stiffness * rope_extension)
        damping_tension = self.rope_damping * rel_speed_along_rope
        if rope_extension > 0.0:
            rope_tension = max(0.0, spring_tension + damping_tension)
        else:
            rope_tension = 0.0

        payload_x_dot = state[7]
        payload_z = state[8]
        payload_z_dot = state[9]
        penetration = max(0.0, -payload_z)

        upward_rope_support = -rope_tension * rope_unit_z
        sticking_contact = payload_z <= 0.0 and payload_z_dot <= 0.0 and upward_rope_support < self.payload_mass * self.gravity
        if sticking_contact:
            rope_tension = min(rope_tension, self.payload_mass * self.gravity)
            upward_rope_support = -rope_tension * rope_unit_z

        ground_normal = 0.0
        if sticking_contact:
            ground_normal = max(0.0, self.payload_mass * self.gravity - upward_rope_support)
        elif penetration > 0.0 and payload_z_dot < 0.0:
            ground_normal = self.ground_stiffness * penetration + self.ground_damping * max(0.0, -payload_z_dot)

        ground_friction = 0.0
        if ground_normal > 0.0:
            friction = -self.friction_coeff * ground_normal * np.tanh(payload_x_dot / 0.05)
            friction -= self.surface_damping * payload_x_dot
            limit = self.friction_coeff * ground_normal
            ground_friction = float(np.clip(friction, -limit, limit))

        rope_is_taut = rope_tension > 1.0 and not sticking_contact
        if (not rope_is_taut and payload_z <= 0.02) or sticking_contact:
            swing_angle = 0.0
            swing_rate = 0.0

        return {
            'tension': rope_tension,
            'normal': ground_normal,
            'friction': ground_friction,
            'swing_angle': swing_angle,
            'swing_rate': swing_rate,
            'rope_unit_x': rope_unit_x,
            'rope_unit_z': rope_unit_z,
            'taut': rope_is_taut,
            'sticking': sticking_contact,
        }

    def continuous_dynamics(self, t, state, control_input):
        drone_x, drone_x_dot, drone_z, drone_z_dot, theta, theta_dot, payload_x, payload_x_dot, payload_z, payload_z_dot = state
        u1, u2 = control_input
        forces = self.interaction_forces(state)

        wind_force = self.wind_profile(t)
        thrust_x = u1 * np.sin(theta)
        thrust_z = u1 * np.cos(theta)

        drone_x_ddot = (thrust_x + wind_force + forces['tension'] * forces['rope_unit_x']) / self.drone_mass
        drone_z_ddot = (thrust_z - self.drone_mass * self.gravity + forces['tension'] * forces['rope_unit_z']) / self.drone_mass
        theta_ddot = u2 / self.inertia

        payload_x_ddot = (-forces['tension'] * forces['rope_unit_x'] + forces['friction']) / self.payload_mass
        payload_z_velocity = payload_z_dot
        payload_z_ddot = (
            -forces['tension'] * forces['rope_unit_z']
            - self.payload_mass * self.gravity
            + forces['normal']
        ) / self.payload_mass
        if forces['sticking']:
            payload_z_velocity = 0.0
            payload_z_ddot = 0.0

        return [
            drone_x_dot,
            drone_x_ddot,
            drone_z_dot,
            drone_z_ddot,
            theta_dot,
            theta_ddot,
            payload_x_dot,
            payload_x_ddot,
            payload_z_velocity,
            payload_z_ddot,
        ]


def compute_control(sim, state, reference, payload_reference=None, t=None):
    drone_x_ref, drone_x_dot_ref, drone_x_ddot_ref, drone_z_ref, drone_z_dot_ref, drone_z_ddot_ref = reference
    drone_x, drone_x_dot, drone_z, drone_z_dot, theta, theta_dot, payload_x, payload_x_dot, payload_z, payload_z_dot = state
    forces = sim.interaction_forces(state)

    # 使用实例自适应增益，回退到模块默认值（向后兼容）
    _kp_x = getattr(sim, 'kp_x', DRONE_X_KP)
    _kd_x = getattr(sim, 'kd_x', DRONE_X_KD)
    _wc = getattr(sim, 'wind_comp_gain', WIND_COMPENSATION_GAIN)
    _att_sw = getattr(sim, 'att_swing_gain', ATTITUDE_SWING_GAIN)
    _att_swr = getattr(sim, 'att_swing_rate_gain', ATTITUDE_SWING_RATE_GAIN)
    _min_ratio = getattr(sim, 'min_mass_ratio', MIN_PAYLOAD_MASS_RATIO_TAUT)

    x_acc_cmd = drone_x_ddot_ref + _kp_x * (drone_x_ref - drone_x) + _kd_x * (drone_x_dot_ref - drone_x_dot)
    if t is not None:
        x_acc_cmd -= _wc * sim.wind_profile(t) / sim.drone_mass
    if forces['taut']:
        x_acc_cmd -= sim.anti_swing_gain * forces['swing_angle']
        x_acc_cmd -= sim.anti_swing_rate_gain * forces['swing_rate']

    near_ground_pickup = drone_x_ref < 1.0 and payload_z <= 1.20 and drone_z >= sim.rope_length - 0.2
    if near_ground_pickup:
        z_acc_cmd = drone_z_ddot_ref + 0.9 * (drone_z_ref - drone_z) + 0.9 * (drone_z_dot_ref - drone_z_dot)
        desired_pickup_speed = 0.08 if payload_z <= 0.02 else 0.18
        z_acc_cmd = max(z_acc_cmd, 1.4 * (desired_pickup_speed - drone_z_dot))
        gentle_tension = sim.payload_mass * sim.gravity + 2.5 + 3.0 * max(payload_z, 0.0)
        tension_excess = max(0.0, forces['tension'] - gentle_tension)
        z_acc_cmd -= 0.18 * tension_excess
        z_acc_cmd -= 1.1 * max(0.0, payload_z_dot - 0.35)
        z_acc_cmd = np.clip(z_acc_cmd, -1.2, 0.5)
    else:
        z_acc_cmd = drone_z_ddot_ref + DRONE_Z_KP * (drone_z_ref - drone_z) + DRONE_Z_KD * (drone_z_dot_ref - drone_z_dot)
        if t is not None and t >= DESCENT_START and payload_z > TOUCHDOWN_HEIGHT_BUFFER:
            desired_payload_vz = -terminal_descent_speed(payload_z)
            payload_too_fast_down = max(0.0, desired_payload_vz - payload_z_dot)
            z_acc_cmd += PAYLOAD_BRAKE_KD * payload_too_fast_down
            z_acc_cmd = np.clip(z_acc_cmd, -1.8, MAX_TERMINAL_Z_ACC)

    lifted_ratio = np.clip((drone_z - sim.rope_length) / (CRUISE_DRONE_HEIGHT - sim.rope_length + 1e-6), 0.0, 1.0)
    if near_ground_pickup:
        payload_mass_ratio = 1.0
    else:
        payload_mass_ratio = max(lifted_ratio, _min_ratio if forces['taut'] else 0.0)
    effective_mass = sim.drone_mass + sim.payload_mass * payload_mass_ratio

    theta_ref = float(np.clip(x_acc_cmd / sim.gravity, np.deg2rad(-10.0), np.deg2rad(10.0)))
    thrust = effective_mass * (sim.gravity + z_acc_cmd) / max(np.cos(theta), 0.5)
    torque = 0.30 * (theta_ref - theta) - 0.09 * theta_dot
    torque -= _att_sw * forces['swing_angle']
    torque -= _att_swr * forces['swing_rate']
    return np.array([np.clip(thrust, 0.0, 65.0), np.clip(torque, -0.22, 0.22)], dtype=float)


def run_simulation(payload_mass=1.0, wind_profile=None, sim=None):
    if sim is None:
        sim = ContinuousQuadrotorPayloadSim(
            payload_mass=payload_mass, wind_profile=wind_profile)
    elif wind_profile is not None:
        sim.wind_profile = wind_profile  # 允许覆盖已有实例的风剖面

    dt = 0.02
    t_eval = np.arange(0.0, SIM_END, dt)
    initial_ground_penetration = sim.payload_mass * sim.gravity / sim.ground_stiffness
    static_contact_z = -initial_ground_penetration
    state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -initial_ground_penetration, 0.0], dtype=float)
    previous_control = np.array([sim.drone_mass * sim.gravity, 0.0], dtype=float)

    state_history = []
    drone_reference_history = []
    payload_reference_history = []
    control_history = []
    interaction_history = []

    for t in t_eval:
        drone_reference = sim.drone_reference(t)
        payload_reference = sim.payload_reference(t)
        raw_control = compute_control(sim, state, drone_reference, payload_reference, t)
        control_input = 0.3 * raw_control + 0.7 * previous_control
        previous_control = control_input

        state_history.append(state.copy())
        drone_reference_history.append(drone_reference.copy())
        payload_reference_history.append(payload_reference.copy())
        interaction_history.append(sim.interaction_forces(state))
        control_history.append(control_input.copy())

        solution = solve_ivp(
            sim.continuous_dynamics,
            [t, t + dt],
            state,
            args=(control_input,),
            method='RK45',
            max_step=dt,
            rtol=1e-5,
            atol=1e-7,
        )
        state = solution.y[:, -1]

        if state[8] < 0.0 and state[9] < 0.0:
            state[8] = static_contact_z
            state[9] = 0.0

    return (
        sim,
        t_eval,
        np.array(state_history),
        np.array(drone_reference_history),
        np.array(payload_reference_history),
        np.array(control_history),
        interaction_history,
    )


def extract_swing_deg(interaction_history):
    swing_deg = []
    for interaction in interaction_history:
        angle_deg = np.rad2deg(interaction['swing_angle'])
        if not interaction['taut']:
            angle_deg = 0.0
        swing_deg.append(angle_deg)
    return np.array(swing_deg)


def compute_metrics(
    time_axis,
    state_history,
    drone_reference_history,
    payload_reference_history,
    control_history,
    interaction_history,
):
    swing_deg = extract_swing_deg(interaction_history)
    transport_mask = time_axis <= DESCENT_START
    placement_window_mask = (time_axis >= DESCENT_END - 0.8) & (time_axis <= DESCENT_END)
    descent_mask = (time_axis >= DESCENT_START) & (time_axis <= DESCENT_END)
    payload_x_error = state_history[:, 6] - payload_reference_history[:, 0]
    payload_z_error = state_history[:, 8] - payload_reference_history[:, 3]
    ground_normal = np.array([item['normal'] for item in interaction_history])
    contact_indices = np.flatnonzero((time_axis >= DESCENT_START) & (ground_normal > 1e-3))
    touchdown_index = int(contact_indices[0]) if contact_indices.size > 0 else int(np.argmin(np.abs(time_axis - DESCENT_END)))
    first_contact_vertical_speed = 0.0
    if contact_indices.size > 0:
        approach_index = max(touchdown_index - 1, 0)
        first_contact_vertical_speed = float(abs(state_history[approach_index, 9]))

    return {
        'peak_transport_swing_deg': float(np.max(np.abs(swing_deg[transport_mask]))),
        'placement_window_peak_swing_deg': float(np.max(np.abs(swing_deg[placement_window_mask]))),
        'touchdown_swing_deg': float(abs(swing_deg[touchdown_index])),
        'max_payload_x_tracking_error_m': float(np.max(np.abs(payload_x_error))),
        'rms_payload_x_tracking_error_m': float(np.sqrt(np.mean(payload_x_error**2))),
        'max_payload_z_tracking_error_m': float(np.max(np.abs(payload_z_error))),
        'final_payload_x_error_m': float(state_history[-1, 6] - payload_reference_history[-1, 0]),
        'final_payload_z_error_m': float(state_history[-1, 8] - payload_reference_history[-1, 3]),
        'final_drone_x_error_m': float(state_history[-1, 0] - drone_reference_history[-1, 0]),
        'final_drone_z_error_m': float(state_history[-1, 2] - drone_reference_history[-1, 3]),
        'max_descent_payload_speed_mps': float(np.max(np.abs(state_history[descent_mask, 9]))),
        'first_contact_payload_speed_mps': first_contact_vertical_speed,
        'touchdown_time_s': float(time_axis[touchdown_index]),
        'max_rope_tension_n': float(max(item['tension'] for item in interaction_history)),
        'max_ground_normal_n': float(np.max(ground_normal)),
        'max_descent_ground_normal_n': float(np.max(ground_normal[descent_mask])),
        'max_pitch_deg': float(np.max(np.abs(np.rad2deg(state_history[:, 4])))),
        'max_thrust_n': float(np.max(control_history[:, 0])),
        'max_torque_nm': float(np.max(np.abs(control_history[:, 1]))),
    }


def plot_results(time_axis, sim, state_history, payload_reference_history, interaction_history, output_path=None, close_figure=False):
    swing_deg = extract_swing_deg(interaction_history)
    rope_tension = np.array([item['tension'] for item in interaction_history])
    ground_normal = np.array([item['normal'] for item in interaction_history])
    pitch_deg = np.rad2deg(state_history[:, 4])
    touchdown_candidates = np.flatnonzero((time_axis >= DESCENT_START) & (ground_normal > 1e-3))
    touchdown_time = float(time_axis[touchdown_candidates[0]]) if touchdown_candidates.size > 0 else None

    figure, axes = plt.subplots(5, 1, figsize=(10, 16))

    for axis in axes:
        axis.axvspan(WIND_START, WIND_END, color='gray', alpha=0.18)

    axes[0].plot(time_axis, state_history[:, 0], color='g', linewidth=2, label='Drone X')
    axes[0].plot(time_axis, state_history[:, 6], color='royalblue', linewidth=2, label='Payload X')
    axes[0].plot(time_axis, payload_reference_history[:, 0], 'k--', label='Payload Ref X')
    axes[0].set_ylabel('Position X (m)')
    axes[0].set_title('Continuous Rope-Tension Model: Pickup, Transport, Placement')
    axes[0].grid(True)
    axes[0].legend(loc='upper left')

    axes[1].plot(time_axis, state_history[:, 2], color='y', linewidth=2, label='Drone Height')
    axes[1].plot(time_axis, state_history[:, 8], color='teal', linewidth=2, label='Payload Height')
    axes[1].plot(time_axis, payload_reference_history[:, 3], 'k:', label='Payload Ref Height')
    axes[1].axhline(0.0, color='gray', linestyle='--', linewidth=1)
    axes[1].axhline(sim.rope_length, color='darkcyan', linestyle='-.', linewidth=1, label='Rope Length')
    axes[1].axvspan(DESCENT_START, DESCENT_END, color='palegreen', alpha=0.16, label='Braking Descent')
    axes[1].axvline(DESCENT_START, color='forestgreen', linestyle='--', linewidth=1.2)
    if touchdown_time is not None:
        axes[1].axvline(touchdown_time, color='sienna', linestyle=':', linewidth=1.2, label='Touchdown')
    annotation_height = 0.78 * float(max(np.max(state_history[:, 2]), np.max(state_history[:, 8]), CRUISE_DRONE_HEIGHT))
    axes[1].annotate(
        '缓降开始',
        xy=(DESCENT_START, CRUISE_PAYLOAD_HEIGHT),
        xytext=(DESCENT_START - 1.6, annotation_height),
        arrowprops={'arrowstyle': '->', 'color': 'forestgreen', 'lw': 1.0},
        color='forestgreen',
        fontsize=10,
    )
    axes[1].text(
        DESCENT_START + 0.08,
        annotation_height - 0.7,
        '制动下降',
        color='forestgreen',
        fontsize=10,
        va='center',
    )
    if touchdown_time is not None:
        axes[1].text(
            touchdown_time + 0.06,
            0.55,
            '实际接地',
            color='sienna',
            fontsize=10,
            va='bottom',
        )
    axes[1].set_ylabel('Height Z (m)')
    axes[1].grid(True)
    axes[1].legend(loc='upper left')

    axes[2].plot(time_axis, swing_deg, color='b', linewidth=2, label='Payload Swing')
    axes[2].axhline(15, color='r', linestyle='--', label='Transport Limit')
    axes[2].axhline(-15, color='r', linestyle='--')
    axes[2].axhline(2, color='orange', linestyle=':', label='Placement Limit')
    axes[2].axhline(-2, color='orange', linestyle=':')
    axes[2].set_ylabel('Swing (deg)')
    axes[2].grid(True)
    axes[2].legend(loc='upper right')

    axes[3].plot(time_axis, rope_tension, color='firebrick', linewidth=2, label='Rope Tension')
    axes[3].plot(time_axis, ground_normal, color='slateblue', linewidth=2, label='Ground Support')
    axes[3].axhline(sim.payload_mass * sim.gravity, color='gray', linestyle=':', linewidth=1.2, label='Payload Weight')
    axes[3].set_ylabel('Force (N)')
    axes[3].grid(True)
    axes[3].legend(loc='upper right')

    axes[4].plot(time_axis, pitch_deg, color='m', linewidth=2, label='Drone Pitch')
    axes[4].set_ylabel('Pitch (deg)')
    axes[4].set_xlabel('Time (s)')
    axes[4].grid(True)
    axes[4].legend(loc='upper right')

    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
    if close_figure:
        plt.close(figure)
    return figure, axes


def create_3d_animation(time_axis, sim, state_history, payload_reference_history, interaction_history, output_path=None, close_figure=False):
    frame_step = max(1, len(time_axis) // 180)
    frame_indices = np.arange(0, len(time_axis), frame_step)
    if frame_indices[-1] != len(time_axis) - 1:
        frame_indices = np.append(frame_indices, len(time_axis) - 1)

    x_min = min(
        float(np.min(state_history[:, 0])),
        float(np.min(state_history[:, 6])),
        float(np.min(payload_reference_history[:, 0])),
        0.0,
    ) - 2.0
    x_max = max(
        float(np.max(state_history[:, 0])),
        float(np.max(state_history[:, 6])),
        float(np.max(payload_reference_history[:, 0])),
        TARGET_X,
    ) + 2.0
    y_span = 2.0
    z_max = max(
        float(np.max(state_history[:, 2])),
        float(np.max(state_history[:, 8])),
        CRUISE_DRONE_HEIGHT,
    ) + 1.5

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection='3d')
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(-y_span, y_span)
    axis.set_zlim(0.0, z_max)
    axis.set_box_aspect((x_max - x_min, 2.0 * y_span, z_max))
    axis.set_xlabel('X (m)')
    axis.set_ylabel('Y (m)')
    axis.set_zlabel('Z (m)')
    axis.set_title('3D Placement Animation')
    axis.view_init(elev=24, azim=-63)

    ground_x, ground_y = np.meshgrid(np.linspace(x_min, x_max, 2), np.linspace(-y_span, y_span, 2))
    ground_z = np.zeros_like(ground_x)
    axis.plot_surface(ground_x, ground_y, ground_z, color='whitesmoke', alpha=0.28, shade=False)

    platform_x, platform_y = np.meshgrid(
        np.linspace(TARGET_X - 1.5, TARGET_X + 1.5, 2),
        np.linspace(-1.0, 1.0, 2),
    )
    platform_z = np.zeros_like(platform_x)
    axis.plot_surface(platform_x, platform_y, platform_z, color='navajowhite', alpha=0.65, shade=False)

    axis.plot(
        payload_reference_history[:, 0],
        np.zeros_like(time_axis),
        payload_reference_history[:, 3],
        'k--',
        linewidth=1.3,
        alpha=0.7,
        label='Payload Ref Path',
    )

    drone_path, = axis.plot([], [], [], color='g', linewidth=2, alpha=0.8, label='Drone Path')
    payload_path, = axis.plot([], [], [], color='royalblue', linewidth=2, alpha=0.9, label='Payload Path')
    rope_line, = axis.plot([], [], [], color='dimgray', linewidth=2, label='Rope')
    drone_point, = axis.plot([], [], [], marker='o', markersize=8, color='g', linestyle='None', label='Drone')
    payload_point, = axis.plot([], [], [], marker='o', markersize=7, color='royalblue', linestyle='None', label='Payload')

    time_text = axis.text2D(0.02, 0.95, '', transform=axis.transAxes)
    state_text = axis.text2D(0.02, 0.90, '', transform=axis.transAxes)
    wind_text = axis.text2D(0.02, 0.85, '', transform=axis.transAxes)
    axis.legend(loc='upper right')

    def update(frame_number):
        index = int(frame_indices[frame_number])
        drone_x = state_history[index, 0]
        drone_z = state_history[index, 2]
        payload_x = state_history[index, 6]
        payload_z = max(state_history[index, 8], 0.0)

        drone_path.set_data(state_history[: index + 1, 0], np.zeros(index + 1))
        drone_path.set_3d_properties(state_history[: index + 1, 2])

        payload_path.set_data(state_history[: index + 1, 6], np.zeros(index + 1))
        payload_path.set_3d_properties(np.maximum(state_history[: index + 1, 8], 0.0))

        drone_point.set_data([drone_x], [0.0])
        drone_point.set_3d_properties([drone_z])

        payload_point.set_data([payload_x], [0.0])
        payload_point.set_3d_properties([payload_z])

        rope_line.set_data([drone_x, payload_x], [0.0, 0.0])
        rope_line.set_3d_properties([drone_z, payload_z])
        rope_line.set_linestyle('-' if interaction_history[index]['taut'] else '--')
        rope_line.set_alpha(1.0 if interaction_history[index]['taut'] else 0.45)

        wind_on = abs(sim.wind_profile(time_axis[index])) > 1e-6
        time_text.set_text(f't = {time_axis[index]:.1f} s')
        state_text.set_text(
            f"tension = {interaction_history[index]['tension']:.1f} N, "
            f"support = {interaction_history[index]['normal']:.1f} N"
        )
        wind_text.set_text('wind = ON' if wind_on else 'wind = OFF')

        return drone_path, payload_path, rope_line, drone_point, payload_point, time_text, state_text, wind_text

    anim = animation.FuncAnimation(
        figure,
        update,
        frames=len(frame_indices),
        interval=1000 / 12,
        blit=False,
        repeat=False,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        anim.save(output_path, writer=animation.PillowWriter(fps=12))
    if close_figure:
        plt.close(figure)
    return figure, anim


def main(show_results=None, save_results=True):
    if show_results is None:
        show_results = 'agg' not in plt.get_backend().lower()

    sim, time_axis, state_history, drone_reference_history, payload_reference_history, control_history, interaction_history = run_simulation()
    metrics = compute_metrics(
        time_axis,
        state_history,
        drone_reference_history,
        payload_reference_history,
        control_history,
        interaction_history,
    )
    output_path = RUN_DIR / 'simulation_results_continuous.png' if save_results else None
    animation_output_path = RUN_DIR / 'simulation_results_continuous_3d.gif' if save_results else None
    static_figure, _ = plot_results(
        time_axis,
        sim,
        state_history,
        payload_reference_history,
        interaction_history,
        output_path,
        close_figure=not show_results,
    )
    animation_figure, animation_obj = create_3d_animation(
        time_axis,
        sim,
        state_history,
        payload_reference_history,
        interaction_history,
        animation_output_path,
        close_figure=not show_results,
    )

    final_drone_x = state_history[-1, 0]
    final_drone_z = state_history[-1, 2]
    final_payload_x = state_history[-1, 6]
    final_payload_z = state_history[-1, 8]

    reached_platform = (
        abs(metrics['final_payload_x_error_m']) <= 0.05
        and abs(metrics['final_payload_z_error_m']) <= 0.05
        and metrics['peak_transport_swing_deg'] <= 15.0
        and metrics['placement_window_peak_swing_deg'] <= 2.0
    )

    print('连续张力模型仿真完成')
    if output_path is not None:
        print(f'图像已保存到: {output_path}')
    if animation_output_path is not None:
        print(f'3D动画已保存到: {animation_output_path}')
    print(
        '末端位置: '
        f'drone=({final_drone_x:.3f}, {final_drone_z:.3f}) m, '
        f'payload=({final_payload_x:.3f}, {final_payload_z:.3f}) m'
    )
    print(
        '关键指标: '
        f"track_max_x={metrics['max_payload_x_tracking_error_m']:.3f} m, "
        f"track_rms_x={metrics['rms_payload_x_tracking_error_m']:.3f} m, "
        f"track_max_z={metrics['max_payload_z_tracking_error_m']:.3f} m, "
        f"payload_x_error={metrics['final_payload_x_error_m']:.3f} m, "
        f"payload_z_error={metrics['final_payload_z_error_m']:.3f} m, "
        f"transport_peak={metrics['peak_transport_swing_deg']:.2f} deg, "
        f"placement_peak={metrics['placement_window_peak_swing_deg']:.2f} deg, "
        f"descent_vz_peak={metrics['max_descent_payload_speed_mps']:.3f} m/s, "
        f"touchdown_approach_vz={metrics['first_contact_payload_speed_mps']:.3f} m/s, "
        f"descent_support_peak={metrics['max_descent_ground_normal_n']:.2f} N, "
        f"max_tension={metrics['max_rope_tension_n']:.2f} N"
    )
    print(f"平台到达判定: {'PASS' if reached_platform else 'FAIL'}")

    if show_results:
        _ = (static_figure, animation_figure, animation_obj)
        plt.show()


if __name__ == '__main__':
    main()