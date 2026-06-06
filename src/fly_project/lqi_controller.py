"""LQI (Linear Quadratic Regulator with Integral action) 控制器。

基于连续绳索张力模型的数值线性化 + 状态扩维 + Riccati 求解。

用法:
    from fly_project.lqi_controller import LQIController, run_simulation_lqi

    ctrl = LQIController(payload_mass=1.0)
    result = run_simulation_lqi(payload_mass=1.0)

设计依据: 见 test/results/report.md 第九章
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

from fly_project.main import (
    ContinuousQuadrotorPayloadSim,
    compute_control as pd_compute_control,
    DRONE_X_KP, DRONE_X_KD, DRONE_Z_KP, DRONE_Z_KD,
    ROPE_LENGTH, CRUISE_DRONE_HEIGHT, CRUISE_PAYLOAD_HEIGHT,
    ROPE_TAUTEN_END, PAYLOAD_LIFT_END, MOVE_START,
    X_ARRIVAL_TIME, DESCENT_START, DESCENT_END,
    FINAL_PAYLOAD_HEIGHT, FINAL_DRONE_HEIGHT, SIM_END,
    TARGET_X, TOUCHDOWN_HEIGHT_BUFFER,
    PAYLOAD_BRAKE_KD, MAX_TERMINAL_Z_ACC,
    TERMINAL_BRAKE_ACCEL, MAX_DESCENT_SPEED,
    WIND_COMPENSATION_GAIN,
    smooth_polynomial, braking_descent_reference,
    terminal_descent_speed,
)


# ============================================================================
# 数值线性化
# ============================================================================

def numerical_linearization(sim, eps=1e-4):
    """在悬停平衡点处用有限差分求 A(10×10) 和 B(10×2)。

    平衡点: 绷绳、负载在无人机正下方、零速度、推力抵消重力。
    """
    M, m, l, g = sim.drone_mass, sim.payload_mass, sim.rope_length, sim.gravity
    u_eq = np.array([(M + m) * g, 0.0])

    # 静态绳伸长
    static_extension = m * g / sim.rope_stiffness
    # 平衡状态
    x_eq = np.array([
        0.0, 0.0,                    # drone_x, drone_x_dot
        CRUISE_DRONE_HEIGHT, 0.0,    # drone_z, drone_z_dot
        0.0, 0.0,                    # theta, theta_dot
        0.0, 0.0,                    # payload_x, payload_x_dot
        CRUISE_PAYLOAD_HEIGHT - static_extension, 0.0,  # payload_z, payload_z_dot
    ])

    nx, nu = 10, 2

    def dynamics_from_x(x):
        """仅状态，控制固定为 u_eq。"""
        return np.array(sim.continuous_dynamics(0.0, x, u_eq))

    # A 矩阵: 对每个状态分量做中心差分
    A = np.zeros((nx, nx))
    for i in range(nx):
        dx = np.zeros(nx)
        dx[i] = eps
        f_plus = dynamics_from_x(x_eq + dx)
        f_minus = dynamics_from_x(x_eq - dx)
        A[:, i] = (f_plus - f_minus) / (2.0 * eps)

    # B 矩阵: 对每个控制分量做中心差分
    def dynamics_from_u(du_vec):
        return np.array(sim.continuous_dynamics(0.0, x_eq, u_eq + du_vec))

    B = np.zeros((nx, nu))
    for j in range(nu):
        du = np.zeros(nu)
        du[j] = eps
        f_plus = dynamics_from_u(du)
        f_minus = dynamics_from_u(-du)
        B[:, j] = (f_plus - f_minus) / (2.0 * eps)

    return A, B, x_eq, u_eq


# ============================================================================
# LQI 控制器类
# ============================================================================

class LQIController:
    """LQI 最优控制器。

    封装了线性化、Riccati 求解和控制律计算。
    """

    def __init__(self, payload_mass=1.0, Q_scale=1.0, R_scale=1.0):
        self.payload_mass = payload_mass
        sim = ContinuousQuadrotorPayloadSim(payload_mass=payload_mass)
        self.drone_mass = sim.drone_mass
        self.gravity = sim.gravity
        self.rope_length = sim.rope_length
        self.inertia = sim.inertia

        # 数值线性化
        A, B, x_eq, u_eq = numerical_linearization(sim)
        self.A = A
        self.B = B
        self.x_eq = x_eq
        self.u_eq = u_eq

        # 状态扩维: 在 payload_x 和 payload_z 上增加积分器
        self.A_aug, self.B_aug = self._augment_system(A, B)

        # 设计 Q, R 并求解
        self.Q = self._design_Q(Q_scale)
        self.R = self._design_R(R_scale)
        self.K = self._solve_lqr(self.A_aug, self.B_aug, self.Q, self.R)

        # 积分器状态
        self.int_x = 0.0
        self.int_z = 0.0

        # 抗积分饱和阈值
        self.thrust_max = 65.0
        self.torque_max = 0.22

    def _augment_system(self, A, B):
        """在 payload_x (idx=6) 和 payload_z (idx=8) 上增加积分状态。"""
        nx = A.shape[0]
        nu = B.shape[1]
        # 选择矩阵: 提取 payload_x 和 payload_z
        C_sel = np.zeros((2, nx))
        C_sel[0, 6] = 1.0  # payload_x
        C_sel[1, 8] = 1.0  # payload_z

        # 扩维: [A  0; -C_sel  0]
        A_aug = np.zeros((nx + 2, nx + 2))
        A_aug[:nx, :nx] = A
        A_aug[nx:, :nx] = -C_sel

        # 扩维: [B; 0]
        B_aug = np.zeros((nx + 2, nu))
        B_aug[:nx, :] = B

        return A_aug, B_aug

    def _design_Q(self, scale=1.0):
        """设计 Q 矩阵 (12×12)，基于前文实验发现。

        权重原则:
        - 摆角相关状态 (payload_x - drone_x): 高权重 → 抑制摆动
        - 高度跟踪 (payload_z): 高权重
        - 积分器: 中等（太低无效果，太高导致振荡）
        - theta (俯仰): 低权重（不过度限制控制作用）
        """
        Q = np.zeros((12, 12))

        # 原始 10 维状态的权重
        q_diag = np.array([
            0.5,   # drone_x       — 不直接关心
            0.3,   # drone_x_dot
            2.0,   # drone_z       — 高度相关
            0.5,   # drone_z_dot
            3.0,   # theta         — 俯仰角限制
            1.0,   # theta_dot
            10.0,  # payload_x     — ★ 核心: 水平跟踪 + 等效摆角
            3.0,   # payload_x_dot — ★ 阻尼 (实验验证的关键通道)
            20.0,  # payload_z     — ★ 高度精度
            5.0,   # payload_z_dot
        ])

        # 两个积分器权重
        q_int = np.array([8.0, 15.0])  # int_x, int_z

        Q[:10, :10] = np.diag(q_diag * scale)
        Q[10:, 10:] = np.diag(q_int * scale)

        return Q

    def _design_R(self, scale=1.0):
        """设计 R 矩阵 (2×2) — 控制代价。

        力矩代价 >> 推力代价 (力矩容易饱和 ±0.22 Nm)。
        """
        return np.diag([0.005, 2.0]) * scale

    def _solve_lqr(self, A, B, Q, R):
        """求解连续时间代数 Riccati 方程，返回 K(2×12)。"""
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        return K

    def reset_integrators(self):
        """重置积分器（起降阶段调用）。"""
        self.int_x = 0.0
        self.int_z = 0.0

    def update_integrators(self, payload_x_ref, payload_z_ref,
                           payload_x, payload_z, dt, frozen=False):
        """更新积分状态，支持条件积分（抗饱和）。

        frozen=True 时冻结积分器（执行器饱和时调用）。
        """
        if not frozen:
            self.int_x += (payload_x_ref - payload_x) * dt
            self.int_z += (payload_z_ref - payload_z) * dt

    def compute_control(self, state, payload_ref, t=None, dt=0.02, sim=None):
        """计算 LQI 控制输入。

        Args:
            state: 10D 状态向量
            payload_ref: 6D [x_ref, vx_ref, ax_ref, z_ref, vz_ref, az_ref]
            t: 当前时间 (用于判断飞行阶段)
            dt: 积分步长
            sim: 仿真对象 (用于风补偿)

        Returns:
            np.array([thrust, torque])
        """
        px_ref, _, _, pz_ref, _, _ = payload_ref

        drone_x, drone_x_dot, drone_z, drone_z_dot, theta, theta_dot, \
            payload_x, payload_x_dot, payload_z, payload_z_dot = state

        # 判断是否在巡航段 (绷绳飞行中)
        in_cruise = (t is not None and PAYLOAD_LIFT_END < t < DESCENT_START)

        # 进入巡航段时重置积分器
        if in_cruise and t is not None and abs(t - PAYLOAD_LIFT_END - dt) < dt:
            self.reset_integrators()

        # 巡航段用 LQI，起降段用原版 PD
        if in_cruise:
            return self._compute_lqi(state, px_ref, pz_ref, dt, sim, t)
        else:
            return self._compute_pd_fallback(state, payload_ref, t, sim)

    def _compute_lqi(self, state, px_ref, pz_ref, dt, sim, t):
        """LQI 控制律: u = u_eq - K @ (x_aug - x_aug_ref)。"""
        # 构造参考扩维状态 (积分器参考 = 0)
        x_ref_aug = np.zeros(12)
        x_ref_aug[0] = px_ref          # drone_x_ref ≈ payload_x_ref
        x_ref_aug[2] = pz_ref + self.rope_length  # drone_z_ref
        x_ref_aug[6] = px_ref          # payload_x_ref
        x_ref_aug[8] = pz_ref          # payload_z_ref

        # 积分器参考始终为 0 (目标: 误差积分 → 0)
        x_ref_aug[10] = 0.0
        x_ref_aug[11] = 0.0

        # 当前扩维状态
        x_aug = np.zeros(12)
        x_aug[:10] = state
        x_aug[10] = self.int_x
        x_aug[11] = self.int_z

        # LQI 控制律
        u_raw = self.u_eq - self.K @ (x_aug - x_ref_aug)

        # 风前馈补偿
        if sim is not None and t is not None:
            u_raw[0] += WIND_COMPENSATION_GAIN * abs(sim.wind_profile(t))

        # 更新积分器 (条件积分)
        u_sat = np.array([
            np.clip(u_raw[0], 0.0, self.thrust_max),
            np.clip(u_raw[1], -self.torque_max, self.torque_max),
        ])
        frozen = (abs(u_raw[0] - u_sat[0]) > 0.5 or
                  abs(u_raw[1] - u_sat[1]) > 0.01)
        self.update_integrators(px_ref, pz_ref, state[6], state[8], dt, frozen)

        return u_sat

    def _compute_pd_fallback(self, state, payload_ref, t, sim):
        """起降阶段直接调用原版 compute_control (完整的轻拿轻放逻辑)。"""
        drone_ref = sim.drone_reference(t) if sim is not None else payload_ref
        return pd_compute_control(sim, state, drone_ref, payload_ref, t)


# ============================================================================
# 仿真入口
# ============================================================================

def run_simulation_lqi(payload_mass=1.0, wind_profile=None, Q_scale=1.0, R_scale=1.0):
    """使用 LQI 控制器运行完整仿真。

    参数与 main.run_simulation 兼容。
    """
    sim = ContinuousQuadrotorPayloadSim(payload_mass=payload_mass,
                                        wind_profile=wind_profile)
    ctrl = LQIController(payload_mass=payload_mass,
                         Q_scale=Q_scale, R_scale=R_scale)

    dt = 0.02
    t_eval = np.arange(0.0, SIM_END, dt)
    initial_penetration = sim.payload_mass * sim.gravity / sim.ground_stiffness
    static_z = -initial_penetration
    state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                      0.0, 0.0, static_z, 0.0], dtype=float)
    previous_control = np.array([sim.drone_mass * sim.gravity, 0.0])

    state_history, drone_ref_history, payload_ref_history = [], [], []
    control_history, interaction_history = [], []

    for t in t_eval:
        # 参考轨迹
        d_ref = sim.drone_reference(t)
        p_ref = sim.payload_reference(t)
        drone_ref_history.append(d_ref.copy())
        payload_ref_history.append(p_ref.copy())
        state_history.append(state.copy())
        interaction_history.append(sim.interaction_forces(state))

        # 控制计算
        raw_control = ctrl.compute_control(state, p_ref, t, dt, sim)
        control_input = 0.25 * raw_control + 0.75 * previous_control
        previous_control = control_input
        control_history.append(control_input.copy())

        # 积分一步
        solution = solve_ivp(sim.continuous_dynamics, [t, t + dt], state,
                             args=(control_input,), method='RK45',
                             max_step=dt, rtol=1e-5, atol=1e-7)
        state = solution.y[:, -1]

        if state[8] < 0.0 and state[9] < 0.0:
            state[8] = static_z
            state[9] = 0.0

    return (sim, t_eval,
            np.array(state_history),
            np.array(drone_ref_history),
            np.array(payload_ref_history),
            np.array(control_history),
            interaction_history)


# ============================================================================
# 调试入口
# ============================================================================

if __name__ == '__main__':
    print("LQI 控制器自检")
    for mass in [0.5, 1.0, 2.5, 5.0]:
        ctrl = LQIController(payload_mass=mass)
        print(f"  μ={mass/1.5:.2f} (mass={mass}kg): "
              f"K 范数={np.linalg.norm(ctrl.K):.2f}, "
              f"K[0,:6]={ctrl.K[0, :6].round(3)}, "
              f"K[1,:6]={ctrl.K[1, :6].round(3)}")
    print("LQI 控制器初始化通过")
