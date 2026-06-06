"""基线参数存档 — 2026-05-31 调参前的原始参数和控制策略快照。

此文件记录了 main.py 中所有可调参数的原始值，便于回滚和对比。
在调参过程中请勿修改此文件。
"""

# ============================================================================
# 任务时间参数
# ============================================================================
TASK_TIMING = {
    'TARGET_X': 30.0,
    'ROPE_LENGTH': 3.0,
    'CRUISE_DRONE_HEIGHT': 10.0,
    'CRUISE_PAYLOAD_HEIGHT': 7.0,               # = CRUISE_DRONE_HEIGHT - ROPE_LENGTH

    'ROPE_TAUTEN_END': 2.5,                     # 吊绳拉紧完成时间
    'PAYLOAD_LIFT_END': 6.5,                    # 起吊完成时间
    'MOVE_START': 7.0,                          # 水平移动开始
    'X_ARRIVAL_TIME': 20.0,                     # 水平到达目标
    'DESCENT_START': 20.0,                      # 下降开始
    'DESCENT_END': 34.0,                        # 下降完成
    'SIM_END': 36.5,                            # 仿真结束

    'DESCENT_VELOCITY_LEAD': 0.3,
    'PAYLOAD_FLARE_START_HEIGHT': 1.4,           # (已不再分段flare，保留兼容)
    'FINAL_PAYLOAD_HEIGHT': 0.0,
    'FINAL_DRONE_HEIGHT': 2.9,
}

# ============================================================================
# 风扰动参数 (默认恒定风)
# ============================================================================
WIND_PARAMS = {
    'WIND_DURATION': 3.0,
    'WIND_FORCE': 2.5,
    'WIND_COMPENSATION_GAIN': 0.65,
    # WIND_START ≈ 12.0s, WIND_END ≈ 15.0s (由 MOVE_START + X_ARRIVAL_TIME 中点计算)
}

# ============================================================================
# 物理模型参数
# ============================================================================
PHYSICS_PARAMS = {
    'drone_mass': 1.5,
    'payload_mass': 1.0,                        # 默认值；已支持 run_simulation(payload_mass=...) 覆盖
    'rope_length': 3.0,
    'inertia': 0.015,
    'gravity': 9.81,

    'rope_stiffness': 180.0,
    'rope_damping': 8.0,
    'ground_stiffness': 4000.0,
    'ground_damping': 320.0,
    'friction_coeff': 0.8,
    'surface_damping': 120.0,
}

# ============================================================================
# 主控制器参数 (前馈 + PD + 抗摆)
# ============================================================================
CONTROL_PARAMS = {
    # -- 水平通道 --
    'DRONE_X_KP': 1.6,                          # 水平位置比例增益
    'DRONE_X_KD': 2.4,                          # 水平速度微分增益

    # -- 竖直通道 --
    'DRONE_Z_KP': 10.0,                         # 高度位置比例增益
    'DRONE_Z_KD': 3.4,                          # 高度速度微分增益

    # -- 抗摆 --
    'anti_swing_gain': 2.0,                     # 摆角反馈增益 (水平加速度修正)
    'anti_swing_rate_gain': 1.2,                # 摆角速度反馈增益

    # -- 姿态环 --
    # torque = 0.30*(theta_ref - theta) - 0.09*theta_dot
    #         - 0.025*swing_angle - 0.01*swing_rate
    'attitude_kp': 0.30,                        # 俯仰角比例增益
    'attitude_kd': 0.09,                        # 俯仰角速度阻尼
    'attitude_swing_gain': 0.025,               # 力矩环摆角前馈
    'attitude_swing_rate_gain': 0.01,           # 力矩环摆角速度前馈

    # -- 输入平滑 --
    'control_filter_alpha': 0.3,                # 新值权重 (1-alpha = 旧值权重 0.7)
    'thrust_max': 65.0,
    'torque_max': 0.22,
    'pitch_max_deg': 10.0,

    # -- 质量估计系数 --
    # lifted_ratio 范围 [0, 1], 用于计算 effective_mass
    # 巡航时 payload_mass_ratio 最小为 0.45 (绷绳) 或 0.0 (松绳)
    'min_payload_mass_ratio_taut': 0.45,
}

# ============================================================================
# 起吊阶段专用参数 (near_ground_pickup)
# ============================================================================
PICKUP_PARAMS = {
    # near_ground_pickup 触发条件: drone_x_ref < 1.0 AND payload_z ≤ 1.20 AND drone_z ≥ rope_length - 0.2
    'z_kp_gentle': 0.9,                         # 起吊阶段高度比例增益
    'z_kd_gentle': 0.9,                         # 起吊阶段高度速度增益
    'pickup_speed_ground': 0.08,                # 贴地时最大上升速度
    'pickup_speed_air': 0.18,                   # 离地后最大上升速度
    'pickup_speed_kp': 1.4,                     # 速度误差到加速度的增益
    'gentle_tension_offset': 2.5,               # 张力保护偏置
    'gentle_tension_slope': 3.0,                # 张力保护斜率 (× payload_z)
    'tension_excess_kd': 0.18,                  # 张力超限减速增益
    'payload_z_dot_limit': 0.35,               # 负载上升速度阈值
    'payload_z_dot_kd': 1.1,                    # 负载速度超限减速增益
    'z_acc_min': -1.2,                          # 起吊竖直加速度下限
    'z_acc_max': 0.5,                           # 起吊竖直加速度上限
}

# ============================================================================
# 制动下降参数
# ============================================================================
DESCENT_PARAMS = {
    'TERMINAL_BRAKE_ACCEL': 0.42,
    'MAX_DESCENT_SPEED': 2.25,
    'TOUCHDOWN_HEIGHT_BUFFER': 0.015,
    'PAYLOAD_BRAKE_KD': 11.0,
    'MAX_TERMINAL_Z_ACC': 6.5,
    'z_acc_min_descent': -1.8,
}

# ============================================================================
# 控制策略说明 (文本)
# ============================================================================
CONTROL_STRATEGY = """
控制策略概览 (基线版本 2026-05-31)
====================================

1. 轨迹规划
   - 五次多项式 smooth_polynomial(t, t0, t1, v0, v1)
   - 位置: 10τ³ - 15τ⁴ + 6τ⁵
   - 保证起止点速度/加速度为零

2. 水平控制 (X)
   - 加速度命令 = 参考加速度前馈
                + Kp * (x_ref - x_actual)
                + Kd * (vx_ref - vx_actual)
                - wind_compensation * wind_force / drone_mass     [if t is not None]
                - anti_swing_gain * swing_angle                   [if rope taut]
                - anti_swing_rate_gain * swing_rate               [if rope taut]

3. 竖直控制 (Z)
   - 巡航/运输阶段:
       加速度命令 = 参考加速度前馈
                  + Kp * (z_ref - z_actual)
                  + Kd * (vz_ref - vz_actual)
   - 起吊阶段 (near_ground_pickup):
       使用更小增益 + 速度限制 + 张力保护逻辑
   - 下降阶段 (t >= DESCENT_START):
       加入终端制动: PAYLOAD_BRAKE_KD * max(0, desired_vz - actual_vz)

4. 推力分配
   - effective_mass = drone_mass + payload_mass * payload_mass_ratio
   - payload_mass_ratio: 起吊时=1.0, 巡航时=max(lifted_ratio, 0.45 if taut else 0.0)
   - thrust = effective_mass * (gravity + z_acc_cmd) / max(cosθ, 0.5)

5. 姿态控制
   - theta_ref = clamp(x_acc_cmd / gravity, ±10°)
   - torque = 0.30*(theta_ref - theta) - 0.09*theta_dot
            - 0.025*swing_angle - 0.01*swing_rate

6. 输入平滑与限幅
   - control = 0.3*raw + 0.7*previous
   - thrust ∈ [0, 65] N
   - torque ∈ [-0.22, 0.22] N·m

7. 已知局限
   - 所有增益为固定值，不随质量变化
   - 无积分环节 (避免起吊/接地切换时积分饱和)
   - 轻载(0.5kg)时摆角失控 (26.7°, 末端误差 3.5m)
   - 重载(5.0kg)时跟踪滞后 (22.9°)
   - 强风(5.0N)时摆角超限 (28.5°)
   - 风补系数 0.65 偏低
"""

# ============================================================================
# 标称性能基线 (1.0kg + 恒定风 2.5N)
# ============================================================================
BASELINE_METRICS = {
    'peak_transport_swing_deg': 11.07,
    'placement_window_peak_swing_deg': 0.00,
    'max_payload_x_tracking_error_m': 0.431,
    'rms_payload_x_tracking_error_m': 0.134,
    'max_payload_z_tracking_error_m': None,     # 未记录
    'final_payload_x_error_m': 0.047,
    'final_payload_z_error_m': -0.0025,
    'first_contact_payload_speed_mps': 0.134,
    'max_rope_tension_n': 19.75,
    'max_pitch_deg': None,                      # 未记录
    'max_thrust_n': None,                       # 未记录
    'max_torque_nm': None,                      # 未记录
}
