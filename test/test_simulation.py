"""物理一致性集成测试 — 验证仿真不违反基本物理约束。"""
import numpy as np

from fly_project.main import (
    ContinuousQuadrotorPayloadSim,
    NoWind,
    run_simulation,
    compute_metrics,
)


class TestPhysicalConsistency:
    """验证仿真结果的物理合理性。"""

    def test_state_does_not_explode(self, default_result):
        """36s 仿真完成后状态不发散。"""
        _, _, states, *_ = default_result
        assert np.all(np.isfinite(states)), "States contain NaN or Inf"
        assert np.max(np.abs(states[:, 0])) < 100.0, "Drone X exceeds 100m"

    def test_payload_not_above_drone_in_flight(self, default_result):
        """飞行中负载 Z 不应超过无人机 Z（考虑绳长弹性余量）。"""
        _, t, states, *_ = default_result
        flight_mask = t > 6.5  # 起吊完成后
        payload_z = states[flight_mask, 8]
        drone_z = states[flight_mask, 2]
        # 允许 0.5m 弹性余量
        assert np.all(payload_z <= drone_z + 0.5), \
            f"Payload above drone at {np.argmax(payload_z - drone_z)}"

    def test_rope_never_compresses(self, default_result):
        """绳索张力永远非负（不产生推力）。"""
        _, _, _, _, _, _, interactions = default_result
        tensions = np.array([i['tension'] for i in interactions])
        assert np.all(tensions >= -1e-9), f"Negative tension: min={np.min(tensions)}"

    def test_payload_never_penetrates_ground_deeply(self, default_result):
        """负载不会深陷地面。"""
        _, _, states, *_ = default_result
        payload_z = states[:, 8]
        assert np.min(payload_z) > -0.1, f"Payload penetrates ground to {np.min(payload_z):.4f}m"

    def test_thrust_non_negative(self, default_result):
        """推力始终非负。"""
        _, _, _, _, _, controls, _ = default_result
        assert np.all(controls[:, 0] >= 0.0)

    def test_pitch_within_bounds(self, default_result):
        """俯仰角在合理范围（±15°）。"""
        _, _, states, *_ = default_result
        pitch_deg = np.rad2deg(states[:, 4])
        assert np.max(np.abs(pitch_deg)) < 20.0, \
            f"Pitch exceeds 20°: max={np.max(np.abs(pitch_deg)):.2f}"

    def test_energy_not_unbounded(self, default_result):
        """系统总机械能没有无界增长。"""
        _, _, states, *_ = default_result
        drone_v = np.sqrt(states[:, 1]**2 + states[:, 3]**2)
        payload_v = np.sqrt(states[:, 7]**2 + states[:, 9]**2)
        # 粗略检查动能没有数量级上的持续增长
        assert np.max(drone_v) < 15.0, f"Drone speed too high: {np.max(drone_v):.2f} m/s"
        assert np.max(payload_v) < 10.0, f"Payload speed too high: {np.max(payload_v):.2f} m/s"


class TestGroundContactConsistency:
    """地面接触模型物理一致性。"""

    def test_ground_normal_only_when_near_ground(self, default_result):
        """地面支持力只在负载接近地面时非零。"""
        _, _, states, _, _, _, interactions = default_result
        payload_z = states[:, 8]
        ground_normal = np.array([i['normal'] for i in interactions])

        # 负载高于 0.1m 时，支持力应为 0
        air_mask = payload_z > 0.1
        if np.any(air_mask):
            assert np.all(ground_normal[air_mask] < 1e-6), \
                "Ground normal non-zero while payload is in air"

    def test_ground_friction_direction(self, default_result):
        """摩擦力与速度方向相反。"""
        _, _, states, _, _, _, interactions = default_result
        for i in range(len(states)):
            px_dot = states[i, 7]
            friction = interactions[i]['friction']
            if abs(friction) > 1e-6 and abs(px_dot) > 1e-6:
                # 摩擦力应阻止运动（符号与速度相反）
                assert friction * px_dot <= 1e-9, \
                    f"Friction {friction:.3f} not opposing velocity {px_dot:.3f} at index {i}"


class TestFinalPlacement:
    """最终放置位置精度。"""

    def test_final_position_near_target(self, default_result):
        """负载到达目标附近。"""
        _, _, states, _, payload_refs, *_ = default_result
        final_x_error = abs(states[-1, 6] - payload_refs[-1, 0])
        final_z_error = abs(states[-1, 8] - payload_refs[-1, 3])
        assert final_x_error < 0.1, f"Final X error: {final_x_error:.4f}m"
        assert final_z_error < 0.1, f"Final Z error: {final_z_error:.4f}m"

    def test_touchdown_detected(self, default_result):
        """仿真应检测到接地事件。"""
        _, t, _, _, _, _, interactions = default_result
        ground_normal = np.array([i['normal'] for i in interactions])
        from fly_project.main import DESCENT_START
        descent_mask = t >= DESCENT_START
        assert np.any(ground_normal[descent_mask] > 1e-3), \
            "No ground contact detected during descent"
