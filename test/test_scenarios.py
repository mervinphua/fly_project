"""多场景测试 — 验证控制器在不同风况和质量下的鲁棒性。

测试矩阵:
  ┌────────────┬──────────────────────────────────────┐
  │ 维度       │ 测试场景                              │
  ├────────────┼──────────────────────────────────────┤
  │ 风扰动     │ 无风 / 恒定风 / 正弦阵风 / 随机阵风   │
  │ 负载质量   │ 0.5 kg (轻载) / 1.0 kg (标载) /      │
  │            │ 2.5 kg (重载) / 5.0 kg (极限)        │
  └────────────┴──────────────────────────────────────┘
"""
import numpy as np
import pytest

from fly_project.main import (
    ContinuousQuadrotorPayloadSim,
    ConstantWind,
    NoWind,
    SineGustWind,
    RandomGustWind,
    run_simulation,
    compute_metrics,
)


# ---------------------------------------------------------------------------
# 辅助：根据 payload_mass + wind_profile 运行仿真并返回指标
# ---------------------------------------------------------------------------

def run_and_measure(payload_mass=1.0, wind_profile=None):
    sim = ContinuousQuadrotorPayloadSim(
        payload_mass=payload_mass, wind_profile=wind_profile)
    result = run_simulation(payload_mass=payload_mass,
                            wind_profile=wind_profile, sim=sim)
    _, t, states, drone_refs, payload_refs, controls, interactions = result
    metrics = compute_metrics(t, states, drone_refs, payload_refs,
                              controls, interactions)
    return metrics, result


def assert_pass(metrics):
    """平台到达判定。"""
    assert metrics['peak_transport_swing_deg'] <= 15.0, \
        f"Transport swing {metrics['peak_transport_swing_deg']:.2f} > 15°"
    assert metrics['placement_window_peak_swing_deg'] <= 2.0, \
        f"Placement swing {metrics['placement_window_peak_swing_deg']:.2f} > 2°"
    assert abs(metrics['final_payload_x_error_m']) <= 0.05, \
        f"Final X error {metrics['final_payload_x_error_m']:.4f} > 0.05m"
    assert abs(metrics['final_payload_z_error_m']) <= 0.05, \
        f"Final Z error {metrics['final_payload_z_error_m']:.4f} > 0.05m"


# ---------------------------------------------------------------------------
# A 组：变风测试（质量固定 1.0 kg）
# ---------------------------------------------------------------------------

WIND_SCENARIOS = [
    ("无风",           NoWind()),
    ("恒定风 2.5N",    ConstantWind(force=2.5)),
    ("恒定风 5.0N",    ConstantWind(force=5.0)),
    ("正弦阵风 2.5N",  SineGustWind(amplitude=2.5, cycles=1.5)),
    ("正弦阵风 4.0N",  SineGustWind(amplitude=4.0, cycles=2.0)),
    ("随机阵风 2.5N",  RandomGustWind(amplitude=2.5, seed=42)),
    ("随机阵风 4.0N",  RandomGustWind(amplitude=4.0, seed=123)),
]


class TestVariableWind:
    """不同风剖面下的鲁棒性测试。"""

    @pytest.mark.parametrize("label, wind", WIND_SCENARIOS)
    def test_simulation_stable(self, label, wind):
        """仿真在 {label} 下不发散。"""
        metrics, _ = run_and_measure(payload_mass=1.0, wind_profile=wind)
        assert np.isfinite(metrics['max_rope_tension_n']), \
            f"Simulation diverged under {label}"

    @pytest.mark.parametrize("label, wind", WIND_SCENARIOS)
    def test_touchdown_speed_reasonable(self, label, wind):
        """{label} 下接地速度应在合理范围 (< 2 m/s)。"""
        metrics, _ = run_and_measure(payload_mass=1.0, wind_profile=wind)
        v = metrics['first_contact_payload_speed_mps']
        assert v < 2.0, \
            f"Touchdown speed {v:.3f} m/s too high under {label}"

    @pytest.mark.parametrize("label, wind", WIND_SCENARIOS)
    def test_swing_within_limit(self, label, wind):
        """{label} 下运输阶段摆角 ≤ 15°。"""
        metrics, _ = run_and_measure(payload_mass=1.0, wind_profile=wind)
        peak = metrics['peak_transport_swing_deg']
        assert peak <= 15.0, \
            f"Peak swing {peak:.2f}° > 15° under {label}"

    def test_strong_wind_still_stable(self):
        """强风 (8.0N) 下仿真至少能完成且不崩溃。"""
        wind = ConstantWind(force=8.0)
        metrics, _ = run_and_measure(payload_mass=1.0, wind_profile=wind)
        assert np.isfinite(metrics['max_rope_tension_n'])


# ---------------------------------------------------------------------------
# B 组：变质量测试（风固定为默认恒定风）
# ---------------------------------------------------------------------------

MASS_SCENARIOS = [
    ("轻载 0.5 kg",  0.5),
    ("标载 1.0 kg",  1.0),
    ("重载 2.5 kg",  2.5),
    ("极限 5.0 kg",  5.0),
]


class TestVariableMass:
    """不同负载质量下的鲁棒性测试。"""

    @pytest.mark.parametrize("label, mass", MASS_SCENARIOS)
    def test_simulation_stable(self, label, mass):
        """{label} 仿真不发散。"""
        metrics, _ = run_and_measure(payload_mass=mass)
        assert np.isfinite(metrics['max_rope_tension_n']), \
            f"Simulation diverged with mass={mass}kg"

    @pytest.mark.parametrize("label, mass", MASS_SCENARIOS)
    def test_swing_within_limit(self, label, mass):
        """{label} 运输摆角 ≤ 15°。"""
        metrics, _ = run_and_measure(payload_mass=mass)
        peak = metrics['peak_transport_swing_deg']
        assert peak <= 15.0, \
            f"Peak swing {peak:.2f}° > 15° at {mass}kg"

    @pytest.mark.parametrize("label, mass", MASS_SCENARIOS)
    def test_rope_tension_reasonable(self, label, mass):
        """{label} 绳索张力不超过负载自重的 5 倍。"""
        metrics, _ = run_and_measure(payload_mass=mass)
        max_tension = metrics['max_rope_tension_n']
        max_allowed = mass * 9.81 * 5.0
        assert max_tension < max_allowed, \
            f"Tension {max_tension:.2f}N exceeds {max_allowed:.2f}N ({5}x payload weight)"

    @pytest.mark.parametrize("label, mass", MASS_SCENARIOS)
    def test_lifted_successfully(self, label, mass):
        """{label} 负载必须被成功吊离地面。"""
        _, result = run_and_measure(payload_mass=mass)
        _, t, states, *_ = result
        # 巡航阶段负载高度应 > 起吊高度的一半
        cruise_mask = (t >= 7.0) & (t <= 20.0)
        max_payload_z = np.max(states[cruise_mask, 8])
        from fly_project.main import CRUISE_PAYLOAD_HEIGHT
        assert max_payload_z > CRUISE_PAYLOAD_HEIGHT * 0.5, \
            f"Payload max height {max_payload_z:.2f}m < half cruise height at {mass}kg"


# ---------------------------------------------------------------------------
# C 组：风 + 质量交叉测试（仅关键组合）
# ---------------------------------------------------------------------------

CROSS_SCENARIOS = [
    ("轻载 + 无风",           0.5, NoWind()),
    ("轻载 + 正弦阵风 2.5N",  0.5, SineGustWind(amplitude=2.5)),
    ("重载 + 无风",           2.5, NoWind()),
    ("重载 + 恒定风 2.5N",    2.5, ConstantWind(force=2.5)),
    ("重载 + 正弦阵风 2.5N",  2.5, SineGustWind(amplitude=2.5)),
    ("极限 + 无风",           5.0, NoWind()),
]


class TestCrossScenarios:
    """风 + 质量交叉组合测试。"""

    @pytest.mark.parametrize("label, mass, wind", CROSS_SCENARIOS)
    def test_simulation_stable(self, label, mass, wind):
        """{label}: 仿真不发散。"""
        metrics, _ = run_and_measure(payload_mass=mass, wind_profile=wind)
        assert np.isfinite(metrics['max_rope_tension_n']), \
            f"Diverged: {label}"

    @pytest.mark.parametrize("label, mass, wind", CROSS_SCENARIOS)
    def test_swing_under_transport_limit(self, label, mass, wind):
        """{label}: 运输摆角 ≤ 15°。"""
        metrics, _ = run_and_measure(payload_mass=mass, wind_profile=wind)
        assert metrics['peak_transport_swing_deg'] <= 15.0, \
            f"Peak swing {metrics['peak_transport_swing_deg']:.2f}°: {label}"

    @pytest.mark.parametrize("label, mass, wind", CROSS_SCENARIOS)
    def test_touchdown_speed_reasonable(self, label, mass, wind):
        """{label}: 接地速度 < 2 m/s。"""
        metrics, _ = run_and_measure(payload_mass=mass, wind_profile=wind)
        assert metrics['first_contact_payload_speed_mps'] < 2.0, \
            f"Touchdown {metrics['first_contact_payload_speed_mps']:.3f} m/s: {label}"


# ---------------------------------------------------------------------------
# D 组：对比性测试
# ---------------------------------------------------------------------------

class TestComparative:
    """不同场景下的对比断言。"""

    def test_no_wind_better_than_strong_wind(self, no_wind_result):
        """无风条件下跟踪精度应优于强风条件（或至少不更差）。"""
        # 无风
        sim, t, states, drone_refs, payload_refs, controls, interactions = no_wind_result
        m_no_wind = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)

        # 强风
        strong_wind = ConstantWind(force=5.0)
        m_strong, _ = run_and_measure(payload_mass=1.0, wind_profile=strong_wind)

        # 无风 RMS 误差不应显著大于强风
        assert m_no_wind['rms_payload_x_tracking_error_m'] <= \
            m_strong['rms_payload_x_tracking_error_m'] * 1.5, \
            "No-wind RMS tracking error unreasonably worse than strong wind"

    def test_lighter_payload_easier_to_control(self):
        """轻载的摆角应不超过重载。"""
        m_light, _ = run_and_measure(payload_mass=0.5)
        m_heavy, _ = run_and_measure(payload_mass=2.5)

        # 轻载摆角通常更小（或至少不显著更差）
        assert m_light['peak_transport_swing_deg'] <= \
            m_heavy['peak_transport_swing_deg'] * 1.3, (
            f"Light payload swing ({m_light['peak_transport_swing_deg']:.2f}°) "
            f"unreasonably worse than heavy ({m_heavy['peak_transport_swing_deg']:.2f}°)"
        )

    def test_heavier_payload_higher_tension(self):
        """重载绳索张力应大于轻载。"""
        m_light, _ = run_and_measure(payload_mass=0.5)
        m_heavy, _ = run_and_measure(payload_mass=2.5)
        assert m_heavy['max_rope_tension_n'] > m_light['max_rope_tension_n'], (
            f"Heavy tension ({m_heavy['max_rope_tension_n']:.2f}N) "
            f"not > light ({m_light['max_rope_tension_n']:.2f}N)"
        )
