"""工具函数单元测试 — 验证 wind_disturbance, smooth_polynomial, terminal_descent_speed 等纯函数。"""
import numpy as np
import pytest

from fly_project.main import (
    wind_disturbance,
    smooth_polynomial,
    terminal_descent_speed,
    NoWind,
    ConstantWind,
    SineGustWind,
    RandomGustWind,
    make_wind_profile,
    WIND_START,
    WIND_END,
    WIND_FORCE,
    ContinuousQuadrotorPayloadSim,
)


# ---------------------------------------------------------------------------
# WindProfile 类测试
# ---------------------------------------------------------------------------

class TestWindProfiles:
    """风剖面类的正确性测试。"""

    def test_no_wind_always_zero(self):
        w = NoWind()
        for t in [0.0, 5.0, 12.0, 30.0]:
            assert w(t) == 0.0

    def test_constant_wind_before_window(self):
        w = ConstantWind(force=2.5, t_start=12.0, t_end=15.0)
        assert w(10.0) == 0.0
        assert w(12.0) == 0.0  # 边界不包含

    def test_constant_wind_during_window(self):
        w = ConstantWind(force=3.0, t_start=12.0, t_end=15.0)
        assert w(13.5) == 3.0

    def test_constant_wind_after_window(self):
        w = ConstantWind(force=2.5, t_start=12.0, t_end=15.0)
        assert w(16.0) == 0.0

    def test_sine_gust_zero_at_edges(self):
        w = SineGustWind(amplitude=3.0, t_start=10.0, t_end=14.0)
        assert w(10.0) == 0.0
        assert w(14.0) == 0.0

    def test_sine_gust_within_amplitude(self):
        w = SineGustWind(amplitude=2.5, t_start=10.0, t_end=14.0, cycles=2)
        times = np.linspace(10.0, 14.0, 200)
        values = [w(t) for t in times]
        assert max(values) <= 2.5 + 1e-9
        assert min(values) >= -2.5 - 1e-9
        # 应该至少有一次正和一次负
        assert max(values) > 0.1
        assert min(values) < -0.1

    def test_random_gust_reproducible(self):
        w1 = RandomGustWind(amplitude=2.0, t_start=10.0, t_end=14.0, seed=42)
        w2 = RandomGustWind(amplitude=2.0, t_start=10.0, t_end=14.0, seed=42)
        for t in np.linspace(10.1, 13.9, 20):
            assert w1(t) == w2(t), f"Mismatch at t={t}"

    def test_random_gust_zero_at_edges(self):
        w = RandomGustWind(amplitude=2.0, t_start=10.0, t_end=14.0, seed=1)
        assert w(10.0) == 0.0
        assert w(14.0) == 0.0

    def test_make_wind_profile_factory(self):
        w = make_wind_profile('constant', force=3.0, t_start=5.0, t_end=8.0)
        assert isinstance(w, ConstantWind)
        assert w(6.0) == 3.0

    def test_make_wind_profile_invalid(self):
        with pytest.raises(ValueError):
            make_wind_profile('typhoon')


# ---------------------------------------------------------------------------
# wind_disturbance 向后兼容测试
# ---------------------------------------------------------------------------

class TestWindDisturbanceLegacy:
    """验证 wind_disturbance 函数行为与原有硬编码一致。"""

    def test_no_wind_before_window(self):
        assert wind_disturbance(10.0) == 0.0

    def test_wind_during_default_window(self):
        mid = 0.5 * (WIND_START + WIND_END)
        assert wind_disturbance(mid) == WIND_FORCE

    def test_no_wind_after_window(self):
        assert wind_disturbance(16.0) == 0.0


# ---------------------------------------------------------------------------
# smooth_polynomial 测试
# ---------------------------------------------------------------------------

class TestSmoothPolynomial:
    """五次多项式轨迹生成正确性。"""

    def test_start_boundary(self):
        pos, vel, acc = smooth_polynomial(0.0, 0.0, 5.0, 0.0, 10.0)
        assert pos == pytest.approx(0.0)
        assert vel == pytest.approx(0.0)
        assert acc == pytest.approx(0.0)

    def test_end_boundary(self):
        pos, vel, acc = smooth_polynomial(5.0, 0.0, 5.0, 0.0, 10.0)
        assert pos == pytest.approx(10.0)
        assert vel == pytest.approx(0.0)
        assert acc == pytest.approx(0.0)

    def test_before_start_returns_start(self):
        pos, vel, acc = smooth_polynomial(-1.0, 0.0, 5.0, 2.0, 10.0)
        assert pos == pytest.approx(2.0)
        assert vel == pytest.approx(0.0)

    def test_after_end_returns_end(self):
        pos, vel, acc = smooth_polynomial(10.0, 0.0, 5.0, 2.0, 10.0)
        assert pos == pytest.approx(10.0)
        assert vel == pytest.approx(0.0)

    def test_position_monotonic(self):
        """验证位置单调递增（当 end_value > start_value 时）。"""
        positions = [
            smooth_polynomial(t, 0.0, 5.0, 0.0, 10.0)[0]
            for t in np.linspace(0.0, 5.0, 100)
        ]
        diffs = np.diff(positions)
        assert np.all(diffs >= -1e-12), f"Non-monotonic at index {np.argmin(diffs)}"


# ---------------------------------------------------------------------------
# terminal_descent_speed 测试
# ---------------------------------------------------------------------------

class TestTerminalDescentSpeed:
    """制动下降速度限制正确性。"""

    def test_decreases_with_height(self):
        v_high = terminal_descent_speed(3.0)
        v_low = terminal_descent_speed(0.5)
        assert v_low < v_high

    def test_near_zero_at_touchdown_buffer(self):
        v = terminal_descent_speed(0.015)  # TOUCHDOWN_HEIGHT_BUFFER
        assert v < 0.01

    def test_capped_at_max(self):
        v = terminal_descent_speed(100.0)
        from fly_project.main import MAX_DESCENT_SPEED
        assert v == pytest.approx(MAX_DESCENT_SPEED)

    def test_non_negative(self):
        for h in [0.0, 0.01, 0.1, 1.0, 5.0, 10.0]:
            assert terminal_descent_speed(h) >= 0.0


# ---------------------------------------------------------------------------
# ContinuousQuadrotorPayloadSim 初始化测试
# ---------------------------------------------------------------------------

class TestSimInit:
    """仿真对象构造测试。"""

    def test_default_payload_mass(self):
        sim = ContinuousQuadrotorPayloadSim()
        assert sim.payload_mass == 1.0

    def test_custom_payload_mass(self):
        sim = ContinuousQuadrotorPayloadSim(payload_mass=2.5)
        assert sim.payload_mass == 2.5

    def test_default_wind_is_constant(self):
        sim = ContinuousQuadrotorPayloadSim()
        from fly_project.main import _default_wind_profile
        assert sim.wind_profile is _default_wind_profile

    def test_custom_wind_override(self):
        no_wind = NoWind()
        sim = ContinuousQuadrotorPayloadSim(wind_profile=no_wind)
        assert sim.wind_profile is no_wind
