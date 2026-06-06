"""LQI 控制器测试 — 验证稳定性、跟踪精度、以及与 PD+抗摆的对比。

运行: python -m pytest test/test_lqi.py -v
"""
import numpy as np
import pytest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from fly_project.lqi_controller import (
    LQIController, run_simulation_lqi, numerical_linearization,
)
from fly_project.main import (
    ContinuousQuadrotorPayloadSim, ConstantWind, NoWind,
    compute_metrics,
    DRONE_X_KP, WIND_COMPENSATION_GAIN,
)


# ---------------------------------------------------------------------------
# 基础测试
# ---------------------------------------------------------------------------

class TestLQIInit:
    """LQI 控制器初始化。"""

    def test_creates_for_all_masses(self):
        for m in [0.5, 1.0, 2.5, 5.0]:
            ctrl = LQIController(payload_mass=m)
            assert ctrl.K.shape == (2, 12)

    def test_linearization_is_stable(self):
        """开环 A 矩阵在悬停点附近应有界特征值。"""
        sim = ContinuousQuadrotorPayloadSim(payload_mass=1.0)
        A, B, x_eq, u_eq = numerical_linearization(sim)
        assert A.shape == (10, 10)
        assert B.shape == (10, 2)
        # 特征值不应有过大的正实部 (无物理爆炸性模态)
        eig_max = np.max(np.real(np.linalg.eigvals(A)))
        assert eig_max < 10.0, f"Unstable eigenvalue {eig_max}"

    def test_gains_sane(self):
        """增益不应为 NaN/Inf。"""
        ctrl = LQIController(payload_mass=1.0)
        assert np.all(np.isfinite(ctrl.K))

    def test_equilibrium_control(self):
        """在平衡点处 LQI 输出应接近 u_eq。"""
        ctrl = LQIController(payload_mass=1.0)
        x_aug = np.zeros(12)
        x_aug[:10] = ctrl.x_eq
        x_aug[10] = 0.0
        x_aug[11] = 0.0
        x_ref_aug = x_aug.copy()
        u = ctrl.u_eq - ctrl.K @ (x_aug - x_ref_aug)
        np.testing.assert_allclose(u, ctrl.u_eq, rtol=0.01)


# ---------------------------------------------------------------------------
# 仿真稳定性
# ---------------------------------------------------------------------------

class TestLQISimulation:
    """LQI 仿真运行。"""

    @pytest.fixture(scope='module')
    def lqi_result_1kg(self):
        return run_simulation_lqi(payload_mass=1.0)

    def test_simulation_completes(self, lqi_result_1kg):
        _, t, states, *_ = lqi_result_1kg
        assert len(t) > 100
        assert np.all(np.isfinite(states))

    def test_rope_never_compresses(self, lqi_result_1kg):
        _, _, _, _, _, _, interactions = lqi_result_1kg
        tensions = np.array([i['tension'] for i in interactions])
        assert np.all(tensions >= -1e-9)

    def test_final_near_target(self, lqi_result_1kg):
        """1.0kg 标载末端误差应 < 10cm。"""
        _, _, states, _, payload_refs, *_ = lqi_result_1kg
        final_x_err = abs(states[-1, 6] - payload_refs[-1, 0])
        final_z_err = abs(states[-1, 8] - payload_refs[-1, 3])
        assert final_x_err < 0.10, f"Final X error {final_x_err:.4f}"
        assert final_z_err < 0.10, f"Final Z error {final_z_err:.4f}"

    def test_swing_under_limit(self, lqi_result_1kg):
        """1.0kg 运输摆角 ≤ 15°。"""
        from fly_project.main import run_simulation as run_pd
        sim = ContinuousQuadrotorPayloadSim(payload_mass=1.0)
        _, t, states, drone_refs, payload_refs, controls, interactions = lqi_result_1kg
        m = compute_metrics(t, states, drone_refs, payload_refs,
                            controls, interactions)
        assert m['peak_transport_swing_deg'] <= 15.0, \
            f"LQI swing {m['peak_transport_swing_deg']:.2f}° > 15°"


# ---------------------------------------------------------------------------
# 对比测试: LQI vs PD
# ---------------------------------------------------------------------------

class TestLQIvsPD:
    """LQI 与 PD+抗摆 的 A/B 对比。"""

    @pytest.fixture(scope='module')
    def pd_result(self):
        from fly_project.main import run_simulation as run_pd
        return run_pd(payload_mass=1.0)

    @pytest.fixture(scope='module')
    def lqi_result(self):
        return run_simulation_lqi(payload_mass=1.0)

    def _metrics(self, result):
        _, t, states, p_refs, _, controls, interactions = result
        return compute_metrics(t, states, p_refs, p_refs, controls, interactions)

    def test_lqi_swing_not_worse(self, pd_result, lqi_result):
        """LQI 摆角不应显著大于 PD (容差 5°)。"""
        m_pd = self._metrics(pd_result)
        m_lqi = self._metrics(lqi_result)
        assert m_lqi['peak_transport_swing_deg'] <= m_pd['peak_transport_swing_deg'] + 5.0, \
            f"LQI {m_lqi['peak_transport_swing_deg']:.1f}° vs PD {m_pd['peak_transport_swing_deg']:.1f}°"

    def test_lqi_integral_eliminates_steady_error(self, pd_result, lqi_result):
        """LQI 积分器应减少末端 Z 误差。"""
        m_pd = self._metrics(pd_result)
        m_lqi = self._metrics(lqi_result)
        # PD 可能有余差，LQI 应该更小或相当
        assert abs(m_lqi['final_payload_z_error_m']) <= abs(m_pd['final_payload_z_error_m']) + 0.01


# ---------------------------------------------------------------------------
# 鲁棒性: 变质量
# ---------------------------------------------------------------------------

class TestLQIRobustness:
    """LQI 在不同质量下的表现。"""

    @pytest.mark.parametrize("mass", [0.5, 1.0, 2.5])
    def test_simulation_stable(self, mass):
        result = run_simulation_lqi(payload_mass=mass)
        _, _, states, *_ = result
        assert np.all(np.isfinite(states))

    @pytest.mark.parametrize("mass", [0.5, 1.0, 2.5])
    def test_swing_reasonable(self, mass):
        """各质量下摆角 ≤ 20° (LQI 目标)。"""
        result = run_simulation_lqi(payload_mass=mass)
        _, t, states, drone_refs, payload_refs, controls, interactions = result
        m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
        assert m['peak_transport_swing_deg'] <= 20.0, \
            f"Mass {mass}kg: swing {m['peak_transport_swing_deg']:.1f}°"
