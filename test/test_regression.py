"""回归测试 — 确保代码改动不会导致性能指标显著劣化。"""
import numpy as np

from fly_project.main import run_simulation, compute_metrics


# 当前版本的性能基线（允许一定浮动范围的软约束）
BASELINE = {
    'peak_transport_swing_deg':       (0.0, 18.0),
    'placement_window_peak_swing_deg': (0.0, 3.0),
    'max_payload_x_tracking_error_m':  (0.0, 0.7),
    'final_payload_x_error_m':         (-0.10, 0.10),
    'final_payload_z_error_m':         (-0.10, 0.10),
    'first_contact_payload_speed_mps': (0.0, 1.5),
    'max_rope_tension_n':              (0.0, 35.0),
    'max_descent_payload_speed_mps':   (0.0, 3.0),
}


class TestRegression:
    """基准性能回归测试。"""

    def test_all_metrics_within_bounds(self, default_result):
        sim, t, states, drone_refs, payload_refs, controls, interactions = default_result
        m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)

        failures = []
        for key, (low, high) in BASELINE.items():
            if key in m:
                val = m[key]
                if not (low <= val <= high):
                    failures.append(f"  {key}: {val:.4f} (expected [{low}, {high}])")

        assert not failures, "Regression detected:\n" + "\n".join(failures)

    def test_peak_swing_under_limit(self, default_result):
        """运输阶段最大摆角不超过 18°。"""
        sim, t, states, drone_refs, payload_refs, controls, interactions = default_result
        m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
        assert m['peak_transport_swing_deg'] <= 18.0

    def test_placement_window_swing_under_limit(self, default_result):
        """放置窗口最大摆角不超过 3°。"""
        sim, t, states, drone_refs, payload_refs, controls, interactions = default_result
        m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
        assert m['placement_window_peak_swing_deg'] <= 3.0

    def test_touchdown_speed_reasonable(self, default_result):
        """接地前下降速度 < 1.5 m/s（轻拿轻放）。"""
        sim, t, states, drone_refs, payload_refs, controls, interactions = default_result
        m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
        v = m['first_contact_payload_speed_mps']
        assert v < 1.5, f"Touchdown approach speed {v:.3f} m/s too high"
