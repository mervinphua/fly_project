"""快速调试: 测试不同 anti_swing 组合在 0.5kg 上的效果。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fly_project.main import *
import numpy as np

print("anti_swing_gain vs anti_swing_rate_gain 对 0.5kg 摆角的影响")
print("=" * 70)
print(f"{'anti_swing':>12} {'anti_rate':>10} {'摆角°':>8} {'RMS_X':>8} {'末端X':>8} {'张力':>8}")
print("-" * 70)

for as_gain in [0.0, 0.5, 1.0, 1.5, 2.0]:
    for asr_gain in [2.0, 3.0, 4.0, 5.0]:
        sim = ContinuousQuadrotorPayloadSim(payload_mass=0.5)
        sim.anti_swing_gain = as_gain
        sim.anti_swing_rate_gain = asr_gain
        # 同时覆盖自适应增益为手动值
        sim.kp_x = 2.0
        sim.kd_x = 3.0
        sim.wind_comp_gain = 0.95
        sim.att_swing_gain = 0.025 * as_gain / 2.0
        sim.att_swing_rate_gain = 0.01 * asr_gain / 1.2

        try:
            r = run_simulation(payload_mass=0.5, sim=sim)
            m = compute_metrics(r[1], r[2], r[3], r[4], r[5], r[6])
            swing = m['peak_transport_swing_deg']
            rms = m['rms_payload_x_tracking_error_m']
            fx = m['final_payload_x_error_m']
            tension = m['max_rope_tension_n']
            mark = ' ★' if swing < 15 else ''
            print(f"{as_gain:>12.1f} {asr_gain:>10.1f} {swing:>8.2f}{mark} {rms:>8.3f} {fx:>8.3f} {tension:>8.1f}")
        except Exception as e:
            print(f"{as_gain:>12.1f} {asr_gain:>10.1f} {'ERR':>8} — {e}")

print("\n基线: 摆角=26.69°  anti_swing=2.0  anti_rate=1.2")
