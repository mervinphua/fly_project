"""快速验证自适应增益效果。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from fly_project.main import (
    ContinuousQuadrotorPayloadSim, ConstantWind,
    run_simulation, compute_metrics,
)

print("自适应增益验证")
print("=" * 60)

# 三个失败场景
scenarios = [
    ("轻载 0.5kg", 0.5, None),
    ("重载 5.0kg", 5.0, None),
    ("强风 5.0N", 1.0, ConstantWind(force=5.0)),
]

baseline_swing = {0.5: 26.69, 5.0: 22.86, "wind": 28.49}

for label, mass, wind in scenarios:
    sim = ContinuousQuadrotorPayloadSim(payload_mass=mass, wind_profile=wind)
    key = mass if wind is None else "wind"
    bl = baseline_swing[key]

    print(f"\n{label}:")
    print(f"  自适应增益: anti_swing={sim.anti_swing_gain:.2f}  "
          f"anti_swing_rate={sim.anti_swing_rate_gain:.2f}  "
          f"kp_x={sim.kp_x:.2f}  kd_x={sim.kd_x:.2f}  "
          f"wind_comp={sim.wind_comp_gain:.2f}  "
          f"att_sw={sim.att_swing_gain:.4f}  min_ratio={sim.min_mass_ratio:.3f}")

    result = run_simulation(payload_mass=mass, wind_profile=wind, sim=sim)
    _, t, states, drone_refs, payload_refs, controls, interactions = result
    m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)

    swing = m['peak_transport_swing_deg']
    improvement = (bl - swing) / bl * 100
    status = "✅ PASS" if swing <= 15.0 else "❌ FAIL"

    print(f"  摆角: {swing:.2f}deg (基线 {bl:.1f}deg, 改进 {improvement:+.1f}%)  {status}")
    print(f"  RMS_X: {m['rms_payload_x_tracking_error_m']:.3f}m  "
          f"末端: ({m['final_payload_x_error_m']:.4f}, {m['final_payload_z_error_m']:.4f})m  "
          f"接地v: {m['first_contact_payload_speed_mps']:.3f}m/s  "
          f"张力: {m['max_rope_tension_n']:.1f}N")

print("\n" + "=" * 60)
