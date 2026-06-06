"""控制器参数扫描调优脚本 (v2 — 基于模块级变量修改)。

工作流:
  1. 先评估基线参数得分
  2. 遍历搜索空间，修改 fly_project.main 的模块级变量
  3. 在失败场景上评估，计算加权得分
  4. 输出最优参数及改进幅度

用法:
  python test/tune_controller.py              # 粗搜索 (推荐先跑)
  python test/tune_controller.py --fine       # 精搜索 (基于粗搜索结果)
"""
import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import matplotlib
if os.environ.get('FLY_PROJECT_HEADLESS', '1') == '1':
    matplotlib.use('Agg')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from fly_project.main import (
    ContinuousQuadrotorPayloadSim, ConstantWind,
    run_simulation, compute_metrics,
)

# 通过 sys.modules 获取真正的 main 模块引用 (避免 __init__.py 中 from .main import main 的遮蔽)
import sys as _sys
M = _sys.modules['fly_project.main']

# 记录基线值
_BL = {
    'DRONE_X_KP': M.DRONE_X_KP,
    'DRONE_X_KD': M.DRONE_X_KD,
    'WIND_COMPENSATION_GAIN': M.WIND_COMPENSATION_GAIN,
    'ATTITUDE_SWING_GAIN': M.ATTITUDE_SWING_GAIN,
    'ATTITUDE_SWING_RATE_GAIN': M.ATTITUDE_SWING_RATE_GAIN,
    'MIN_PAYLOAD_MASS_RATIO_TAUT': M.MIN_PAYLOAD_MASS_RATIO_TAUT,
}

# ============================================================================
# 搜索空间
# ============================================================================

SEARCH_SPACE_COARSE = {
    'anti_swing_gain':          [2.0, 4.0, 6.0, 8.0, 10.0],
    'anti_swing_rate_gain':     [1.2, 2.0, 3.0, 4.0, 5.0],
    'DRONE_X_KP':               [1.6, 2.5, 3.5, 5.0],
    'DRONE_X_KD':               [2.4, 3.5, 5.0, 7.0],
    'WIND_COMPENSATION_GAIN':   [0.65, 0.85, 1.0, 1.2],
    'ATTITUDE_SWING_GAIN':      [0.025, 0.05, 0.075, 0.10],
    'ATTITUDE_SWING_RATE_GAIN': [0.01, 0.02, 0.03, 0.05],
    'MIN_PAYLOAD_MASS_RATIO_TAUT': [0.45, 0.6, 0.8, 1.0],
}

# 评估场景（只测失败场景以节省时间）
EVAL_SCENARIOS = [
    ("轻载0.5kg",  0.5, None),
    ("重载5.0kg",  5.0, None),
    ("强风5.0N",   1.0, ConstantWind(force=5.0)),
]

# ============================================================================
# 辅助函数
# ============================================================================

def apply_params(params):
    """将参数字典写入模块级变量。"""
    for key, val in params.items():
        if hasattr(M, key):
            setattr(M, key, val)


def restore_baseline():
    """恢复所有模块级变量为基线值。"""
    for key, val in _BL.items():
        setattr(M, key, val)


def score_metrics(metrics):
    """综合评分 (越小越好): 摆角40% + RMS跟踪25% + 末端XY15%+10% + 接地速度10%."""
    s = 0.0
    s += 0.40 * min(metrics['peak_transport_swing_deg'] / 15.0, 3.0)
    s += 0.25 * min(metrics['rms_payload_x_tracking_error_m'] / 0.5, 3.0)
    s += 0.15 * min(abs(metrics['final_payload_x_error_m']) / 0.1, 3.0)
    s += 0.10 * min(abs(metrics['final_payload_z_error_m']) / 0.1, 3.0)
    s += 0.10 * min(metrics['first_contact_payload_speed_mps'] / 0.5, 3.0)
    return s


def check_pass(metrics):
    return (
        metrics['peak_transport_swing_deg'] <= 15.0
        and metrics['placement_window_peak_swing_deg'] <= 2.0
        and abs(metrics['final_payload_x_error_m']) <= 0.05
        and abs(metrics['final_payload_z_error_m']) <= 0.05
    )


def run_one(label, mass, wind, sim_params):
    """运行单个仿真场景。"""
    sim = ContinuousQuadrotorPayloadSim(payload_mass=mass, wind_profile=wind)
    if 'anti_swing_gain' in sim_params:
        sim.anti_swing_gain = sim_params['anti_swing_gain']
    if 'anti_swing_rate_gain' in sim_params:
        sim.anti_swing_rate_gain = sim_params['anti_swing_rate_gain']

    result = run_simulation(payload_mass=mass, wind_profile=wind, sim=sim)
    _, t, states, drone_refs, payload_refs, controls, interactions = result
    m = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
    s = score_metrics(m)
    return s, {
        'swing': m['peak_transport_swing_deg'],
        'rms_x': m['rms_payload_x_tracking_error_m'],
        'final_x': m['final_payload_x_error_m'],
        'final_z': m['final_payload_z_error_m'],
        'touchdown_v': m['first_contact_payload_speed_mps'],
        'tension': m['max_rope_tension_n'],
        'passed': check_pass(m),
    }


def eval_baseline():
    """评估基线参数。"""
    restore_baseline()
    scores, details = [], {}
    for label, mass, wind in EVAL_SCENARIOS:
        s, d = run_one(label, mass, wind, {})
        scores.append(s)
        details[label] = d
    return float(np.mean(scores)), scores, details


# ============================================================================
# 搜索
# ============================================================================

def run_search(space, max_combos=200, top_n=5):
    keys = list(space.keys())
    values = list(space.values())
    total = 1
    for v in values:
        total *= len(v)

    print(f"搜索空间: {' × '.join(str(len(v)) for v in values)} = {total} 组合")
    if total > max_combos:
        print(f"⚠ 随机采样 {max_combos} 组")
        all_c = list(product(*values))
        rng = np.random.RandomState(42)
        idxs = rng.choice(len(all_c), max_combos, replace=False)
        combos = [all_c[i] for i in idxs]
    else:
        combos = list(product(*values))

    ns = len(EVAL_SCENARIOS)
    print(f"评估: {len(combos)} 组 × {ns} 场景 = {len(combos)*ns} 次仿真\n")

    results = []
    best = float('inf')
    t0 = time.perf_counter()

    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        restore_baseline()
        apply_params(params)

        ss, dd = [], {}
        for label, mass, wind in EVAL_SCENARIOS:
            try:
                s, d = run_one(label, mass, wind, params)
                ss.append(s)
                dd[label] = d
            except Exception as e:
                ss.append(999.0)
                dd[label] = {'error': str(e)}

        avg = float(np.mean(ss))
        results.append((avg, params, dd, ss))
        if avg < best:
            best = avg
            n_pass = sum(1 for d in dd.values() if d.get('passed'))
            print(f"  [{idx+1}/{len(combos)}] ★ 最优 score={avg:.4f}  "
                  f"pass={n_pass}/{ns}  sw={params.get('anti_swing_gain')}")

        if (idx + 1) % 30 == 0:
            e = time.perf_counter() - t0
            eta = e / (idx + 1) * (len(combos) - idx - 1)
            print(f"  [{idx+1}/{len(combos)}] {100*(idx+1)/len(combos):.0f}%  "
                  f"已用{e:.0f}s 剩~{eta:.0f}s")

    restore_baseline()
    results.sort(key=lambda x: x[0])
    return results[:top_n]


def print_report(bl_score, bl_details, best_list):
    print("\n" + "=" * 70)
    print("基线 vs 最优参数对比")
    print("=" * 70)

    fmt_hdr = "{:<14} {:>8} {:>8} {:>8} {:>9} {:>9} {:>6}"
    fmt_row = "{:<14} {:>8.2f} {:>8.3f} {:>8.3f} {:>9.3f} {:>9.3f} {:>6}"
    fmt = "{:<14} {:>8} {:>8} {:>8} {:>9} {:>9} {:>6}"

    def print_scene_group(title, details, scores=None):
        print(f"\n{title}:")
        print(fmt_hdr.format("场景", "摆角°", "RMS_X", "末端X", "末端Z", "触地v", "通过"))
        for i, (label, _m, _w) in enumerate(EVAL_SCENARIOS):
            d = details.get(label, {})
            if not d or 'error' in d:
                print(f"  {label}: ERROR")
                continue
            p = '✅' if d.get('passed') else '❌'
            sc = f" [{scores[i]:.2f}]" if scores else ""
            print(fmt_row.format(label, d['swing'], d['rms_x'],
                                 d['final_x'], d['final_z'],
                                 d['touchdown_v'], p) + sc)

    # 基线
    print_scene_group("基线", bl_details, None)
    print(f"  基线综合得分: {bl_score:.4f}")

    # 最优
    best = best_list[0]
    best_score, best_params, best_details, best_scores = best
    imp = (bl_score - best_score) / bl_score * 100

    print_scene_group(f"最优 (改进 {imp:.1f}%)", best_details, best_scores)
    print(f"  最优综合得分: {best_score:.4f}")

    # Top-N 摘要
    print(f"\n--- Top {len(best_list)} 参数组合 ---")
    for rank, (sc, p, dd, ss) in enumerate(best_list, 1):
        n_pass = sum(1 for d in dd.values() if d.get('passed'))
        print(f"  #{rank} score={sc:.4f}  pass={n_pass}/{len(EVAL_SCENARIOS)}  "
              f"sw={p.get('anti_swing_gain')}  kp_x={p.get('DRONE_X_KP')}  "
              f"wc={p.get('WIND_COMPENSATION_GAIN')}  min_r={p.get('MIN_PAYLOAD_MASS_RATIO_TAUT')}")

    # 应用建议
    print("\n" + "=" * 70)
    print("★ 建议替换到 main.py 的参数:")
    print("=" * 70)
    for k in ['DRONE_X_KP', 'DRONE_X_KD', 'WIND_COMPENSATION_GAIN',
              'ATTITUDE_SWING_GAIN', 'ATTITUDE_SWING_RATE_GAIN',
              'MIN_PAYLOAD_MASS_RATIO_TAUT']:
        if k in best_params:
            print(f"  {k} = {best_params[k]}")
    print()
    print("  在 ContinuousQuadrotorPayloadSim.__init__ 中替换:")
    for k in ['anti_swing_gain', 'anti_swing_rate_gain']:
        if k in best_params:
            print(f"  self.{k} = {best_params[k]}")


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='控制器参数扫描调优')
    parser.add_argument('--fine', action='store_true', help='精搜索模式')
    parser.add_argument('--max', type=int, default=200, help='最大组合数')
    parser.add_argument('--top', type=int, default=5, help='输出前N名')
    args = parser.parse_args()

    space = SEARCH_SPACE_COARSE
    mode = "粗搜索"
    if args.fine:
        space = {
            'anti_swing_gain':          [4.0, 5.0, 6.0, 7.0],
            'anti_swing_rate_gain':     [2.0, 2.5, 3.0, 3.5],
            'DRONE_X_KP':               [2.5, 3.0, 3.5],
            'DRONE_X_KD':               [3.5, 4.0, 4.5],
            'WIND_COMPENSATION_GAIN':   [0.85, 0.95, 1.05],
            'ATTITUDE_SWING_GAIN':      [0.05, 0.06, 0.07],
            'ATTITUDE_SWING_RATE_GAIN': [0.02, 0.025, 0.03],
            'MIN_PAYLOAD_MASS_RATIO_TAUT': [0.5, 0.65, 0.8],
        }
        mode = "精搜索"

    print(f"控制器参数扫描调优 — {mode}模式")
    print(f"场景 ({len(EVAL_SCENARIOS)}个):")
    for lb, ms, wd in EVAL_SCENARIOS:
        wn = wd.__class__.__name__ if wd else "默认恒定风"
        print(f"  • {lb} (mass={ms}kg, wind={wn})")
    print()

    bl_score, bl_scores, bl_details = eval_baseline()
    print(f"基线得分: {bl_score:.4f}\n")

    best = run_search(space, max_combos=args.max, top_n=args.top)
    print_report(bl_score, bl_details, best)


if __name__ == '__main__':
    main()
