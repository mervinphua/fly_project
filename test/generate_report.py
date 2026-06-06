"""测试结果可视化报告生成器。

运行方式:
    python test/generate_report.py

输出目录: test/results/
  ├── report.md                 — Markdown 综合报告
  ├── comparison_wind.png       — 风况对比柱状图
  ├── comparison_mass.png       — 质量对比柱状图
  ├── comparison_heatmap.png    — 风×质量 热力图
  ├── trajectory_wind.png       — 不同风况下轨迹曲线对比
  └── trajectory_mass.png       — 不同质量下轨迹曲线对比
"""
import os
import sys
import time
from pathlib import Path

# --- headless 模式必须在 import pyplot 之前设置 ---
import matplotlib
if os.environ.get('FLY_PROJECT_HEADLESS', '1') == '1':
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 项目根目录
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RESULTS_DIR = ROOT / 'test' / 'results'

from fly_project.main import (
    ConstantWind, NoWind, SineGustWind, RandomGustWind,
    run_simulation, compute_metrics,
)

# ============================================================================
# 场景定义（与 test_scenarios.py 保持一致）
# ============================================================================

WIND_SCENARIOS = [
    ("无风",           NoWind()),
    ("恒定风 2.5N",    ConstantWind(force=2.5)),
    ("恒定风 5.0N",    ConstantWind(force=5.0)),
    ("正弦阵风 2.5N",  SineGustWind(amplitude=2.5, cycles=1.5)),
    ("正弦阵风 4.0N",  SineGustWind(amplitude=4.0, cycles=2.0)),
    ("随机阵风 2.5N",  RandomGustWind(amplitude=2.5, seed=42)),
    ("随机阵风 4.0N",  RandomGustWind(amplitude=4.0, seed=123)),
]

MASS_SCENARIOS = [
    ("轻载 0.5 kg", 0.5),
    ("标载 1.0 kg", 1.0),
    ("重载 2.5 kg", 2.5),
    ("极限 5.0 kg", 5.0),
]

CROSS_SCENARIOS = [
    ("轻载+无风",       0.5, NoWind()),
    ("轻载+正弦阵风",    0.5, SineGustWind(amplitude=2.5)),
    ("重载+无风",       2.5, NoWind()),
    ("重载+恒定风",      2.5, ConstantWind(force=2.5)),
    ("重载+正弦阵风",    2.5, SineGustWind(amplitude=2.5)),
    ("极限+无风",       5.0, NoWind()),
]

PASS_THRESHOLDS = {
    'peak_transport_swing_deg': 15.0,
    'placement_window_peak_swing_deg': 2.0,
    'final_payload_x_error_m': 0.05,
    'final_payload_z_error_m': 0.05,
}


def check_pass(metrics):
    """检查是否通过平台到达判定。"""
    return (
        metrics['peak_transport_swing_deg'] <= PASS_THRESHOLDS['peak_transport_swing_deg']
        and metrics['placement_window_peak_swing_deg'] <= PASS_THRESHOLDS['placement_window_peak_swing_deg']
        and abs(metrics['final_payload_x_error_m']) <= PASS_THRESHOLDS['final_payload_x_error_m']
        and abs(metrics['final_payload_z_error_m']) <= PASS_THRESHOLDS['final_payload_z_error_m']
    )


def run_and_collect(payload_mass=1.0, wind_profile=None, label=""):
    """运行仿真并收集指标 + 时间序列。"""
    t0 = time.perf_counter()
    result = run_simulation(payload_mass=payload_mass, wind_profile=wind_profile)
    elapsed = time.perf_counter() - t0
    sim, t, states, drone_refs, payload_refs, controls, interactions = result
    metrics = compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
    metrics['_elapsed'] = elapsed
    metrics['_label'] = label
    metrics['_passed'] = check_pass(metrics)
    return metrics, (t, states)


# ============================================================================
# 绘图函数
# ============================================================================

def plot_wind_comparison(all_metrics, output_path):
    """风况对比柱状图：摆角、跟踪误差、接地速度、张力。"""
    labels = [m['_label'] for m in all_metrics]
    keys = [
        ('peak_transport_swing_deg',    '运输最大摆角 (deg)',    'skyblue'),
        ('rms_payload_x_tracking_error_m', '水平RMS跟踪误差 (m)', 'lightcoral'),
        ('first_contact_payload_speed_mps', '接地速度 (m/s)',    'mediumseagreen'),
        ('max_rope_tension_n',          '最大绳索张力 (N)',      'gold'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (key, ylabel, color) in zip(axes.flat, keys):
        values = [m[key] for m in all_metrics]
        bars = ax.bar(range(len(labels)), values, color=color, edgecolor='gray')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.3)

        # 标注数值
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7)

        # 阈值线
        if key == 'peak_transport_swing_deg':
            ax.axhline(15.0, color='red', linestyle='--', linewidth=1, label='运输上限 15°')
            ax.legend(fontsize=7)

    fig.suptitle('不同风况下关键指标对比 (质量=1.0kg)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_mass_comparison(all_metrics, output_path):
    """质量对比柱状图：摆角、张力、跟踪误差、接地速度。"""
    labels = [m['_label'] for m in all_metrics]
    keys = [
        ('peak_transport_swing_deg',    '运输最大摆角 (deg)',    'skyblue'),
        ('max_rope_tension_n',          '最大绳索张力 (N)',      'gold'),
        ('rms_payload_x_tracking_error_m', '水平RMS跟踪误差 (m)', 'lightcoral'),
        ('first_contact_payload_speed_mps', '接地速度 (m/s)',    'mediumseagreen'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (key, ylabel, color) in zip(axes.flat, keys):
        values = [m[key] for m in all_metrics]
        bars = ax.bar(range(len(labels)), values, color=color, edgecolor='gray')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)

        if key == 'peak_transport_swing_deg':
            ax.axhline(15.0, color='red', linestyle='--', linewidth=1, label='运输上限 15°')
            ax.legend(fontsize=7)

    fig.suptitle('不同负载质量下关键指标对比 (默认恒定风)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_cross_heatmap(cross_metrics, output_path):
    """风 × 质量交叉热力图。"""
    wind_labels = sorted(set(m['_label'].split('+')[1].strip() for m in cross_metrics if '+' in m['_label']))
    mass_labels = sorted(set(m['_label'].split('+')[0].strip() for m in cross_metrics if '+' in m['_label']),
                         key=lambda x: {'轻载': 0, '重载': 1, '极限': 2}.get(x, 99))

    keys = [
        ('peak_transport_swing_deg', '运输最大摆角 (deg)'),
        ('rms_payload_x_tracking_error_m', '水平RMS误差 (m)'),
        ('first_contact_payload_speed_mps', '接地速度 (m/s)'),
        ('max_rope_tension_n', '最大张力 (N)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    for ax, (key, title) in zip(axes.flat, keys):
        matrix = np.zeros((len(mass_labels), len(wind_labels)))
        for m in cross_metrics:
            parts = m['_label'].split('+')
            if len(parts) == 2:
                mi = mass_labels.index(parts[0].strip()) if parts[0].strip() in mass_labels else -1
                wi = wind_labels.index(parts[1].strip()) if parts[1].strip() in wind_labels else -1
                if mi >= 0 and wi >= 0:
                    matrix[mi, wi] = m[key]

        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(wind_labels)))
        ax.set_xticklabels(wind_labels, fontsize=8)
        ax.set_yticks(range(len(mass_labels)))
        ax.set_yticklabels(mass_labels, fontsize=9)
        ax.set_title(title)

        # 标注数值
        for i in range(len(mass_labels)):
            for j in range(len(wind_labels)):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center',
                        fontsize=8, color='white' if matrix[i, j] > np.max(matrix) * 0.5 else 'black')

        plt.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle('风况 × 负载质量 交叉对比热力图', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_trajectory_wind(all_results, output_path):
    """不同风况下的轨迹叠加对比。"""
    colors = plt.cm.viridis(np.linspace(0, 1, len(all_results)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for (metrics, (t, states)), color, label in zip(all_results, colors, [m['_label'] for m, _ in all_results]):
        # 负载 X 位置
        axes[0, 0].plot(t, states[:, 6], color=color, linewidth=1.2, alpha=0.85, label=label)
        # 摆角
        from fly_project.main import extract_swing_deg, ContinuousQuadrotorPayloadSim
        sim = ContinuousQuadrotorPayloadSim()
        swing = []
        for s in states:
            forces = sim.interaction_forces(s)
            swing.append(np.rad2deg(forces['swing_angle']) if forces['taut'] else 0.0)
        axes[0, 1].plot(t, swing, color=color, linewidth=1.2, alpha=0.85)
        # 负载 Z
        axes[1, 0].plot(t, states[:, 8], color=color, linewidth=1.2, alpha=0.85)
        # 负 载 X 速度
        axes[1, 1].plot(t, states[:, 7], color=color, linewidth=1.2, alpha=0.85)

    axes[0, 0].set_ylabel('负载 X (m)')
    axes[0, 0].set_title('负载水平位置')
    axes[0, 0].legend(fontsize=6, loc='lower right')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_ylabel('摆角 (deg)')
    axes[0, 1].set_title('负载摆角')
    axes[0, 1].axhline(15, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0, 1].axhline(-15, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_ylabel('负载 Z (m)')
    axes[1, 0].set_title('负载高度')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_ylabel('负载 X 速度 (m/s)')
    axes[1, 1].set_xlabel('时间 (s)')
    axes[1, 1].set_title('负载水平速度')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('不同风况下负载轨迹曲线叠加对比 (质量=1.0kg)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_trajectory_mass(all_results, output_path):
    """不同质量下的轨迹叠加对比。"""
    colors = plt.cm.plasma(np.linspace(0, 1, len(all_results)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for (metrics, (t, states)), color, label in zip(all_results, colors, [m['_label'] for m, _ in all_results]):
        axes[0, 0].plot(t, states[:, 6], color=color, linewidth=1.2, alpha=0.85, label=label)

        from fly_project.main import ContinuousQuadrotorPayloadSim
        sim = ContinuousQuadrotorPayloadSim()
        swing = []
        for s in states:
            forces = sim.interaction_forces(s)
            swing.append(np.rad2deg(forces['swing_angle']) if forces['taut'] else 0.0)
        axes[0, 1].plot(t, swing, color=color, linewidth=1.2, alpha=0.85)

        axes[1, 0].plot(t, states[:, 8], color=color, linewidth=1.2, alpha=0.85)
        axes[1, 1].plot(t, states[:, 7], color=color, linewidth=1.2, alpha=0.85)

    axes[0, 0].set_ylabel('负载 X (m)')
    axes[0, 0].set_title('负载水平位置')
    axes[0, 0].legend(fontsize=7, loc='lower right')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_ylabel('摆角 (deg)')
    axes[0, 1].set_title('负载摆角')
    axes[0, 1].axhline(15, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0, 1].axhline(-15, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_ylabel('负载 Z (m)')
    axes[1, 0].set_title('负载高度')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_ylabel('负载 X 速度 (m/s)')
    axes[1, 1].set_xlabel('时间 (s)')
    axes[1, 1].set_title('负载水平速度')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('不同负载质量下轨迹曲线叠加对比 (默认恒定风)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


# ============================================================================
# Markdown 报告生成
# ============================================================================

def generate_markdown(wind_metrics, mass_metrics, cross_metrics, output_path):
    """生成 Markdown 综合测试报告。"""
    lines = []
    lines.append("# 四旋翼吊运系统 — 多场景测试报告\n")
    lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append("---\n")

    # ---- 总体统计 ----
    total = len(wind_metrics) + len(mass_metrics) + len(cross_metrics)
    n_pass = sum(m['_passed'] for m in wind_metrics + mass_metrics + cross_metrics)
    lines.append(f"## 总体统计\n")
    lines.append(f"| 总场景数 | 通过 | 失败 | 通过率 |")
    lines.append(f"|---------|------|------|--------|")
    lines.append(f"| {total} | {n_pass} | {total - n_pass} | {100*n_pass/total:.1f}% |\n")
    lines.append("---\n")

    # ---- 阈值说明 ----
    lines.append("## 判定阈值\n")
    lines.append("| 指标 | 阈值 |")
    lines.append("|------|------|")
    for k, v in PASS_THRESHOLDS.items():
        display = k.replace('_', ' ').title()
        lines.append(f"| {display} | {v} |")
    lines.append("")

    # ---- 变风测试 ----
    lines.append("---\n")
    lines.append("## 一、变风测试 (质量=1.0kg)\n")
    _append_metrics_table(lines, wind_metrics)

    # ---- 变质量测试 ----
    lines.append("---\n")
    lines.append("## 二、变质量测试 (默认恒定风)\n")
    _append_metrics_table(lines, mass_metrics)

    # ---- 交叉测试 ----
    lines.append("---\n")
    lines.append("## 三、风 × 质量 交叉测试\n")
    _append_metrics_table(lines, cross_metrics)

    # ---- 可视化预览 ----
    lines.append("---\n")
    lines.append("## 四、可视化结果\n")
    lines.append("### 风况对比\n")
    lines.append("![风况对比](comparison_wind.png)\n")
    lines.append("### 质量对比\n")
    lines.append("![质量对比](comparison_mass.png)\n")
    lines.append("### 交叉热力图\n")
    lines.append("![交叉热力图](comparison_heatmap.png)\n")
    lines.append("### 轨迹叠加 — 风况\n")
    lines.append("![轨迹风况](trajectory_wind.png)\n")
    lines.append("### 轨迹叠加 — 质量\n")
    lines.append("![轨迹质量](trajectory_mass.png)\n")

    # ---- 问题诊断 ----
    failed = [m for m in wind_metrics + mass_metrics + cross_metrics if not m['_passed']]
    if failed:
        lines.append("---\n")
        lines.append("## 五、失败场景诊断\n")
        for m in failed:
            lines.append(f"### ❌ {m['_label']}\n")
            lines.append("| 指标 | 实际值 | 阈值 | 状态 |")
            lines.append("|------|--------|------|------|")
            for k, v in PASS_THRESHOLDS.items():
                val = abs(m[k]) if 'error' in k else m[k]
                status = '✅' if val <= v else '❌'
                lines.append(f"| {k} | {m[k]:.4f} | {v} | {status} |")
            lines.append("")

    report = "\n".join(lines)
    output_path.write_text(report, encoding='utf-8')
    return report


def _append_metrics_table(lines, metrics_list):
    """向 Markdown 追加指标表格。"""
    headers = ['场景', '运输摆角°', '放置摆角°', 'RMS X误差m',
               '末端X误差m', '末端Z误差m', '接地速度m/s', '最大张力N', '耗时s', '通过']
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    for m in metrics_list:
        row = [
            m['_label'],
            f"{m['peak_transport_swing_deg']:.2f}",
            f"{m['placement_window_peak_swing_deg']:.2f}",
            f"{m['rms_payload_x_tracking_error_m']:.3f}",
            f"{m['final_payload_x_error_m']:.4f}",
            f"{m['final_payload_z_error_m']:.4f}",
            f"{m['first_contact_payload_speed_mps']:.3f}",
            f"{m['max_rope_tension_n']:.2f}",
            f"{m['_elapsed']:.1f}",
            '✅' if m['_passed'] else '❌',
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


# ============================================================================
# 主流程
# ============================================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {RESULTS_DIR}")
    print()

    # ---- 1. 变风场景 ----
    print("=" * 60)
    print("运行变风场景 (7 组)...")
    wind_data = []
    for label, wind in WIND_SCENARIOS:
        sys.stdout.write(f"  {label} ... ")
        sys.stdout.flush()
        metrics, trajectory = run_and_collect(payload_mass=1.0, wind_profile=wind, label=label)
        status = '✅ PASS' if metrics['_passed'] else '❌ FAIL'
        print(f"{status} ({metrics['_elapsed']:.1f}s)")
        wind_data.append((metrics, trajectory))

    # ---- 2. 变质量场景 ----
    print("\n运行变质量场景 (4 组)...")
    mass_data = []
    for label, mass in MASS_SCENARIOS:
        sys.stdout.write(f"  {label} ... ")
        sys.stdout.flush()
        metrics, trajectory = run_and_collect(payload_mass=mass, label=label)
        status = '✅ PASS' if metrics['_passed'] else '❌ FAIL'
        print(f"{status} ({metrics['_elapsed']:.1f}s)")
        mass_data.append((metrics, trajectory))

    # ---- 3. 交叉场景 ----
    print("\n运行交叉场景 (6 组)...")
    cross_data = []
    for label, mass, wind in CROSS_SCENARIOS:
        sys.stdout.write(f"  {label} ... ")
        sys.stdout.flush()
        metrics, trajectory = run_and_collect(payload_mass=mass, wind_profile=wind, label=label)
        status = '✅ PASS' if metrics['_passed'] else '❌ FAIL'
        print(f"{status} ({metrics['_elapsed']:.1f}s)")
        cross_data.append((metrics, trajectory))

    # ---- 4. 生成图表 ----
    print("\n" + "=" * 60)
    print("生成可视化图表...")

    wind_metrics = [m for m, _ in wind_data]
    mass_metrics = [m for m, _ in mass_data]
    cross_metrics = [m for m, _ in cross_data]

    print("  → comparison_wind.png")
    plot_wind_comparison(wind_metrics, RESULTS_DIR / 'comparison_wind.png')

    print("  → comparison_mass.png")
    plot_mass_comparison(mass_metrics, RESULTS_DIR / 'comparison_mass.png')

    print("  → comparison_heatmap.png")
    plot_cross_heatmap(cross_metrics, RESULTS_DIR / 'comparison_heatmap.png')

    print("  → trajectory_wind.png")
    plot_trajectory_wind(wind_data, RESULTS_DIR / 'trajectory_wind.png')

    print("  → trajectory_mass.png")
    plot_trajectory_mass(mass_data, RESULTS_DIR / 'trajectory_mass.png')

    # ---- 5. 生成 Markdown 报告 ----
    print("  → report.md")
    report = generate_markdown(wind_metrics, mass_metrics, cross_metrics,
                               RESULTS_DIR / 'report.md')

    # ---- 6. 总结 ----
    print("\n" + "=" * 60)
    print("报告生成完成!")
    print(f"  位置: {RESULTS_DIR}")
    print(f"  文件: report.md, comparison_wind.png, comparison_mass.png,")
    print(f"        comparison_heatmap.png, trajectory_wind.png, trajectory_mass.png")

    total = len(wind_data) + len(mass_data) + len(cross_data)
    n_pass = sum(1 for m in wind_metrics + mass_metrics + cross_metrics if m['_passed'])
    print(f"\n  总场景: {total} | 通过: {n_pass} | 失败: {total - n_pass}")


if __name__ == '__main__':
    main()
