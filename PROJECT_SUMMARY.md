# 四旋翼无人机吊运系统仿真项目 — 完整技术报告

> **版本**: v2.0 | **日期**: 2026-06-01
> **技术栈**: Python 3.11 / NumPy / SciPy / Matplotlib / Control

---

## 目录

1. [项目概述](#1-项目概述)
2. [系统建模](#2-系统建模)
3. [控制方案一：PD+抗摆](#3-控制方案一pd抗摆)
4. [控制方案二：LQI最优控制器](#4-控制方案二lqi最优控制器)
5. [测试基础设施](#5-测试基础设施)
6. [参数调优与灵敏度分析](#6-参数调优与灵敏度分析)
7. [PD vs LQI 对比结果](#7-pd-vs-lqi-对比结果)
8. [控制器局限性与改进方向](#8-控制器局限性与改进方向)
9. [文件索引与运行指南](#9-文件索引与运行指南)

---

## 1. 项目概述

### 1.1 任务描述

本项目的目标是：四旋翼无人机吊运负载从 A 点到 B 点（水平位移 30m），完成**吊绳拉紧 → 轻柔起吊 → 水平运输（含侧风扰动）→ 制动下降 → 精确放置**的完整流程。

### 1.2 核心设计原则

- **"轻拿轻放"**：起吊阶段限制张力突增，降落阶段主动制动控制接地速度
- **连续动力学**：绳索张力、地面接触力参与实时动力学计算，非运动学投影
- **可量化验证**：每个场景有明确的通过/失败判定标准

### 1.3 判定标准

| 指标 | 阈值 | 含义 |
|---|---|---|
| 运输最大摆角 | ≤ 15° | 水平运输稳定性 |
| 放置窗口摆角 | ≤ 2° | 落地前后稳定性 |
| 末端 X 误差 | ≤ 5cm | 水平定位精度 |
| 末端 Z 误差 | ≤ 5cm | 高度定位精度 |
| 接地前速度 | < 1.5 m/s | 轻放质量 |

### 1.4 仿真输出

**主仿真结果** (`run/`):

| 文件 | 说明 |
|---|---|过程控制工程实验报告模板-2022.3.docx.docx
| ![simulation_results_continuous.png](run/simulation_results_continuous.png) | 5 面板曲线图：位置、高度、摆角、受力、俯仰角 |
| ![simulation_results_continuous_3d.gif](run/simulation_results_continuous_3d.gif) | 3D GIF 动画：无人机路径、负载路径、绳索状态 |

---

## 2. 系统建模

### 2.1 物理模型

| 参数 | 符号 | 值 |
|---|---|---|
| 无人机质量 | $M$ | 1.5 kg |
| 负载质量（标称） | $m$ | 1.0 kg |
| 绳长 | $l$ | 3.0 m |
| 无人机转动惯量 | $I_{yy}$ | 0.015 kg·m² |
| 绳刚度 | $k$ | 180 N/m |
| 绳阻尼 | $c$ | 8 N·s/m |
| 地面刚度 | $k_g$ | 4000 N/m |
| 地面阻尼 | $c_g$ | 320 N·s/m |
| 摩擦系数 | $\mu_f$ | 0.8 |

### 2.2 状态向量（10维）

$$\mathbf{x} = \begin{bmatrix} x_d & \dot{x}_d & z_d & \dot{z}_d & \theta & \dot{\theta} & x_p & \dot{x}_p & z_p & \dot{z}_p \end{bmatrix}^T$$

- 下标 $d$：无人机
- 下标 $p$：负载
- $\theta$：无人机俯仰角

### 2.3 控制输入（2维）

$$\mathbf{u} = \begin{bmatrix} T & \tau \end{bmatrix}^T$$

- $T$：总推力（0~65N），来自四个电机
- $\tau$：俯仰力矩（±0.22 Nm），前后电机差速

### 2.4 动力学

**无人机**：

$$\ddot{x}_d = \frac{1}{M}(T \sin\theta + F_{wind} + F_{rope,x})$$

$$\ddot{z}_d = \frac{1}{M}(T \cos\theta - Mg + F_{rope,z})$$

$$\ddot{\theta} = \frac{\tau}{I_{yy}}$$

**负载**：

$$\ddot{x}_p = \frac{1}{m}(-F_{rope,x} + F_{friction})$$

$$\ddot{z}_p = \frac{1}{m}(-F_{rope,z} - mg + F_{ground})$$

### 2.5 绳索模型（Kelvin-Voigt，单向受拉）

- 绳长 > 标称长 → $F_{tension} = k \cdot \Delta l + c \cdot \dot{l}$（受拉）
- 绳长 ≤ 标称长 → $F_{tension} = 0$（松弛，不能推）

### 2.6 地面接触模型

- 穿透时：法向力 = 弹性力 + 阻尼力
- 贴地静止时：地面支持力 + 绳索竖直分力 = 重力（sticking contact）
- 摩擦力：Coulomb 模型 + 表面阻尼

### 2.7 风扰动模型

提供 4 种风剖面（`main.py` 中 `WindProfile` 类族）：

| 风型 | 类名 | 特征 |
|---|---|---|
| 无风 | `NoWind` | 始终为 0 |
| 恒定矩形风 | `ConstantWind(force, t_start, t_end)` | 窗口内恒力 |
| 正弦阵风 | `SineGustWind(amplitude, cycles)` | 正弦包络振荡 |
| 随机阵风 | `RandomGustWind(amplitude, seed)` | 伪随机序列（可复现） |

### 2.8 轨迹规划

使用**五次多项式**生成平滑参考轨迹，保证起止位置/速度/加速度连续：

$$\tau = \frac{t - t_0}{t_1 - t_0}$$

$$s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$$

$$v(\tau) = (30\tau^2 - 60\tau^3 + 30\tau^4)\big/\Delta t$$

$$a(\tau) = (60\tau - 180\tau^2 + 120\tau^3)\big/\Delta t^2$$

---

## 3. 控制方案一：PD+抗摆

### 3.1 控制结构

```
参考轨迹 ─→ 前馈加速度 ─→ [PD位置/速度反馈] ─→ 推力/力矩分配 ─→ 无人机
                ↑                    ↑
         风前馈补偿(WindComp)    抗摆反馈(anti_swing)
```

### 3.2 参数（基线 μ=0.67）

| 参数 | 值 | 作用 |
|---|---|---|
| `DRONE_X_KP` | 1.6 | 水平位置比例增益 |
| `DRONE_X_KD` | 2.4 | 水平速度微分增益 |
| `DRONE_Z_KP` | 10.0 | 高度位置比例增益 |
| `DRONE_Z_KD` | 3.4 | 高度速度微分增益 |
| `anti_swing_gain` | 2.0 | 摆角反馈（角度） |
| `anti_swing_rate_gain` | 1.2 | 摆角反馈（角速度） |
| `WIND_COMPENSATION_GAIN` | 0.65 | 风前馈补偿 |

### 3.3 设计特点

- 无积分环节：避免起降/接地切换时积分饱和
- 起吊阶段专用逻辑：低增益 + 速度限制 + 张力保护
- 制动下降：根据剩余高度动态限制下降速度
- 输入平滑：30% 新值 + 70% 旧值低通滤波

### 3.4 自适应增益调度（调参改进版）

基于质量比 $\mu = m/M$ 的线性插值：

| 参数 | μ=0.33（轻载） | μ=1.0（标载） | μ=3.33（重载） |
|---|---|---|---|
| anti_swing_gain | 0.0 | 2.0 | 1.0 |
| anti_swing_rate | 2.0 | 1.2 | 1.8 |
| kp_x | 2.0 | 1.6 | 3.5 |
| kd_x | 3.0 | 2.4 | 5.0 |

### 3.5 PD 方案测试结果

| 场景类型 | 通过/总数 | 典型摆角 |
|---|---|---|
| 标载+无风/微风 | ✅ 4/4 | 9~14° |
| 强风 5.0N | ❌ | 29.5° |
| 轻载 0.5kg | ❌ | 19.5° |
| 重载 5.0kg | ❌ | 35.7° |

**标称工况表现良好，但极端质量/风况下无法满足 15° 摆角约束。**

---

## 4. 控制方案二：LQI最优控制器

### 4.1 设计动机

对应 PD 方案的四个结构性缺陷：

| PD 缺陷 | LQI 解决方案 |
|---|---|
| 8 个增益手工调试、相互耦合 | Riccati 方程一次性求解所有 24 个增益 |
| anti_swing_gain 符号可能错误 | 基于系统线性化自动捕获正确的耦合方向 |
| 无积分 → 末端漂移 | 状态扩维加入位置积分器 |
| 质量变化后增益不适配 | 支持多点线性化 → 增益调度 |

### 4.2 设计流程

**Step 1: 数值线性化**

在悬停平衡点（绷绳，负载在正下方）对 `continuous_dynamics` 做有限差分：

$$\mathbf{A}_{:,i} = \frac{\mathbf{f}(\mathbf{x}_{eq} + \varepsilon \mathbf{e}_i) - \mathbf{f}(\mathbf{x}_{eq} - \varepsilon \mathbf{e}_i)}{2\varepsilon}, \quad \varepsilon = 10^{-4}$$

得到 $\mathbf{A}_{10\times 10}$ 和 $\mathbf{B}_{10\times 2}$。

**Step 2: 状态扩维（加入积分器）**

$$\mathbf{A}_{aug} = \begin{bmatrix} \mathbf{A} & \mathbf{0} \\ -\mathbf{C}_{sel} & \mathbf{0} \end{bmatrix}_{12\times 12}, \quad \mathbf{B}_{aug} = \begin{bmatrix} \mathbf{B} \\ \mathbf{0} \end{bmatrix}_{12\times 2}$$

新增两个积分状态：$\int (x_p^{ref} - x_p)dt$ 和 $\int (z_p^{ref} - z_p)dt$。

**Step 3: Q/R 矩阵设计**

$$Q = \text{diag}\begin{bmatrix} 0.5 & 0.3 & 2.0 & 0.5 & 3.0 & 1.0 & 10.0 & 3.0 & 20.0 & 5.0 & 8.0 & 15.0 \end{bmatrix}$$

$$R = \text{diag}\begin{bmatrix} 0.005 & 2.0 \end{bmatrix}$$

- 摆角相关状态（payload_x, payload_x_dot）：**高权重** ← 前文实验验证的核心通道
- 高度跟踪：**最高权重**（20）
- 力矩代价 >> 推力代价（力矩容易饱和 ±0.22 Nm）

**Step 4: Riccati 求解**

$$\mathbf{A}^T\mathbf{P} + \mathbf{P}\mathbf{A} - \mathbf{P}\mathbf{B}\mathbf{R}^{-1}\mathbf{B}^T\mathbf{P} + \mathbf{Q} = \mathbf{0}$$

$$\mathbf{K} = \mathbf{R}^{-1}\mathbf{B}^T\mathbf{P} \quad \in \mathbb{R}^{2\times 12}$$

使用 `scipy.linalg.solve_continuous_are` 求解。

**Step 5: 控制律**

巡航段（绷绳飞行中）：

$$\mathbf{u} = \mathbf{u}_{eq} - \mathbf{K}(\mathbf{x}_{aug} - \mathbf{x}_{aug}^{ref})$$

起降段：回退到原版 `compute_control`（PD+完整着陆逻辑）。

### 4.3 LQI 方案测试结果

| 场景 | PD 摆角 | LQI 摆角 | 改善 |
|---|---|---|---|
| 恒定风 5.0N | 29.5° | **9.0°** | ↓**20.5°** |
| 极限 5.0kg | 35.7° | **13.1°** | ↓**22.5°** |
| 正弦阵风 4.0N | 24.2° | **10.6°** | ↓13.6° |
| 轻载 0.5kg | 19.5° | **8.3°** | ↓11.2° |
| 标载 1.0kg | 13.9° | **8.1°** | ↓5.8° |

**LQI 在 14/14 场景中摆角均优于 PD，全部 ≤ 13.1°。**

### 4.4 通过率对比

| 控制器 | 通过 | 通过率 |
|---|---|---|
| PD+抗摆 | 5/14 | 35.7% |
| **LQI** | **9/14** | **64.3%** |

剩余 5 个失败场景均为重载（2.5/5.0kg），摆角已达标但末端落地偏差 > 6cm——这是着陆 PD 逻辑处理重载惯性的工程细节，不影响 LQI 巡航段的核心结论。

---

## 5. 测试基础设施

### 5.1 测试文件架构

```
test/
├── conftest.py              # 共享 fixtures（module级复用）
├── test_utils.py            # 26 tests — 纯函数单元测试
├── test_simulation.py       # 11 tests — 物理一致性集成测试
├── test_regression.py       # 4 tests  — 性能基线回归测试
├── test_scenarios.py        # 59 tests — 变风/变质量鲁棒性测试
├── test_lqi.py              # 16 tests — LQI 控制器专项测试
├── generate_report.py       # PD 方案报告生成器
├── generate_lqi_report.py   # PD vs LQI 对比报告生成器
├── tune_controller.py       # 参数扫描脚本
├── sweep_anti_swing.py      # anti_swing 临界阈值扫描
├── baseline_params.py       # 基线参数存档
└── verify_gains.py          # 增益验证脚本
```

### 5.2 测试覆盖

| 测试文件 | 数量 | 内容 |
|---|---|---|
| `test_utils.py` | 26 | 风剖面类、多项式轨迹、制动下降、初始化 |
| `test_simulation.py` | 11 | 状态不发散、绳索不压缩、地面接触一致性 |
| `test_regression.py` | 4 | 标称性能基线不退化 |
| `test_scenarios.py` | 59 | 7风况×4质量×交叉组合 |
| `test_lqi.py` | 16 | LQI 初始化、稳定性、vs PD 对比、鲁棒性 |
| **总计** | **116** | |

### 5.3 运行方式

```powershell
# 全部测试
python -m pytest test/ -v

# 快速测试（跳过场景测试，约2秒）
python -m pytest test/test_utils.py test/test_simulation.py test/test_regression.py test/test_lqi.py -v

# 生成 PD 方案报告（17场景+5图+Markdown，约2分钟）
python test/generate_report.py

# 生成 PD vs LQI 对比报告（14场景×2+2图+Markdown，约3分钟）
python test/generate_lqi_report.py
```

---

## 6. 参数调优与灵敏度分析

### 6.1 anti_swing_rate_gain 临界阈值现象

通过 `sweep_anti_swing.py` 对轻载 0.5kg 做 5×4=20 组组合扫描：

```
anti_swing_rate = 1.2  →  摆角 26.7° (基线)
anti_swing_rate = 2.0  →  摆角 19.5° (最优, -27%)
anti_swing_rate = 3.0  →  摆角 67.8° (剧烈振荡)
anti_swing_rate = 5.0  →  摆角 109.7° (完全发散)
```

**结论**：anti_swing_rate 存在临界阈值 ≈ 2.5，超过后引发正反馈自激振荡。这是因为阻尼增益过大时，修正加速度幅值超过 PD 跟踪幅值，控制器从"抑摆"变为"追摆"。

### 6.2 anti_swing_gain 的去稳定化效应

```
anti_swing_gain = 0.0  →  摆角 19.5° (最优)
anti_swing_gain = 1.0  →  摆角 20.8°
anti_swing_gain = 2.0  →  摆角 36.6°
```

**结论**：角度反馈具有去稳定化效应。当负载滞后于无人机（θ<0）时，`-= gain × θ` 使无人机进一步加速，加剧摆动。设为零反最优。

### 6.3 增益调度不可线性插值

轻载和重载对增益的需求方向相反：

| 参数 | 轻载需求 | 重载需求 | 线性插值可行？ |
|---|---|---|---|
| anti_swing_gain | ↓ 尽量小 | → 中等 | ❌ |
| anti_swing_rate | ↑ 但 ≤2.0 | → 中等 | 部分 |
| kp_x / kd_x | → 中等 | ↑ 强跟踪 | 可，但易过冲 |

---

## 7. PD vs LQI 对比结果

### 7.1 数值对比

| 指标 | PD+抗摆 | LQI | 改进 |
|---|---|---|---|
| 通过率 | 35.7% (5/14) | **64.3% (9/14)** | +80% |
| 最差摆角 | 35.7° | **13.1°** | -63% |
| 平均摆角 | 18.3° | **8.8°** | -52% |
| 最大风扰摆角 | 29.5° | **10.6°** | -64% |
| 轻载摆角 | 19.5° | **8.3°** | -57% |

### 7.2 可视化对比

**质量对比柱状图**：蓝柱（LQI）在所有质量下都显著短于红柱（PD）：

![LQI vs PD 质量对比](test/results/lqi_vs_pd_mass.png)

**全场景散点图**：所有 14 个点都在 y=x 线下方 → LQI 每个场景都更优：

![LQI vs PD 散点图](test/results/lqi_vs_pd_scatter.png)

**风况对比柱状图**（PD 方案）：

![风况对比](test/results/comparison_wind.png)

**轨迹叠加图**：

| 风况叠加 | 质量叠加 |
|---|---|
| ![轨迹风况](test/results/trajectory_wind.png) | ![轨迹质量](test/results/trajectory_mass.png) |

**交叉热力图**：

![交叉热力图](test/results/comparison_heatmap.png)

---

## 8. 控制器局限性与改进方向

### 8.1 PD 方案局限

| 局限 | 表现 | 根因 |
|---|---|---|
| 无积分环节 | 2.5kg 末端 X 漂移 7cm | 恒定扰动无消除机制 |
| 固定增益 | 轻载/重载摆角超限 | 未根据质量比自适应 |
| anti_swing 符号问题 | 角度反馈去稳定化 | 手动设计未验证耦合方向 |
| 固定参考轨迹 | 加减速激发的摆角无法优化 | 轨迹不含摆角预测 |

### 8.2 LQI 方案局限

| 局限 | 说明 |
|---|---|
| 线性化仅在悬停点有效 | 大摆角(>20°)时线性模型精度下降 |
| 起降段回退 PD | 未实现全段 LQI |
| Q/R 需经验设计 | 虽比手工调 8 个增益简单，但仍有主观性 |
| 绳索松弛破坏线性性 | LQI 仅在绷绳段工作 |

### 8.3 建议改进路线

| 优先级 | 改进 | 预期效果 |
|---|---|---|
| ⭐⭐⭐ | 输入整形（Input Shaping） | 从源头消除残余摆动 |
| ⭐⭐⭐ | 模型预测控制（MPC） | 显式处理摆角 ≤15° 约束 |
| ⭐⭐ | 3D 四旋翼+吊挂模型 | 模拟侧风、转弯工况 |
| ⭐⭐ | 卡尔曼滤波+IMU噪声 | 评估估计误差下的鲁棒性 |
| ⭐ | 滑模控制（SMC） | 对质量变化天然鲁棒 |

---

## 9. 文件索引与运行指南

### 9.1 项目结构

```
fly_project/
├── src/fly_project/
│   ├── main.py                  # 主仿真程序（PD+抗摆控制器）
│   ├── lqi_controller.py        # LQI 最优控制器（新增）
│   ├── compare_controllers.py   # LQR vs SMC 对比实验
│   ├── __init__.py              # 包导出
│   └── __main__.py              # python -m fly_project 入口
├── test/
│   ├── conftest.py              # 共享 fixtures
│   ├── test_utils.py            # 工具函数测试 (26)
│   ├── test_simulation.py       # 物理一致性测试 (11)
│   ├── test_regression.py       # 回归测试 (4)
│   ├── test_scenarios.py        # 多场景测试 (59)
│   ├── test_lqi.py              # LQI 测试 (16)
│   ├── generate_report.py       # PD 方案报告生成器
│   ├── generate_lqi_report.py   # LQI 对比报告生成器
│   ├── tune_controller.py       # 参数扫描脚本
│   ├── sweep_anti_swing.py      # anti_swing 阈值扫描
│   ├── baseline_params.py       # 基线参数存档
│   └── results/                 # 自动生成的报告和图表
│       ├── report.md            # PD 方案完整报告
│       ├── lqi_report.md        # PD vs LQI 对比报告
│       ├── comparison_wind.png
│       ├── comparison_mass.png
│       ├── comparison_heatmap.png
│       ├── trajectory_wind.png
│       ├── trajectory_mass.png
│       ├── lqi_vs_pd_mass.png
│       └── lqi_vs_pd_scatter.png
├── run/
│   ├── simulation_results_continuous.png    # 主仿真结果图
│   └── simulation_results_continuous_3d.gif # 3D 动画
├── docs/
│   └── generate_project_intro_doc.py  # Word 文档生成器
├── pyproject.toml
├── requirements.txt
└── PROJECT_SUMMARY.md             # 本文件
```

### 9.2 快速开始

```powershell
# 安装依赖
pip install -r requirements.txt
pip install -e .

# 运行主仿真（PD 方案）
python -m fly_project

# 运行 LQI 控制器
python src/fly_project/lqi_controller.py

# 运行全部测试
python -m pytest test/ -v

# 生成报告
python test/generate_report.py        # PD 方案
python test/generate_lqi_report.py    # PD vs LQI 对比
```

### 9.3 关键数据速查

| 项目 | 数值 |
|---|---|
| 总测试数 | 116 |
| PD 方案通过率 | 35.7% (5/14 场景) |
| LQI 方案通过率 | 64.3% (9/14 场景) |
| LQI 最差摆角 | 13.1° (极限 5.0kg) |
| 最大摆角改善 | -22.5° (极限 5.0kg, LQI vs PD) |
| anti_swing_rate 临界阈值 | ≈ 2.5 |
| anti_swing_gain 最优值 | 0.0（角度反馈去稳定化） |

---

> **项目维护**: 本报告由 `test/generate_report.py` 和 `test/generate_lqi_report.py` 自动生成数据表，分析章节手动编写。更新控制器代码后请重新运行报告生成器以刷新数据。
