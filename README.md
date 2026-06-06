# Fly Project

一个面向课程展示的四旋翼吊挂负载仿真项目，包含连续绳索张力主仿真和控制器对比实验。

## 项目内容

- 主仿真：连续绳索张力模型下完成拉紧吊绳、起吊、运输、缓降和接地放置。
- 控制器对比：同一模型下对比 LQR 与 SMC 的轨迹跟踪和摆角表现。
- 文档生成：自动生成适合归档或汇报的项目介绍文档。

## 目录结构

```text
fly_project/
├─ src/
│  └─ fly_project/
│     ├─ __init__.py
│     ├─ __main__.py
│     ├─ main.py
│     └─ compare_controllers.py
├─ docs/
│  ├─ generate_project_intro_doc.py
│  └─ _formula_assets/
├─ data/
├─ run/
├─ test/
├─ requirements.txt
└─ README.md
```

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

运行主仿真：

```powershell
python -m fly_project
```

主仿真会生成以下结果：

- [run/simulation_results_continuous.png](run/simulation_results_continuous.png)：包含位置、高度、摆角、受力、俯仰角和缓降区域标注的结果图
- [run/simulation_results_continuous_3d.gif](run/simulation_results_continuous_3d.gif)：带参考路径、绳索状态和受力文本的 3D 动画

运行控制器对比：

```powershell
python -m fly_project.compare_controllers
```

生成项目介绍文档：

```powershell
python docs/generate_project_intro_doc.py
```

## 说明

- run 目录用于存放仿真结果图和动画。
- docs 目录用于放说明材料和文档生成脚本。
- src 布局下需要先执行 pip install -e .，或者把 src 加入 PYTHONPATH，之后才能直接 import fly_project 或 python -m fly_project。
- 当前主入口是连续绳索张力版本，包含缓降窗口、区域标注、绳索张力、地面支撑力和 3D 导出。
- compare_controllers.py 仍然保留为较早的控制器对比实验脚本，不等同于主仿真物理模型。