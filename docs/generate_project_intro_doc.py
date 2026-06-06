from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = ROOT / 'docs' / '四旋翼无人机吊运系统项目介绍.docx'
REQUIREMENTS_FILE = ROOT / 'requirements.txt'


def read_requirements():
    if not REQUIREMENTS_FILE.exists():
        return []

    packages = []
    for line in REQUIREMENTS_FILE.read_text(encoding='utf-8').splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith('#'):
            packages.append(cleaned)
    return packages


def set_styles(document):
    normal = document.styles['Normal']
    normal.font.name = 'Microsoft YaHei'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    normal.font.size = Pt(11)

    for style_name in ['Title', 'Heading 1', 'Heading 2']:
        style = document.styles[style_name]
        style.font.name = 'Microsoft YaHei'
        style._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')


def add_bullet(document, text):
    paragraph = document.add_paragraph(style='List Bullet')
    paragraph.add_run(text)


def add_numbered(document, text):
    paragraph = document.add_paragraph(style='List Number')
    paragraph.add_run(text)


def add_table(document, headers, rows):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        header_cells[index].text = header
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = value
    document.add_paragraph()
    return table


def build_document():
    document = Document()
    set_styles(document)

    for section in document.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    title = document.add_paragraph(style='Title')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run('四旋翼无人机吊运系统项目介绍')

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run('连续绳索张力建模、轨迹规划、PID/PD 控制、抗摆控制与控制器对比说明').bold = True

    document.add_heading('1. 项目概述', level=1)
    document.add_paragraph(
        '本项目面向四旋翼无人机吊运负载任务，建立了从吊绳拉紧、轻柔起吊、水平运输、'
        '中段风扰动抑制、制动下降到地面放置的完整仿真流程。项目重点不是只画出理想轨迹，'
        '而是让负载、绳索和地面接触以连续动力学方式参与计算，使绳索张力、地面支持力、摆角、'
        '接触前速度等指标能够反映真实控制策略的效果。'
    )
    document.add_paragraph(
        '当前 GitHub 发布版采用 src 包布局，主仿真入口为 src/fly_project/main.py，'
        '控制器对比实验入口为 src/fly_project/compare_controllers.py，运行结果统一输出到 run 目录，'
        '项目说明与文档生成脚本统一放在 docs 目录。'
    )

    document.add_heading('2. 项目目标与任务流程', level=1)
    add_bullet(document, '建立四旋翼吊挂负载的二维动力学仿真模型，并输出位置、高度、摆角、张力、支持力和姿态角等关键曲线。')
    add_bullet(document, '实现轻拿轻放：起吊阶段限制绳索张力突增，降落阶段通过单段制动下降控制接触前速度。')
    add_bullet(document, '加入路径中段侧风扰动，并通过前馈补偿和抗摆反馈降低运输阶段轨迹误差与摆角峰值。')
    add_bullet(document, '提供 LQR 与 SMC 对比脚本，用于展示不同控制策略在轨迹跟踪和摆角抑制上的差异。')

    add_table(
        document,
        ['阶段', '时间范围', '控制目标'],
        [
            ['吊绳拉紧', '0.0 s 至 2.5 s', '无人机缓慢上升至绳长附近，避免瞬时拉紧造成张力冲击。'],
            ['负载起吊', '2.5 s 至 6.5 s', '将负载从地面平稳提起并到达巡航高度，限制张力和上升速度。'],
            ['水平运输', '7.0 s 至 20.0 s', '负载跟踪 30 m 目标位置，同时抑制吊挂摆角。'],
            ['中段风扰动', '12.0 s 至 15.0 s', '在运输中段加入侧向风力，检验补偿控制和抗扰性能。'],
            ['制动下降', '20.0 s 至 34.0 s', '采用单段平滑下降参考和终端制动控制，使接地前速度连续减小。'],
            ['平台放置', '34.0 s 后', '负载稳定在目标平台附近，摆角和末端位置误差满足判定条件。'],
        ],
    )

    document.add_heading('3. 代码结构与功能分工', level=1)
    add_table(
        document,
        ['路径', '作用'],
        [
            ['src/fly_project/main.py', '主仿真程序，包含连续绳索张力模型、地面接触模型、轨迹规划、PD/PID 思想控制器、抗摆控制、结果图和 3D GIF 导出。'],
            ['src/fly_project/__main__.py', '包入口文件，支持通过 python -m fly_project 运行主仿真。'],
            ['src/fly_project/compare_controllers.py', '控制器对比实验，包含 LQR 和 SMC 两类策略，用于展示线性二次调节和滑模控制思想。'],
            ['docs/generate_project_intro_doc.py', '自动生成当前 Word 项目介绍文档，便于课程汇报、归档和 GitHub 附件更新。'],
            ['run/', '保存主仿真生成的 PNG 曲线图和 3D GIF 动画。'],
            ['requirements.txt / pyproject.toml', '声明项目运行、可视化、控制器计算和文档生成依赖。'],
        ],
    )

    document.add_heading('4. 动力学建模方法', level=1)
    document.add_paragraph(
        '主仿真采用连续绳索张力模型，而不是把负载直接固定在无人机下方。系统状态包含无人机水平位置与速度、'
        '无人机高度与速度、无人机俯仰角与角速度、负载水平位置与速度、负载高度与速度。'
        '仿真通过 scipy.integrate.solve_ivp 的 RK45 方法逐步积分，时间步长为 0.02 s。'
    )
    add_bullet(document, '无人机动力学：推力根据俯仰角分解为水平和竖直方向分量，俯仰力矩作用于转动惯量，绳索反作用力反馈到无人机。')
    add_bullet(document, '负载动力学：负载受到重力、绳索拉力、地面法向支持力、地面摩擦力等作用，水平方向和竖直方向独立积分。')
    add_bullet(document, '绳索模型：使用单向 Kelvin-Voigt 弹簧阻尼模型，只有绳长被拉伸时产生张力，避免绳索压缩这种不符合物理的情况。')
    add_bullet(document, '地面接触模型：负载接触地面时引入法向支持力与摩擦力；贴地静止阶段由地面支持力和绳索竖直分力共同平衡重力。')
    add_bullet(document, '风扰动模型：在运输路径中段施加恒定侧向风力，用于测试控制器抗扰性能。')

    document.add_paragraph('绳索张力的核心思想可以概括为：')
    add_bullet(document, '当实际绳长小于或等于标称绳长时，绳索松弛，张力为 0。')
    add_bullet(document, '当实际绳长大于标称绳长时，张力由弹性伸长项和沿绳方向相对速度阻尼项共同决定。')
    add_bullet(document, '最终张力经过非负约束，保证模型中不会出现“推压负载”的绳索力。')

    document.add_heading('5. 轨迹规划算法', level=1)
    document.add_paragraph(
        '轨迹规划使用五次多项式 smooth_polynomial 生成参考位置、参考速度和参考加速度。'
        '五次多项式在起点和终点具有零速度、零加速度条件，能够减少突然加速带来的张力冲击和摆角激发。'
        '该方法被用于吊绳拉紧、起吊、水平运输和制动下降等阶段。'
    )
    add_bullet(document, '位置尺度函数：10 tau^3 - 15 tau^4 + 6 tau^5。')
    add_bullet(document, '速度尺度函数：30 tau^2 - 60 tau^3 + 30 tau^4。')
    add_bullet(document, '加速度尺度函数：60 tau - 180 tau^2 + 120 tau^3。')
    add_bullet(document, 'tau 表示当前时间在本阶段内的归一化进度，范围为 0 到 1。')
    document.add_paragraph(
        '降落阶段采用单段制动下降参考，不再使用分段式 flare。负载高度参考从巡航高度连续下降到地面，'
        '控制器在近地阶段根据剩余高度计算允许下降速度，并对过大的下降速度施加向上制动。'
        '允许下降速度参考采用类似制动距离公式的思想，即剩余高度越小，允许的向下速度越小。'
    )

    document.add_heading('6. 主控制算法：前馈 + PD/PID 思想 + 抗摆补偿', level=1)
    document.add_paragraph(
        '主仿真控制器不是单一经典 PID，而是工程上常用的组合控制结构：轨迹加速度前馈、位置误差比例反馈、'
        '速度误差微分反馈、抗摆反馈、风扰动前馈补偿、输入限幅和平滑滤波共同作用。'
        '从 PID 角度看，主控制器主要使用 P 和 D 两个环节；未加入积分 I 环节，是为了避免吊挂系统在起吊、'
        '松绳、接地等切换过程中出现积分累积和积分饱和，从而造成张力过冲或落地冲击。'
    )
    add_bullet(document, '水平控制：根据无人机水平参考位置、参考速度、参考加速度计算水平加速度命令，形式为加速度前馈 + Kp 位置误差 + Kd 速度误差。')
    add_bullet(document, '竖直控制：根据高度参考进行 PD 跟踪，并在起吊阶段使用更小增益和速度限制，降低绳索张力峰值。')
    add_bullet(document, '推力分配：竖直加速度命令被转换为总推力，同时考虑无人机质量、负载等效质量和当前俯仰角。')
    add_bullet(document, '姿态控制：水平加速度命令被转换为期望俯仰角，随后通过俯仰角误差和角速度反馈生成力矩。')
    add_bullet(document, '输入平滑：当前控制输入由新计算值和上一时刻控制值加权得到，减少推力突变。')
    add_bullet(document, '输入限幅：推力和力矩均设置上下界，避免控制器产生不现实的执行器指令。')

    document.add_paragraph('当前主仿真的主要控制参数如下：')
    add_table(
        document,
        ['参数', '含义', '当前值'],
        [
            ['DRONE_X_KP / DRONE_X_KD', '水平位置和速度反馈增益', '1.6 / 2.4'],
            ['DRONE_Z_KP / DRONE_Z_KD', '高度位置和速度反馈增益', '10.0 / 3.4'],
            ['anti_swing_gain / anti_swing_rate_gain', '摆角和摆角速度反馈增益', '2.0 / 1.2'],
            ['WIND_COMPENSATION_GAIN', '侧风前馈补偿系数', '0.65'],
            ['PAYLOAD_BRAKE_KD', '近地下降速度制动增益', '11.0'],
            ['MAX_TERMINAL_Z_ACC', '终端制动竖直加速度上限', '6.5 m/s^2'],
        ],
    )

    document.add_heading('7. 轻拿轻放控制设计', level=1)
    document.add_paragraph(
        '轻拿轻放是本项目主仿真的重点设计目标。起吊时，控制器不会直接用大推力瞬间拉起负载，'
        '而是先让绳索逐步拉紧，再用较小上升速度和张力保护逻辑完成离地。下降时，控制器不是让负载自由落下后再强行投影到地面，'
        '而是在接触前根据剩余高度主动减小下降速度。'
    )
    add_bullet(document, '起吊阶段：限制无人机上升速度，监测绳索张力，张力过大时降低竖直加速度命令。')
    add_bullet(document, '运输阶段：抗摆反馈降低吊挂角度，避免负载在水平运动中被剧烈甩动。')
    add_bullet(document, '降落阶段：无人机参考高度加入速度前馈，使无人机在下降过程中保持对负载的上托能力。')
    add_bullet(document, '接地阶段：touchdown_approach_vz 使用接触前一帧速度计算，避免把接触投影后的 0 速度误认为真实落地速度。')

    document.add_heading('8. 风扰动与抗摆控制', level=1)
    document.add_paragraph(
        '项目在水平运输路径中段加入侧向风扰动，风力作用于无人机水平动力学。控制器使用两类方式抑制影响：'
        '第一是基于已知风力窗口的前馈补偿，第二是在绳索绷紧时对摆角和摆角速度进行反馈。'
        '这样既能降低无人机被风推偏后的轨迹误差，也能减少负载相对无人机的摆动。'
    )
    add_bullet(document, '风扰动时间窗：12.0 s 至 15.0 s，位于水平运输阶段中部。')
    add_bullet(document, '水平补偿项：按风力除以无人机质量估计扰动加速度，再乘以补偿增益加入控制命令。')
    add_bullet(document, '抗摆项：当绳索处于绷紧状态时，控制器根据摆角和摆角速度修正水平加速度命令及俯仰力矩。')

    document.add_heading('9. LQR 与 SMC 控制器对比实验', level=1)
    document.add_paragraph(
        'compare_controllers.py 是独立的控制器对比脚本，它使用较简化的四旋翼吊挂摆模型，'
        '主要用于展示 LQR 和 SMC 两类控制思想，并不完全等同于 main.py 中的连续绳索接触主模型。'
    )
    add_bullet(document, 'LQR：对系统在小角度附近进行线性化，构造 A、B 矩阵，并通过 Q、R 权重矩阵求解最优反馈增益 K。控制律形式为 u = u_hover - K(x - x_ref)。')
    add_bullet(document, 'LQR 权重：Q 矩阵强调高度、俯仰角和摆角误差，R 矩阵限制推力和力矩使用量，体现跟踪精度与控制能耗之间的折中。')
    add_bullet(document, 'SMC：构造水平和竖直方向滑模面，使用 tanh 函数替代理想符号函数，形成边界层以减小抖振。')
    add_bullet(document, '对比意义：LQR 适合线性化附近的小扰动控制，SMC 对部分非线性和扰动更鲁棒，但可能带来更强控制动作。')

    document.add_heading('10. 仿真输出与评价指标', level=1)
    add_bullet(document, 'run/simulation_results_continuous.png：包含负载/无人机位置、高度、参考路径、摆角、绳索张力、地面支持力和俯仰角。')
    add_bullet(document, 'run/simulation_results_continuous_3d.gif：展示无人机路径、负载路径、参考轨迹、绳索松紧状态、风扰动状态和受力文本。')
    add_bullet(document, '末端位置误差：用于判断负载是否准确到达目标平台。')
    add_bullet(document, '运输阶段最大摆角：用于评估水平运输过程是否稳定。')
    add_bullet(document, '放置窗口最大摆角：用于评估落地前后是否满足轻放要求。')
    add_bullet(document, '最大绳索张力：用于判断起吊和运输过程中是否存在过大拉力冲击。')
    add_bullet(document, '接触前下降速度：用于评估落地是否真实轻柔，而不是依靠数值投影制造零速度。')

    document.add_paragraph('当前验证版本的典型结果为：')
    add_table(
        document,
        ['指标', '结果'],
        [
            ['最大水平跟踪误差', '约 0.431 m'],
            ['水平 RMS 跟踪误差', '约 0.134 m'],
            ['末端负载 x 误差', '约 0.047 m'],
            ['末端负载 z 误差', '约 -0.002 m'],
            ['运输阶段最大摆角', '约 11.07 deg'],
            ['放置窗口最大摆角', '约 0.00 deg'],
            ['接触前下降速度', '约 0.134 m/s'],
            ['最大绳索张力', '约 19.75 N'],
            ['平台到达判定', 'PASS'],
        ],
    )

    document.add_heading('11. 运行方式', level=1)
    for item in [
        '安装依赖：pip install -r requirements.txt',
        '安装本地包：pip install -e .',
        '主仿真：python -m fly_project',
        '控制器对比：python -m fly_project.compare_controllers',
        '生成说明文档：python docs/generate_project_intro_doc.py',
    ]:
        add_bullet(document, item)

    document.add_heading('12. 依赖说明', level=1)
    document.add_paragraph('项目依赖主要分为数值计算、控制器计算、可视化和文档生成四类。requirements.txt 中当前包含：')
    for package in read_requirements():
        add_bullet(document, package)

    document.add_heading('13. 项目特点总结', level=1)
    add_numbered(document, '模型更接近真实吊运过程：绳索只能受拉不能受压，地面支持力和摩擦力参与动力学计算。')
    add_numbered(document, '控制策略强调工程可解释性：轨迹前馈、PD/PID 思想反馈、抗摆补偿、风扰补偿和终端制动可以分别分析。')
    add_numbered(document, '轻拿轻放有量化指标：通过最大张力、接触前速度、放置窗口摆角和末端误差评价放置质量。')
    add_numbered(document, '输出形式适合展示：静态曲线图用于分析，3D GIF 用于直观展示任务过程。')
    add_numbered(document, '仓库结构适合发布：src 包布局、requirements、pyproject、README 和 docs 文档生成脚本均已整理。')

    document.add_heading('14. 说明', level=1)
    document.add_paragraph(
        '本文档只描述当前仓库中真实存在且可运行的文件，不再引用历史版本脚本。'
        '主结果以 src/fly_project/main.py 的连续绳索张力模型为准；'
        'src/fly_project/compare_controllers.py 是控制器思想对比实验，主要用于说明 LQR 和 SMC 算法。'
        '后续如果调整控制参数或任务时间，应重新运行 python docs/generate_project_intro_doc.py 更新本 Word 文档。'
    )

    return document


def main():
    document = build_document()
    document.save(OUTPUT_FILE)
    print(f'项目介绍文档已生成: {OUTPUT_FILE}')


if __name__ == '__main__':
    main()