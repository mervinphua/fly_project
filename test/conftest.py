"""pytest 共享 fixtures — 为所有测试提供可复用的仿真实例和结果。"""
import pytest
import numpy as np

from fly_project.main import (
    ContinuousQuadrotorPayloadSim,
    ConstantWind,
    NoWind,
    SineGustWind,
    RandomGustWind,
    run_simulation,
    compute_metrics,
)


# ---------------------------------------------------------------------------
# 仿真实例 fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def default_sim():
    """默认配置的仿真对象（复用，避免重复构造）。"""
    return ContinuousQuadrotorPayloadSim(payload_mass=1.0)


@pytest.fixture(scope='module')
def heavy_sim():
    """重载仿真对象：负载质量 2.5 kg。"""
    return ContinuousQuadrotorPayloadSim(payload_mass=2.5)


@pytest.fixture(scope='module')
def light_sim():
    """轻载仿真对象：负载质量 0.5 kg。"""
    return ContinuousQuadrotorPayloadSim(payload_mass=0.5)


@pytest.fixture(scope='module')
def no_wind_sim():
    """无风仿真对象。"""
    return ContinuousQuadrotorPayloadSim(payload_mass=1.0, wind_profile=NoWind())


# ---------------------------------------------------------------------------
# 预运行仿真结果 fixtures（module 级别，每个模块只跑一次）
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def default_result():
    """默认配置的仿真结果元组。"""
    return run_simulation(payload_mass=1.0)


@pytest.fixture(scope='module')
def no_wind_result():
    """无风条件下的仿真结果。"""
    return run_simulation(payload_mass=1.0, wind_profile=NoWind())


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def simulation_metrics(result):
    """从 run_simulation 返回的元组中提取 metrics 字典。"""
    sim, t, states, drone_refs, payload_refs, controls, interactions = result
    return compute_metrics(t, states, drone_refs, payload_refs, controls, interactions)
