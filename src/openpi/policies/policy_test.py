# ==================== 文件导航 ====================
# 文件作用：这是 policy 层的最小行为测试。它不验证模型是否学会任务，主要验证输入输出接口、action chunk broker
# 等基础连接是否能工作。读测试可以反过来理解调用方期望的 policy API。
# ==================================================

from openpi_client import action_chunk_broker
import pytest

from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


@pytest.mark.manual
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def test_infer():
    # @pytest.mark.manual 标记需要手动安排的测试，运行依赖实际 checkpoint 和相关环境。
    # 这里创建 ALOHA 策略并用随机观测检查接口 shape，不能证明机器人能完成任务。
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)
    # 断言返回 [H,14]：H 由模型配置决定，14 是经过 ALOHA 输出适配后的真实动作维数。


@pytest.mark.manual
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )
    # broker 包住一次预测整块动作的策略，每次对外调用提供一步动作。
    # 这里配置只用 chunk 前一半：缓存用完再推理，演示预测步数与实际执行步数可以不同。

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)
        # 单次 broker 返回 [14]，对比上一个测试的 [H,14]，区别是动作块与单步控制。
