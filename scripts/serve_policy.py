# ==================== 文件导航 ====================
# 文件作用：这是部署入口。它把命令行参数转换成一个 Policy，启动服务端，
# 然后等待外部机器人客户端发送 observation，再返回模型生成的 action。
# 阅读顺序：先看 Args/Checkpoint，理解配置从哪里来；再看 create_policy，
# 最后看 main。这个文件本身不实现 π0 的神经网络，只负责把训练好的 checkpoint 接到服务流程上。
# ==================================================

import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""
    # Enum 定义一组有名字的选项，防止环境名称散落为任意字符串。
    # ALOHA_SIM 表示仿真环境选择，不等于 π0 或 π0.5 模型类型。

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""
    # dataclass 自动提供类似 Checkpoint(config="pi05_droid", dir="...") 的构造方式。
    # config 选择网络/数据配置，dir 指向参数文件；代码和权重必须配套。

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)
    # 联合类型表示“显式指定 checkpoint”或“使用环境默认值”。
    # default_factory=Default 在创建每个 Args 时产生一个默认对象，tyro 用这些类型生成命令行选项。


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


# 构造一个默认策略配置，主要用于没有显式指定完整配置时的启动路径。
def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        # := 在判断条件时同时把查询结果赋给 checkpoint；查不到时 get 返回 None。
        # 查到后根据 config 名称取配置，再配合 dir 创建真正的策略。
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


# 根据命令行选择的模型和机器人配置，创建可加载 checkpoint 的 Policy；这是从配置进入推理对象的关键入口。
def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        # 按对象类型分支：Checkpoint() 匹配显式指定的配置与权重，Default() 匹配默认方案。
        # 这里括号是模式匹配语法，不是在 case 中重新构造一个 checkpoint。
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


# 程序入口：解析参数并启动训练或推理流程；真正的核心计算在它调用的函数中。
def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    # 把策略交给 WebSocket 服务，host="0.0.0.0" 表示监听所有网络接口。
    # 客户端发送观测后服务调用 policy.infer；下面 serve_forever 持续等待请求。
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
    # tyro.cli 从命令行解析 Args，再交给 main。
    # 外层 __name__ 判断使这段只在直接运行脚本时执行，import 时不会自动启动服务。
