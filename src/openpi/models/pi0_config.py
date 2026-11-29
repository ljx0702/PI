# ==================== 文件导航 ====================
# 文件作用：这里是 π0/π0.5 的模型规格说明书。它集中定义 action_dim、action_horizon、
# 视觉语言主干、Action Expert、最大 token 长度，以及模型需要哪些输入。
# 它不做真正的前向计算；后面的 pi0_pytorch.py 会读取这里的配置来创建网络。
# 比较 π0 和 π0.5 时，先从这个文件看输入 shape 和配置差异，再去模型实现追踪差异如何生效。
# ==================================================

import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
# 保存 π0/π0.5 的结构和输入规格。它是配置对象，不是神经网络本身。
class Pi0Config(_model.BaseModelConfig):
    # @dataclasses.dataclass 自动按字段生成初始化等方法；frozen=True 限制普通字段赋值。
    # 例如 Pi0Config(pi05=True) 创建的是配置对象；神经网络对象在训练/加载路径里另建。
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    # action_dim=32 是每步动作向量长度 D，action_horizon=50 是一次预测的步数 H。
    # 例如 batch=8，则动作 shape 为 [8,50,32]；这不表示真实机器人一定有 32 个自由度。
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # 这是区分两种模型的核心开关：False 为 π0，True 为 π0.5。
    # 文件名虽然叫 pi0_config.py，仍同时支持两者，不能只靠文件名判断归属。
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    pytorch_compile_mode: str | None = "max-autotune"

    # 在 dataclass 创建后校验和补齐配置，确保 action_dim、horizon、variant 等参数彼此一致。
    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
            # 普通 self.max_token_len=... 会被 frozen 限制，因此初始化阶段显式用 object.__setattr__ 补默认值。
            # 200 if self.pi05 else 48 是条件表达式：π0.5 默认 200，π0 默认 48；不是强制覆盖用户值。
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
            # 未指定时跟随 pi05 开关；这个字段由数据变换读取，用来控制 state 是否参与 prompt tokenization。
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    @property
    @override
    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        # 这个 create 返回 JAX/Flax 的 Pi0，而 PyTorch 训练脚本直接构造 PI0Pytorch。
        # 同一份规格可以被两个后端使用，不能看到 Pi0Config 就认定是 PyTorch 模型实例。
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    # 声明模型期望的输入字段和典型 shape，是检查数据管道是否接对模型的重要契约。
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        # ShapeDtypeStruct 只描述尺寸和类型，不分配一批真正的图像。
        # *IMAGE_RESOLUTION 把 (224,224) 展开，所以该规格是 [B,224,224,3]。
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec
        # 逗号把两个结果组成元组：一个描述 observation，一个描述 [B,H,D] 动作。
        # 数据加载器中的 FakeDataset 根据这些规格生成假数据，帮助检查接口。

    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            # 这里拼的是“冻结哪些参数”的筛选规则：LoRA 微调时保留对应低秩参数可训练。
            # 不能把 freeze_filter 当成已冻结操作本身；真正应用筛选的是使用它的训练后端。
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
