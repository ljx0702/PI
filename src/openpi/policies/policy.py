# ==================== 文件导航 ====================
# 文件作用：这里实现通用推理包装器 Policy，继承 BasePolicy 接口；Policy.infer 是外部调用模型的统一入口。
# ALOHA/DROID/LIBERO 的适配器作为输入输出变换传入 Policy。
# PolicyRecorder 是调试工具，用来记录推理输入输出，帮助把一次真机调用复盘成可分析的数据。
# ==================================================

from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


# 通用推理包装器，调用方提供 observation，内部依次执行变换、模型采样和输出变换。
class Policy(BasePolicy):
    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    # 这里的 Policy 是可直接使用的推理包装器，继承 BasePolicy 接口。
    # 它持有已加载的模型、输入变换和输出变换；不是只有方法声明的抽象类。
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        # compose 把有序变换列表封装成一个可调用对象；调用时前一步输出作为后一步输入。
        # 输入变换处理机器人数据，输出变换负责把模型动作恢复成控制器的数据格式。
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            # 把模块切换到评估模式，影响 dropout 等依赖 training 状态的行为。
            # eval 不关闭梯度；采样方法上的 no_grad 才负责不记录梯度计算图。
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    # 执行一次完整推理：输入预处理、模型采样、输出反变换和机器人动作格式转换。
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        # tree.map 遍历嵌套字典的叶子，lambda x:x 原样返回叶子。
        # 因此主要重建容器结构，不是深拷贝所有数组；不要以为其中张量都已独立复制。
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            # 把每个 NumPy 数据变成 Torch 张量，搬到配置的设备，再用 [None,...] 补 batch 维。
            # 单次机器人观测的 state [D]→[1,D]，模型仍按批量接口处理。
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        # 把通用字典变成模型约定的 Observation 对象，让采样代码通过 .state、.images 等属性读取。
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        # 同时携带输入 state 和生成 actions，是为了后续 AbsoluteActions 能把 delta 加回当前状态。
        # **sample_kwargs 将字典展开成命名参数，例如 num_steps=10、noise=...。
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
            # [0,...] 去掉本次大小为 1 的 batch 维，detach 脱离计算图，cpu 把结果移回主机。
            # 最后变成 NumPy 数组，便于输出变换和机器人通信。
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        # 执行反归一化、delta→absolute、真实自由度裁剪等已配置操作。
        # 采样刚结束的 [H,32] 数组不能跳过这些步骤就直接发给机器人。
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def metadata(self) -> dict[str, Any]:
        return self._metadata


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    # 执行一次完整推理：输入预处理、模型采样、输出反变换和机器人动作格式转换。
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)
        # Recorder 先调用被包装策略，只负责额外保存记录，不再运行第二次模型。

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        # 把本次 inputs/outputs 保存为 NumPy 文件便于复盘，随后仍把原推理结果返回给调用者。
        # 它记录的是运行数据，不是训练 checkpoint。
        return results
