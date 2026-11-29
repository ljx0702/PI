# ==================== 文件导航 ====================
# 文件作用：这里定义数据字段和数值的变换积木。Repack 解决字段名/schema，Normalize 解决数值尺度，
# DeltaActions 解决动作语义，PadStatesAndActions 解决统一 tensor shape，TokenizePrompt 负责文本/离散输入。
# 这些变换被 config.py 组装、被 data_loader.py 按顺序执行；推理输出还会沿相反方向经过 Unnormalize/AbsoluteActions。
# ==================================================

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import re
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import numpy as np
from openpi_client import image_tools

from openpi.models import tokenizer as _tokenizer
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize

DataDict: TypeAlias = at.PyTree
NormStats: TypeAlias = _normalize.NormStats


T = TypeVar("T")
S = TypeVar("S")


@runtime_checkable
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class DataTransformFn(Protocol):
    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    # Protocol 描述需要支持的接口：对象要能接收 data 并返回转换结果。
    # 实现 __call__ 后，transform(data) 就会执行该方法；各步骤因此能用相同方式串接。
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
# 保存输入和输出 transform 的有序列表；config.py 用它组装完整数据管道。
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))
        # *self.inputs 把原有序列展开，再接新 inputs；输出端则把新 outputs 放在前面。
        # 原因是输入若先做 A 再做 B，恢复时通常要先撤销 B 再撤销 A；这里返回新 Group。


@dataclasses.dataclass(frozen=True)
# 按顺序执行一组 transform，把多个小步骤组成一个整体。
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
            # for 按列表顺序逐个调用，上一步返回的 data 覆盖当前变量，接着成为下一步输入。
            # 这是整个数据管道“顺序有意义”的具体实现。
        return data


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
# 只改变字段结构，不改变数值语义；把 observation.images、observation.state、action 等原始 key 映射成统一 key。
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: at.PyTree[str]

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)
        return jax.tree.map(lambda k: flat_item[k], self.structure)
        # self.structure 是新结构模板，叶子 k 是旧字段路径；lambda 按路径取实际数值。
        # 只重组字段，不对数值做归一化，也不会把 absolute action 自动改成 delta。


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if self.prompt is not None and "prompt" not in data:
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
# 把 state/action 从机器人原始尺度变成模型训练尺度；训练和推理必须使用匹配的 norm stats。
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    # 这里选择 z-score 或 quantile normalization；它必须和 checkpoint/数据资产中的统计量匹配。
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    # 若使用分位数归一化，检查统计量是否包含 q01 和 q99。
    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)
        # 逐维 z-score：减训练数据均值、除标准差，1e-6 是防止除零的小量。
        # 统计量 [D] 可以沿动作时间轴广播到 [H,D]，不需要每一帧各有一套均值。

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        # q01→约 -1，q99→约 +1；这里没有 clip，超出分位数范围的样本仍可超过 [-1,1]。
        # 这是分位数缩放，不应误解为强行把所有样本限制在这个区间。


@dataclasses.dataclass(frozen=True)
# 把模型输出从归一化空间恢复到机器人物理尺度，是 action 发给控制器前的必要步骤。
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    # 若使用分位数归一化，检查统计量是否包含 q01 和 q99。
    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _unnormalize(self, x, stats: NormStats):
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        # 模型可能输出 32 维，而统计量只覆盖真实机器人维度；均值补 0、标准差补 1。
        # 于是填充维度不会套用不存在的机器人统计量，之后由输出适配器裁掉。
        return x * (std + 1e-6) + mean

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class ResizeImages(DataTransformFn):
    height: int
    width: int

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        return data


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class SubsampleActions(DataTransformFn):
    stride: int

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        data["actions"] = data["actions"][:: self.stride]
        return data


@dataclasses.dataclass(frozen=True)
# 把指定动作维度从绝对目标转换成相对当前 state 的 delta；这样模型学习的是变化量。
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        # 先用 where(mask,state,0) 仅选要做 delta 的状态分量，再在 -2 处加动作时间轴。
        # [D]→[1,D]，广播到 [H,D]，所有未来目标都减同一个当前 state。
        # 因此 delta 不是相邻动作 a[t+1]-a[t]；-= 会原地修改所选数组区域。
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
# 把 delta action 加回当前 state，恢复机器人控制器需要的绝对动作。
class AbsoluteActions(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        # 与 DeltaActions 成对：在同一组维度把当前 state 加回去，恢复绝对目标。
        # 必须使用与本次预测对应的状态，否则即使 delta 正确也会偏离目标。
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
# 把 prompt 转换成语言模型需要的 token id 和 mask；π0.5 还可以把离散 state 接到这条路径。
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            # := 保存取出的 prompt 并检查是否缺失；pop 同时从字典移除原字段。
            # 后面用 tokenized_prompt 及其 mask 替换文字字段，避免原始字符串继续进入张量计算。
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        # 两个返回值分别是整数 token id 和有效位置 mask；逗号完成序列解包。
        # π0 默认传 state=None；π0.5 默认传归一化后的 state，使状态离散化信息进入语言前缀。
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}
        # **data 展开旧字典所有键值，再加入 token 字段，返回新字典。
        # 与函数调用中的 **kwargs 类似，都是展开映射，但这里用途是构造字典。


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class TokenizeFASTInputs(DataTransformFn):
    # 这是 FAST 分支，编码离散动作 token，与 π0/π0.5 连续动作流匹配不同。
    # 只学本次主线时可先识别它的边界，再回到 TokenizePrompt 和 PadStatesAndActions。
    tokenizer: _tokenizer.FASTTokenizer

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            # := 保存取出的 prompt 并检查是否缺失；pop 同时从字典移除原字段。
            # 后面用 tokenized_prompt 及其 mask 替换文字字段，避免原始字符串继续进入张量计算。
            raise ValueError("Prompt is required")

        if not isinstance(prompt, str):
            prompt = prompt.item()

        state, actions = data["state"], data.get("actions")
        tokens, token_mask, ar_mask, loss_mask = self.tokenizer.tokenize(prompt, state, actions)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "token_ar_mask": ar_mask,
            "token_loss_mask": loss_mask,
        }


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class ExtractFASTActions(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer
    action_horizon: int
    action_dim: int

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data:
            return data
        # Model outputs are saved in "actions", but for FAST models they represent tokens.
        tokens = data.pop("actions")
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), self.action_horizon, self.action_dim)
        return {
            **data,
            "actions": actions,
        }


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        # 数据集样本可能只保存任务编号；先转为整数，再去 tasks 映射中找对应语言指令。
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}


@dataclasses.dataclass(frozen=True)
# 把不同机器人维度的 state/action 补零到统一模型维度；它只解决 shape，不自动解决跨机器人语义。
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        # 真实 state 如 [7] 补成 [32]，actions 如 [H,7] 补成 [H,32]。
        # axis=-1 表示只扩最后的特征轴，不能在时间轴补出未来动作标签。
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    """Transform the structure of a nested dictionary using a set of patterns.

    The transformation is defined using the `patterns` dictionary. The keys are the
    input keys that should be matched and the values are the new names inside the output
    dictionary. If the value is None, the input key is removed.

    Both keys and values should represent flattened paths using '/' as the separator.
    Keys can be regular expressions and values can include backreferences to the
    matched groups (see `re.sub` for more details). Note that the regular expression
    must match the entire key.

    The order inside the `patterns` dictionary is important. Only the first pattern that
    matches the input key will be used.

    See unit tests for more examples.

    Args:
        patterns: A mapping from old keys to new keys.
        tree: The nested dictionary to transform.

    Returns:
        The transformed nested dictionary.
    """
    data = flatten_dict(tree)

    # Compile the patterns.
    compiled = {re.compile(k): v for k, v in patterns.items()}
    # 字典推导式预编译重命名规则：键是正则表达式，值是新路径或 None。
    # 随后按顺序找第一个匹配规则，None 表示删除该字段，未匹配则保留原名。

    output = {}
    for k in data:
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # Use the original key if no match is found.
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # Validate the output structure to make sure that it can be unflattened.
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        # 每个轴用 (前补多少,后补多少) 描述，只有目标轴尾部补 target_dim-current_dim 个值。
        # 例如 [H,7]→[H,32] 时宽度设置为 [(0,0),(0,25)]；已有维度过大时本函数不裁剪。
        return np.pad(x, pad_width, constant_values=value)
    return x


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    # *dims 把任意多个位置参数收集成元组。正数生成 True 段，负数生成 False 段。
    # 例 make_bool_mask(6,-1,6,-1) 表示两条手臂的关节做 delta，两只夹爪保持绝对值。
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


# 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
