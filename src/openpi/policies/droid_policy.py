# ==================== 文件导航 ====================
# 文件作用：这是 DROID 机器人的输入输出适配器。整体职责与 ALOHA 类似，但 DROID 的相机字段、
# 状态布局和动作编码不同。重点看 __call__：它把机器人数据转换为统一模型输入，或把统一 action 解码回 DROID 格式。
# ==================================================

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def make_droid_example() -> dict:
    """Creates a random input example for the Droid policy."""
    return {
        "observation/exterior_image_1_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.random.rand(7),
        "observation/gripper_position": np.random.rand(1),
        "prompt": "do something",
    }


# 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
        # 此分支假设浮点图像在 [0,1]，乘 255 并转 uint8，统一到后续图像工具要求的表示。
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class DroidInputs(transforms.DataTransformFn):
    # Determines which model will be used.
    model_type: _model.ModelType

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: dict) -> dict:
        gripper_pos = np.asarray(data["observation/gripper_position"])
        if gripper_pos.ndim == 0:
            # Ensure gripper position is a 1D array, not a scalar, so we can concatenate with joint positions
            gripper_pos = gripper_pos[np.newaxis]
            # 标量 shape=() 补一维变成 [1]，才可与 7 维关节向量拼接。
            # np.newaxis 和索引中的 None 都表示增加一个长度为 1 的轴。
        state = np.concatenate([data["observation/joint_position"], gripper_pos])
        # 7 个关节位置 + 1 个夹爪位置→8 维 state；这里不是模型统一的 32 维，padding 在后续变换完成。

        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference
        base_image = _parse_image(data["observation/exterior_image_1_left"])
        wrist_image = _parse_image(data["observation/wrist_image_left"])

        match self.model_type:
            # match/case 按模型类型选择相机布局；case PI0 | PI05 的 | 表示两种模式都匹配。
            # 这里 π0 与 π0.5 共用一段代码，FAST 使用另一种相机命名和 mask 约定。
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                # We don't mask out padding images for FAST models.
                images = (base_image, np.zeros_like(base_image), wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }
        # zip(names,images) 一一配对，dict 再构成“标准相机名→图像”的字典。
        # strict=True 在数量不一致时报错，避免悄悄漏掉相机。

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
                # bytes 是编码后的字节，decode("utf-8") 把它恢复成字符串，后续 tokenizer 才能正确处理文字。
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class DroidOutputs(transforms.DataTransformFn):
    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: dict) -> dict:
        # Only return the first 8 dims.
        return {"actions": np.asarray(data["actions"][..., :8])}
        # ... 保留所有前导轴，只截最后轴前 8 项：[H,32]→[H,8]。
        # 这些值已经由上游输出变换恢复尺度，这里只负责裁出 DROID 真正使用的分量。
