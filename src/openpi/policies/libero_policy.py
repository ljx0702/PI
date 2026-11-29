# ==================== 文件导航 ====================
# 文件作用：这是 LIBERO 仿真环境的输入输出适配器。它把仿真器提供的图像、状态和任务描述转换成统一 policy 输入，
# 并把模型输出恢复成环境需要的动作。它属于部署/评测层，不是 π0 网络本身。
# ==================================================

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def make_libero_example() -> dict:
    """Creates a random input example for the Libero policy."""
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


# 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
        # 用轴名把 [C,H,W] 变成 [H,W,C]；只有检测到首维为 3 时才执行。
    return image


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class LiberoInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }
        # 外部 observation/... 字段在这里变成统一的 state、image、image_mask。
        # 第三视角缺失时填全零；π0/π0.5 将其 mask 设为 False，FAST 则按自己的约定设为 True。

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]
            # 这里只把训练标签放进输出字典，尚未补到 32 维。
            # 真正的补零由后续 PadStatesAndActions 完成，不能只按上方英文注释判断此处已 padding。

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
            # 把任务指令继续传向 tokenizer；推理客户端和训练数据最终使用相同的标准字段名。

        return inputs


@dataclasses.dataclass(frozen=True)
# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
class LiberoOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][..., :7])}
        # 截最后一维的前 7 个动作分量；state 的维数和动作的维数并不要求相同。
        # 此处裁自由度，不是只执行未来 7 步；所有动作时间步都保留。
