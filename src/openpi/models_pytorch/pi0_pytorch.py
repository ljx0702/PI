# ==================== 文件导航 ====================
# 文件作用：这是整个 OpenPI 中最值得精读的核心文件。它完成三件事：
# 1. 把图像和 prompt 变成 prefix token；
# 2. 把 state、noisy action 和 flow timestep 变成 suffix token；
# 3. 训练时计算 Flow Matching velocity loss，推理时从高斯噪声积分出 action chunk。
# 代码主线是 embed_prefix → embed_suffix → forward（训练）或 sample_actions（推理）。
# π0 与 π0.5 共用这个类，但在 state 是否进入连续 suffix、timestep 如何注入 Action Expert 等地方分叉。
# ==================================================

import logging
import math
# 导入 Python 数学库；下面的 sqrt 用于 embedding 缩放，pi 用于正弦时间编码。

import torch
from torch import Tensor
from torch import nn
# nn 提供网络层和 Module 基类。后面的 nn.Linear 会创建带有可学习权重的层对象。
import torch.nn.functional as F  # noqa: N812
# 把 functional 模块简称为 F，下面调用 F.silu 和 F.mse_loss。
# F 是函数接口，不替你保存一个层对象；不能把它简单理解为所有函数都不涉及参数。

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


# 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        # 这是当前实现的 dtype 兼容性选择：请求 bfloat16 时在 CPU 路径退回 float32。
        # 不要把上方英文注释理解为所有 CPU 和所有算子都不支持 bfloat16。
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


# 把标量 flow timestep 编码成周期性的向量，供 Action Expert 判断当前处于去噪路径的哪个位置。
def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    # dimension//2 是整数除法：一半通道给 sin，一半给 cos。linspace 生成均匀间隔的指数，
    # 下一行再把它映射成几何间隔的周期，使时间同时拥有不同频率的表示。
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    # None 在索引中增加维度：[K]→[1,K]，[B]→[B,1]。
    # 广播相乘得到 [B,K]，即每个样本的时间都乘以所有频率，不需要手写双层循环。
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    # 沿 dim=1 拼接 sin 和 cos，得到 [B,dimension]。cat 在已有维度上连接，
    # 与 stack 新建一个维度不同；这个向量接下来作为 flow time 的特征。


# 从 Beta 分布采样训练用的 flow timestep；相比均匀采样，它可以把训练重点放在指定的路径区域。
def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


# 把 padding mask 和 block mask 组合成 Transformer 的二维可见性矩阵，控制 prefix/suffix 谁能关注谁。
def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    # 沿 token 轴累加分块标记。例：[0,0,1,0,0]→[0,0,1,1,1]，
    # 表示前两个 token 是一块，后三个是一块；这不是机器人时间序号。
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    # 右侧比较得到 [B,N,N]；行是 query，列是 key，只有 key 的块号不大于 query 才可见。
    # 这里 True 表示允许关注，与示例中 masked_fill(mask,-inf) 的 True=屏蔽含义相反。
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks
    # & 是逐元素逻辑与：既满足分块可见性，又要求 query/key 不是 padding。
    # 因此 prefix 不能偷看后面的 action；同一个 action 块内可以互相看，不是逐动作因果遮挡。


# π0/π0.5 的 PyTorch 实现。训练和推理都围绕这个类展开。
class PI0Pytorch(nn.Module):
    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    # 继承 nn.Module，让这个类成为 PyTorch 模型。self 表示某个具体模型实例。
    # 训练脚本中的 model(observation, actions) 会经过 Module 的调用机制进入这里的 forward，
    # 同时保留 hooks 等框架功能；并不是创建对象时就运行 forward。
    def __init__(self, config):
        super().__init__()
        # 先初始化父类 Module 的参数和子模块管理结构。之后赋给 self 的 Linear 等层会被注册，
        # 才能由 model.parameters() 找到、被优化器更新并随模型保存。
        self.config = config
        # 这里记录当前配置是否启用 π0.5。后面 state 输入和 timestep 条件注入会根据这个开关走不同路径。
        self.pi05 = config.pi05

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
        # 创建动作输入投影：每个 D 维动作变成 C 维专家特征，D=action_dim，C=expert_width。
        # Linear(D,C) 的权重 shape 是 [C,D]，默认还有 [C] 偏置；此处创建层，尚未输入动作。
        self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)
        # 反向投影把专家特征 [B,H,C] 变成 [B,H,D] 的速度预测。
        # B 是批大小，H 是未来动作步数；这层输出的速度随后用于 loss 或 Euler 更新。

        if self.pi05:
            # π0.5 分支只创建时间 MLP：时间条件会通过 adaRMSNorm 调节专家。
            # 下面 else 是 π0：额外创建连续 state 投影，并把动作特征与时间特征拼起来送入 MLP。
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        if config.pytorch_compile_mode is not None:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.pytorch_compile_mode)
            # 用编译后的可调用对象替换采样方法，尝试加速后续推理。
            # 这一步不是下载 checkpoint，也不是训练；首次调用可能承担编译开销。

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    # 这是本文件中的一个主要步骤；先结合文件顶部的总体说明确认它在整条数据/推理链中的位置。
    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        # *args 收集位置参数，**kwargs 收集命名参数，再原样转交给 func。
        # 这里的 checkpoint 是用反向时重算换显存的技术，与保存权重文件的 checkpoint 不同。
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)
        # 把 [B,N,N] 加一个头维变成 [B,1,N,N]，可广播给所有注意力头。
        # 允许的位置加 0，不允许的位置加极大的负数，让 softmax 后相应权重接近 0。

    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def _preprocess_observation(self, observation, *, train=True):
        """Helper method to preprocess observation."""
        observation = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    # 生成与 action chunk 同 shape 的高斯噪声，作为 Flow Matching 推理的初始 x_1。
    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    # 为每个 batch 样本生成训练用 flow time；它不是机器人轨迹中的帧时间。
    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        # Beta 样本缩放到接近 (0.001,1) 的范围，避免精确落到 t=0。
        # 一次训练给每个样本一个 t；同一个样本的 H 个动作位置共用这个 t。
        return time.to(dtype=torch.float32, device=device)

    # 编码图像和语言条件。它的输出是整个 action 生成过程中不变的 prefix，因此推理时可以缓存 KV。
    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            # zip 把每个相机图像与它的有效标记配对；strict=True 要求两列表长度一致。
            # 每个相机独立编码成 [B,N_img,C_vlm]，随后才与其它相机和语言一起拼接。
            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]
            # shape[:2] 取前两个维度并解包成整数；shape 是尺寸信息，img_emb 才是特征张量。

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            # img_mask 原为 [B]，[:,None] 变 [B,1]，expand 扩展到 [B,N_img]。
            # 于是缺失相机的全部 image token 都能被 mask，而不只是屏蔽某个像素。

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)
            # 把查表得到的语言 embedding 乘以特征维度的平方根，遵循主干的 embedding 尺度约定。
            # lang_tokens 是整数编号 [B,L]，embedding 才是浮点特征 [B,L,C_vlm]。

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        # dim=1 是序列轴：把各段 token 按顺序接在一起，batch 数和特征宽度不变。
        # prefix 得到“各相机 token + 语言 token”；suffix 得到“可选 state token + H 个动作 token”。
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    # 编码 state、noisy action 和 flow timestep。这里是 π0/π0.5 state 输入方式差异最集中的位置。
    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            # 只有 π0 进入此块。state [B,D] 经投影得到 [B,C]，再增加序列维成为 [B,1,C]。
            # π0.5 跳过此块，默认已在上游 TokenizePrompt 中把 state 编入语言 token。
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            # π0 把 [B,C] 时间向量扩成 [B,H,C]，与每个动作位置配对。
            # 下一行 dim=2 拼特征轴：[B,H,C]+[B,H,C]→[B,H,2C]，不增加动作步数。
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                # SiLU(x)=x·sigmoid(x)，在两层线性变换之间引入非线性。
                # 如果只连续叠加 Linear，表达能力仍等价于一个线性/仿射变换。
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                # SiLU(x)=x·sigmoid(x)，在两层线性变换之间引入非线性。
                # 如果只连续叠加 Linear，表达能力仍等价于一个线性/仿射变换。
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb
            # π0.5 的时间特征走独立条件支路，动作 token 仍是 action_emb。
            # 这个条件会交给 Gemma 的自适应归一化层，不是把时间作为额外动作 token 拼进去。

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))
        # 动作块开头置 1，后面 H-1 个置 0：整段未来动作属于同一可见性块。
        # += 在这里扩展 Python 列表，不是张量相加；动作之间可以互相注意。

        embs = torch.cat(embs, dim=1)
        # dim=1 是序列轴：把各段 token 按顺序接在一起，batch 数和特征宽度不变。
        # prefix 得到“各相机 token + 语言 token”；suffix 得到“可选 state token + H 个动作 token”。
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    # 训练路径：构造 x_t=t·noise+(1-t)·action，预测 velocity，并返回逐元素 MSE loss。
    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        # [B]→[B,1,1]，随后能与 [B,H,D] 的 action/noise 广播相乘。
        # 例：B=2,H=50,D=32，每个样本只需一个 t，不需复制 50×32 份。
        # Flow Matching 的中间状态：把真实 action 和高斯 noise 按 flow time 线性插值，训练模型在这条路径上预测速度。
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        # t=0 时 x_t=actions，t=1 时 x_t=noise，中间值是训练构造的带噪动作。
        # 这里 actions 是数据集提供的目标动作；不是模型自己生成的标签。
        # 真实速度目标，表示从当前 action/noise 混合状态沿生成路径应该朝哪个方向移动。
        u_t = noise - actions
        # 对 x_t 关于 t 求导，得到 noise-actions，就是监督用的真实速度 u_t。
        # 它指向 t 增大的方向；推理从 1 走向 0，所以积分步长 dt 为负。

        # prefix 包含图像和语言条件；它在一次 action chunk 的多步去噪中不变，因此可以缓存。
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        # suffix 编码当前 noisy action 和 timestep；π0 还在其中加入连续 state token。
        # 一次采样中的 state 固定，随去噪步骤变化的是 noisy action 和 timestep。
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        # 只给有效 token 累计位置，padding 不增加位置计数。
        # 这些位置给 Transformer/RoPE 使用，与数据集帧号、flow t 都不是一回事。

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        # 切片保留序列最后 H 个位置，去掉可能存在的 π0 state token。
        # 得到 [B,H,C_expert] 后，输出 Linear 才把它还原为 D 维速度。
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)
            # 这里只预测当前 t 的速度 [B,H,D]；真正更新 x_t 的那一步在 sample_actions 循环里。

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        return F.mse_loss(u_t, v_t, reduction="none")
        # reduction="none" 保留每个样本、每个动作时间、每个维度的平方误差，shape=[B,H,D]。
        # 训练脚本随后用 losses.mean() 聚合成标量，再 backward；这里尚未更新任何权重。

    @torch.no_grad()
    # 推理路径：从纯高斯噪声开始，重复调用 denoise_step 做 Euler 积分，最终得到 action chunk。
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        # @torch.no_grad() 关闭本次采样的梯度记录，节省推理内存；不等同于 model.eval()。
        # noise=None 表示默认自行生成噪声；num_steps=10 表示积分次数，不是 action_horizon。
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        # inputs_embeds=[prefix_embs,None] 只计算 prefix；use_cache=True 返回每层的 K/V。
        # _ 接住但不使用 prefix 输出，缓存会在所有 denoise_step 中复用。

        dt = -1.0 / num_steps
        # 10 步时 dt=-0.1：时间从 1 向 0 走。这个步长属于生成路径，不是机器人控制周期。
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            # 显式 Euler：当前位置加“步长×预测速度”。x_t 和 v_t 都是 [B,H,D]。
            # 每次同时更新整个 action chunk；循环结束才返回生成动作。
            time += dt
        return x_t

    # 固定一个 flow timestep 执行一次去噪更新；prefix 条件可以复用，只有 suffix 中的 noisy action 在变化。
    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        # 让每个 suffix query 都能看全部有效 prefix key，得到 [B,S_suffix,S_prefix]。
        # 下面再与 suffix 自身的 mask 沿 key 轴拼接，因为 K/V 包含缓存 prefix 和当前 suffix。

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        # 切片保留序列最后 H 个位置，去掉可能存在的 π0 state token。
        # 得到 [B,H,C_expert] 后，输出 Linear 才把它还原为 D 维速度。
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
        # 这里只预测当前 t 的速度 [B,H,D]；真正更新 x_t 的那一步在 sample_actions 循环里。
