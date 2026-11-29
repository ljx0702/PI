# ==================== 文件导航 ====================
# 文件作用：这里把 PaliGemma 视觉语言主干和较小的 Gemma Action Expert 组合起来。
# prefix（图像和语言）主要由视觉语言主干处理，suffix（state/noisy action）由动作专家处理，
# 两者通过 Transformer 的 attention 上下文发生交互。pi0_pytorch.py 负责准备 token，
# 本文件负责真正执行这套 Transformer 计算。
# ==================================================

from typing import Literal

import torch
from torch import nn
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma


# 把视觉语言主干和 Action Expert 组合成一个模型；prefix 和 suffix 在这里进入 Transformer。
class PaliGemmaWithExpertModel(nn.Module):
    # 这是一个内部辅助步骤，服务于上层数据转换或模型流程；先看它的调用方，再看这里的具体实现。
    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        # 创建 Hugging Face 配置对象，再把 OpenPI 的宽度、层数、头数写进去。
        # 配置只描述结构；下面构造模型后，还需要另外加载 checkpoint 才有训练好的权重。
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None
        # 动作专家不需要自己的词表查表层：它接收的已是 action_in_proj 生成的浮点特征。
        # 图像和文本 embedding 仍由 PaliGemma 那一侧负责。

        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            # 遍历注册的参数名称和 Parameter 对象；命中列表的视觉 embedding、归一化参数保留 float32。
            # 其余参数可以用 bfloat16 节省内存；这不是冻结参数，是否训练仍由梯度设置决定。
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    # 把像素图像送入视觉编码器，得到可以和语言 token 拼接的 image embeddings。
    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    # 把离散 token id 映射成语言 embedding；π0.5 的离散 state 也会通过这条 token 路径进入 prefix。
    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    # 执行 Transformer 的 prefix/suffix 计算，返回隐藏特征及可选 K/V 缓存；loss 在外层 PI0Pytorch 中计算。
    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        # 这层返回 prefix/suffix 隐藏特征和缓存，本身不构造 x_t 或计算 MSE。
        # inputs_embeds 是两个元素的列表：[prefix,suffix]；None 表示该分支本次不计算。
        # 类型中的 | None 表示允许 None，后面的 = None 才是省略参数时使用的默认值。
        # 类型标注供阅读和检查工具使用，不自动做运行时强制校验。
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            # 只有 prefix：推理开始时计算图像/语言上下文，并生成后续步骤复用的 K/V。
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            # 只有 suffix：动作专家读取已有 prefix K/V，计算当前带噪动作的隐藏特征。
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.paligemma.language_model, self.gemma_expert.model]
            # 同时提供 prefix/suffix 时，逐层取两套参数分别处理各自 token。
            # 两路特征宽度可以不同，但注意力交互要求投影后的头维度能够兼容。
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            # Check if gradient checkpointing is enabled for any of the models
            use_gradient_checkpointing = (
                hasattr(self.gemma_expert.model, "gradient_checkpointing")
                and self.gemma_expert.model.gradient_checkpointing
                and self.training
            ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

            # Force enable gradient checkpointing if we're in training mode and the model supports it
            if self.training and hasattr(self.gemma_expert.model, "gradient_checkpointing"):
                if not self.gemma_expert.model.gradient_checkpointing:
                    print("Forcing gradient checkpointing to be enabled for Gemma expert model")
                    self.gemma_expert.model.gradient_checkpointing = True
                use_gradient_checkpointing = True

            # Debug gradient checkpointing status
            if hasattr(self, "_debug_gc_printed") and not self._debug_gc_printed:
                print(f"Gemma expert model gradient checkpointing: {use_gradient_checkpointing}")
                print(f"Model training mode: {self.training}")
                print(
                    f"Gemma expert model has gradient_checkpointing attr: {hasattr(self.gemma_expert.model, 'gradient_checkpointing')}"
                )
                if hasattr(self.gemma_expert.model, "gradient_checkpointing"):
                    print(
                        f"Gemma expert model gradient_checkpointing value: {self.gemma_expert.model.gradient_checkpointing}"
                    )
                self._debug_gc_printed = True

            # Define the complete layer computation function for gradient checkpointing
            def compute_layer_complete(layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond):
                models = [self.paligemma.language_model, self.gemma_expert.model]
                # 同时提供 prefix/suffix 时，逐层取两套参数分别处理各自 token。
                # 两路特征宽度可以不同，但注意力交互要求投影后的头维度能够兼容。

                query_states = []
                key_states = []
                value_states = []
                gates = []
                for i, hidden_states in enumerate(inputs_embeds):
                    # enumerate 同时给出序号和元素，i=0 对应 prefix，i=1 对应 suffix。
                    # 因此 models[i]、adarms_cond[i] 都与当前这路 token 一一对应。
                    layer = models[i].layers[layer_idx]
                    hidden_states, gate = layer.input_layernorm(hidden_states, cond=adarms_cond[i])  # noqa: PLW2901
                    # 先归一化；π0.5 专家还使用 flow time 条件生成调节信号和残差门控。
                    # 两个返回值用逗号解包，gate 会保留到后面的残差连接使用。
                    gates.append(gate)

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                    # *input_shape 展开 [B,S]，-1 让 view 根据总元素数推算头数。
                    # 后面 Linear→view→transpose 把 [B,S,heads×d] 变为 [B,heads,S,d]。
                    query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    # Q/K/V 是三个投影后的张量，q_proj/k_proj/v_proj 本身是持有权重的层对象。
                    # Q 的头数和 K/V 的头数可能不同（GQA）；不能一概当成三个相同 shape。

                    query_states.append(query_state)
                    key_states.append(key_state)
                    value_states.append(value_state)

                # Concatenate and process attention
                query_states = torch.cat(query_states, dim=2)
                key_states = torch.cat(key_states, dim=2)
                value_states = torch.cat(value_states, dim=2)
                # Q/K/V 都沿 token 轴拼接两路序列，形成联合注意力的输入。
                # 现在每个 query 能否看某个 key，由上层传下来的 attention_mask 决定。

                dummy_tensor = torch.zeros(
                    query_states.shape[0],
                    query_states.shape[2],
                    query_states.shape[-1],
                    device=query_states.device,
                    dtype=query_states.dtype,
                )
                cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, position_ids)
                query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, unsqueeze_dim=1
                )
                # RoPE 依据 position_ids 旋转 Q/K 的特征，给注意力加入相对位置线索；V 不在这里旋转。
                # 这里 position_ids 是 token 位置，并不是 action chunk 的真实时间戳。

                batch_size = query_states.shape[0]
                scaling = self.paligemma.language_model.layers[layer_idx].self_attn.scaling

                # Attention computation
                att_output, _ = modeling_gemma.eager_attention_forward(
                    self.paligemma.language_model.layers[layer_idx].self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    scaling,
                )
                # 这次调用内部完成缩放点积、mask、softmax 和对 V 的加权求和。
                # 返回注意力结果及附加输出，_ 表示这里不使用第二个返回值。
                # Get head_dim from the current layer, not from the model
                head_dim = self.paligemma.language_model.layers[layer_idx].self_attn.head_dim
                att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)
                # 把多头结果合并成最后一个特征维。这里源码写死 8 个头，不能泛化成任意配置都适用。
                # reshape 允许必要时复制数据；不同于 view 对内存布局的限制。

                # Process layer outputs
                outputs_embeds = []
                start_pos = 0
                for i, hidden_states in enumerate(inputs_embeds):
                    # enumerate 同时给出序号和元素，i=0 对应 prefix，i=1 对应 suffix。
                    # 因此 models[i]、adarms_cond[i] 都与当前这路 token 一一对应。
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
                    # 用 start_pos:end_pos 从联合序列里取回当前路的 token，再过该路自己的输出投影。
                    # 这就是“注意力上下文交互，但两路仍使用各自网络参数”的落点。

                    # first residual
                    out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                    after_first_residual = out_emb.clone()
                    # 保存第一次残差之后的特征，后面的 MLP 输出会再与它做第二次残差连接。
                    # clone 复制张量数据，但不会像 detach 那样切断梯度。
                    out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
                    # Convert to bfloat16 if the next layer (mlp) uses bfloat16
                    if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                        out_emb = out_emb.to(dtype=torch.bfloat16)

                    out_emb = layer.mlp(out_emb)
                    # 逐 token 的前馈网络进行非线性特征变换；不在这里混合不同 token。
                    # token 之间的信息交流发生在前面的 attention，这里主要加工每个 token 的通道特征。
                    # second residual
                    out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
                    outputs_embeds.append(out_emb)
                    start_pos = end_pos

                return outputs_embeds

            # Process all layers with gradient checkpointing if enabled
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        adarms_cond,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
                    )

                # Old code removed - now using compute_layer_complete function above

            # final norm
            # Define final norm computation function for gradient checkpointing
            def compute_final_norms(inputs_embeds, adarms_cond):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    # enumerate 同时给出序号和元素，i=0 对应 prefix，i=1 对应 suffix。
                    # 因此 models[i]、adarms_cond[i] 都与当前这路 token 一一对应。
                    out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # Apply gradient checkpointing to final norm if enabled
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms, inputs_embeds, adarms_cond, use_reentrant=False, preserve_rng_state=False
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values
