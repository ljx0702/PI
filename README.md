# PI 系列学习笔记与 OpenPI 源码阅读

围绕 Physical Intelligence 的 π₀ / π₀.₅，整理中文源码注释、论文笔记、代码阅读顺序及训练/推理调用链，并扩展到 π₀.₆、π₀.₇、世界动作模型和 VLA 预训练。

本仓库保留 15 个精选 Python 文件，适合对照论文学习。它是从 [OpenPI](https://github.com/Physical-Intelligence/openpi) 整理出的阅读版本，包含中文教学注释，不是独立可运行的完整训练工程。实际运行请使用上游完整仓库。

## 推荐阅读顺序

先用 `pi0_aloha` 跟通一次训练与推理，再切换 `pi05_aloha`，重点比较 state 和 flow time 的路径。下面沿用笔记 03 中的更新版路线：先理解输入输出与模型，再看训练脚本怎样调它。

| 顺序 | 文件 | 重点 |
|---|---|---|
| 1 | [pi0_config.py](src/openpi/models/pi0_config.py) | 动作维度、动作块长度、观测规格与 `pi05` 开关 |
| 2 | [training/config.py](src/openpi/training/config.py) | `TrainConfig`、`DataConfig`、模型和数据变换的装配 |
| 3 | [aloha_policy.py](src/openpi/policies/aloha_policy.py) | 原始相机、state、action 如何适配 |
| 4 | [transforms.py](src/openpi/transforms.py) | repack、相对动作、归一化、分词、补维度与逆变换 |
| 5 | [data_loader.py](src/openpi/training/data_loader.py) | 当前观测如何配上未来动作块并组成 batch |
| 6 | [preprocessing_pytorch.py](src/openpi/models_pytorch/preprocessing_pytorch.py) | 图像布局、缺失视角 mask、训练增强 |
| 7 | [pi0_pytorch.py](src/openpi/models_pytorch/pi0_pytorch.py) | `embed_prefix → embed_suffix → forward`；`sample_actions → denoise_step` |
| 8 | [gemma_pytorch.py](src/openpi/models_pytorch/gemma_pytorch.py) | VLM 与动作专家逐层 Q/K/V、注意力掩码及时间条件 |
| 9 | [train_pytorch.py](scripts/train_pytorch.py) | loss 归约、反向传播、优化器与 checkpoint |
| 10 | [policy_config.py](src/openpi/policies/policy_config.py) → [policy.py](src/openpi/policies/policy.py) → [serve_policy.py](scripts/serve_policy.py) | 加载权重、组装策略、执行 infer、提供服务 |
| 11 | [droid_policy.py](src/openpi/policies/droid_policy.py)、[libero_policy.py](src/openpi/policies/libero_policy.py)、[policy_test.py](src/openpi/policies/policy_test.py) | 其他机器人适配及调用示例 |

完整解释见 [03：代码阅读顺序与文件调用链](03_OpenPI代码阅读顺序与文件调用链.md)，包括“谁调用谁”“何时用到”和变量追踪入口。

## 训练与推理怎么连起来

```text
训练
train_pytorch.py → get_config → TrainConfig
  ├─ model 配置 → PI0Pytorch
  └─ data 配置 → data_loader
       原始样本 → repack → 机器人适配 → Normalize → 模型输入变换
       → (Observation, 真实动作块)
       → model.forward → flow loss → backward / optimizer → checkpoint

推理
serve_policy.py → policy_config.create_trained_policy → Policy
  机器人观测 → Policy.infer → 输入变换 → sample_actions
  → prefix KV 缓存 → 反复 denoise_step → 归一化动作块
  → 反归一化 / 动作还原 / 裁剪 → 客户端执行 → 新观测
```

`config.py` 描述配方，loader 和 Policy 才真正执行变换；`forward` 用真实动作计算训练 loss，`sample_actions` 从噪声生成动作。ALOHA、DROID、LIBERO 适配器按配置选择，不是依次串联。归一化方式和是否使用相对动作，都看选中的数据配置。

## 学习笔记索引

| 笔记 | 内容 |
|---|---|
| [01：PI 系列时间线](01_PI系列模型时间线与复习要点.md) | 按时间梳理模型演进与复习要点 |
| [02：π₀ 与 π₀.₅](02_PI0与PI05架构和设计差异.md) | 架构、state、flow time、数据和训练差异 |
| [03：源码阅读路线](03_OpenPI代码阅读顺序与文件调用链.md) | 15 个文件的阅读顺序、职责和调用链 |
| [04：视觉语言到机器人控制](04_视觉语言预训练到连续机器人控制综述.md) | 视觉语言知识如何转为连续动作 |
| [05：WA / WAM / JEPA](05_WA_WAM_JEPA架构综述.md) | 世界动作与预测表征路线的架构比较 |
| [06：π*₀.₆ / RECAP](06_PI06star完整学习笔记_RECAP架构公式与训练推理.md) | 价值函数、优势条件、公式及训练推理 |
| [07：面试精炼版](07_PI系列模型演进_面试精炼版.md) | PI 系列演进的核心速查 |
| [08：VLA 预训练论文笔记](08_VLA预训练论文笔记_DM_PI_Motus_DreamZero.md) | DM、PI、Motus、DreamZero 的阶段、loss、数据和消融 |

快速复习可先看 07，再看 02 和 03；深入训练配方看 08，补充 RECAP 看 06。每篇保留原始论文链接，模型版本和实验数据以对应论文为准；后续模型笔记不代表本仓库实现了这些模型。

## 阅读后应能回答

- 一条原始观测怎样变成模型输入，哪些变换发生在配置创建时，哪些发生在取样或推理时？
- 一次训练的动作标签来自哪里，flow loss 如何构造，参数在哪里更新？
- VLM 与动作专家每层如何连接，推理时缓存哪些 K/V？
- 从 π₀ 切换到 π₀.₅，state 和 flow 时间各走哪条路径？
- 模型输出怎样恢复成机器人动作，客户端何时再次观测？

## 来源与许可

Python 代码来源于 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)，本学习版本添加了中文注释并选取部分文件。上游代码适用 Apache License 2.0，见 [LICENSE](LICENSE)。中文笔记用于学习整理，论文结论及数字请结合文中原始来源阅读。
