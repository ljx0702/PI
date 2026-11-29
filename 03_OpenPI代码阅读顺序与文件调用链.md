# OpenPI 复习路线：15 个教学文件怎样连起来、何时使用

> 本文针对当前 `learn` 分支的精简 PyTorch 阅读树。建议先用 `pi0_aloha` 跟一遍完整流程，再把配置换成 `pi05_aloha`，只追差异分支。完整 `main` 分支还有 `models/model.py`、`models/tokenizer.py`、JAX 模型、WebSocket 服务等依赖；这里的 15 个文件不是独立可运行的完整仓库。

## 先记住一张总图

```text
训练时：
配置名 ─ get_config ─ TrainConfig ─┬─ Pi0Config ─ PI0Pytorch
                                   └─ DataConfig ─ data_loader ─ 原始样本
                                                     │
                                repack → 机器人变换 → Normalize → 模型变换
                                                     │
                                    (Observation, 真实动作块 [B,H,D])
                                                     │
                              model.forward → flow loss → backward/optimizer
                                                     │
                                                 checkpoint

推理时：
配置名 + checkpoint ─ create_trained_policy ─ Policy
机器人观测 ─ Policy.infer ─ 输入变换 ─ sample_actions ─ 输出反变换 ─ 动作块
     ↑                                                                    │
     └──────────────客户端执行若干步、再次观测─────────────────────────────┘
```

配置对象是“施工图”，训练 loader 和推理 Policy 才是真正处理数据的执行路径。`config.py` 里的许多 `TrainConfig(...)` 只是可选配方，并不会从上到下全部依次训练。

## 第一遍阅读顺序：从输入输出契约到完整闭环

| 顺序 | 文件与重点入口 | 读完应能回答 | 第一遍可暂跳过 |
|---|---|---|---|
| 1 | `src/openpi/models/pi0_config.py`：字段、`__post_init__`、`inputs_spec` | 模型 `D/H`、观测字段、π₀/π₀.₅开关是什么？ | LoRA、冻结过滤器、JAX `create()` 细节 |
| 2 | `src/openpi/training/config.py`：`DataConfig`、`ModelTransformFactory`、`TrainConfig`、`pi0_aloha` / `pi05_aloha`、`get_config` | 一份配方怎样选模型、数据、归一化和变换？ | 其他机器人和低显存微调配方 |
| 3 | `src/openpi/policies/aloha_policy.py`：`AlohaInputs/Outputs` | ALOHA 原始相机、状态、动作怎样统一？ | 夹爪几何公式细节 |
| 4 | `src/openpi/transforms.py`：`RepackTransform`、`DeltaActions`、`Normalize`、`TokenizePrompt`、`PadStatesAndActions` | 每一步改变字段、数值尺度还是形状？逆操作在哪儿？ | FAST 专属变换和字典工具函数 |
| 5 | `src/openpi/training/data_loader.py`：`create_torch_dataset`、`transform_dataset`、`create_data_loader` | 当前观测怎样配上未来 `H` 步标签并组成 batch？ | RLDS、JAX sharding、worker 调度 |
| 6 | `src/openpi/models_pytorch/preprocessing_pytorch.py`：`preprocess_observation_pytorch` | 图像尺寸/布局、缺失相机 mask、训练增强怎样处理？ | 旋转网格的逐像素推导 |
| 7 | `src/openpi/models_pytorch/pi0_pytorch.py`：`__init__` → `embed_prefix` → `embed_suffix` → `forward` → `sample_actions` → `denoise_step` | 条件 token 和带噪动作如何得到速度与动作块？ | 编译、梯度重计算、显存优化 |
| 8 | `src/openpi/models_pytorch/gemma_pytorch.py`：`PaliGemmaWithExpertModel.forward` | 两路参数怎样经 Q/K/V、mask、残差、MLP 协作？ | 调试输出、混合精度实现细节 |
| 9 | `scripts/train_pytorch.py`：`train_loop` | loss 怎样反传更新参数，何时存 checkpoint？ | DDP、W&B、恢复训练的边角处理 |
| 10 | `src/openpi/policies/policy_config.py` → `policy.py` → `scripts/serve_policy.py` | 权重怎样加载，观测怎样变动作，服务何时调用它？ | 网络协议与记录器细节 |
| 11 | `droid_policy.py`、`libero_policy.py`、`policy_test.py` | 换机器人时改变的是哪一层？测试怎样调用策略？ | 不需先背所有字段 |

为什么模型核心放在训练脚本前读？因为 `train_loop` 的关键一行 `losses = model(observation, actions)` 会进入 `PI0Pytorch.forward`；先理解 `forward`，再读优化器才知道 loss 从哪儿来。真正执行时当然是脚本先启动。

## 第二遍只读“谁调用谁”

### A. 训练：一条样本从硬盘到 loss

1. 启动 `scripts/train_pytorch.py`，`main()` 调 `_config.cli()` 解析配置名，再进 `train_loop(config)`。例如选择 `pi0_aloha` 或 `pi05_aloha`。
2. `TrainConfig` 包含 `model=Pi0Config(...)` 和 `data=LeRobotAlohaDataConfig(...)`。`Pi0Config` 定义网络规格；数据 factory 的 `create(...)` 才生成完整 `DataConfig` 和三组变换。
3. `build_datasets()` 调 `data_loader.create_data_loader(config, framework="pytorch")`。其内部从 `config.data.create(...)` 得 `DataConfig`，然后建立 LeRobot 或 RLDS 数据集与 batch loader。ALOHA 路线的 `create_torch_dataset` 把 `delta_timestamps=[0/fps,1/fps,...,(H-1)/fps]` 交给 LeRobot，所以一个当前观测配上未来 `H` 个动作值。
4. `transform_dataset` 在取样时依次应用：`repack_transforms.inputs → data_transforms.inputs → Normalize → model_transforms.inputs`。`repack` 改字段位置；`AlohaInputs` 适配原始机器人数据；`DeltaActions` 若在该配方中配置，则把动作改为相对当前状态的表示；`Normalize` 改数值尺度；`ResizeImages`、`TokenizePrompt` 和 `PadStatesAndActions` 整理模型输入。注意具体有没有 delta、用均值方差还是分位数，都查选中的 `DataConfig`，不可一概而论。
5. loader 产出 `(observation, actions)`。`observation` 包括多相机图像及 mask、`state`、`tokenized_prompt` 及 mask；`actions` 是监督标签 `[B,H,D]`。`train_loop` 搬到设备后调用 `losses = model(observation, actions)`，PyTorch 的 `model(...)` 会进入 `PI0Pytorch.forward`。
6. `forward` 调 `preprocess_observation_pytorch(train=True)`；`embed_prefix` 编码图像和语言；`embed_suffix` 编码状态/动作/flow 时间；`gemma_pytorch.py` 做联合 attention；输出每个动作位置的预测速度，与 `u_t=ε-a` 算逐元素 MSE `[B,H,D]`。
7. 回到 `train_loop`，`losses.mean()` 得标量，`backward()` 算梯度，优化器更新参数；`save_checkpoint` 在配置的时机保存权重及归一化资产。`forward` 本身只算 loss，不更新权重。

把第 4 步当成一个“取样时执行的有序列表”，不要误以为 `config.py` 定义这些类时就已经处理了全部数据。

### B. 推理：一次请求从观测到机器人动作

1. `scripts/serve_policy.py::main` 先 `create_policy(args)`：由环境默认项或显式 checkpoint 得配置名、权重目录。`get_config` 查询对应 `TrainConfig`，`policy_config.create_trained_policy` 创建策略。
2. `create_trained_policy` 下载/定位 checkpoint，按文件判断加载 PyTorch `model.safetensors` 还是 JAX `params`，用训练配置构造模型，加载 checkpoint 中匹配的归一化统计；再按配置组装输入和输出两条变换链，返回 `Policy`。**PyTorch/JAX 是实现后端选择，π₀/π₀.₅ 是模型结构选择，二者不是同一维度。**
3. WebSocket 服务收到客户端观测后调用 `Policy.infer(obs)`。输入链依次做 repack、默认 prompt、机器人数据适配、归一化、图像 resize/分词/补维度，再增加 batch 维，构造 `Observation`。
4. `Policy.infer` 调 `model.sample_actions(...)`。模型预处理图像但不开训练随机增强；编码 prefix 并缓存其 K/V；从高斯噪声动作块开始，每轮调用 `denoise_step`，让 suffix 读 prefix 缓存，预测速度并更新 `x_t`。最终得到归一化的动作块 `[1,H,D]`。
5. `Policy.infer` 去掉 batch 维，输出链依次做模型输出解码（若配置了）、`Unnormalize`、机器人动作输出适配、repack 输出。若训练使用 delta，输出侧在适当步骤还原绝对动作；按真实机器人维度裁剪填充。**不能把原始 `[H,32]` 的模型输出直接当电机指令。**
6. 服务将动作返回客户端。实际下发电机、执行动作块中的多少步、何时重新观察，是客户端/机器人执行系统负责；`serve_policy.py` 只托管策略接口。

如果只在 Python 中直接调用 `create_trained_policy` 和 `Policy.infer`，不启动 WebSocket，`serve_policy.py` 不参与；如果只训练，`policy.py` 与 `serve_policy.py` 也不在每个 batch 的调用链上。

## “这几个文件”逐一定位：何时被用到

| 文件 | 何时用到 | 它交给下一站什么 |
|---|---|---|
| `models/pi0_config.py` | 读取配置、构造模型或 fake 数据规格时 | 模型类型、维度、`pi05`、token 上限 |
| `training/config.py` | 启动训练/加载策略时先查配方；创建数据配置时再调用 factory | `TrainConfig`、`DataConfig`、有序变换组 |
| `policies/aloha_policy.py` | 选 ALOHA 数据/环境时 | ALOHA 字段与控制量的统一表示及逆变换 |
| `policies/droid_policy.py` | 选 DROID 时 | DROID 相机/状态/动作适配 |
| `policies/libero_policy.py` | 选 LIBERO 时 | LIBERO 观测/动作适配 |
| `transforms.py` | 训练每次取样、推理每次请求及输出恢复时 | 改过字段/尺度/编码的字典 |
| `training/data_loader.py` | 训练取 batch 时 | `(Observation, actions)` |
| `models_pytorch/preprocessing_pytorch.py` | 模型每次 `forward` 或 `sample_actions` 开始时 | 模型可用图像、mask、语言 token、state |
| `models_pytorch/pi0_pytorch.py` | 训练算 loss；推理生成 action chunk | loss 或 `[B,H,D]` 动作 |
| `models_pytorch/gemma_pytorch.py` | `pi0_pytorch.py` 每次计算 Transformer 时 | prefix/suffix 的上下文特征 |
| `scripts/train_pytorch.py` | 启动训练时 | 更新后的参数和 checkpoint |
| `policies/policy_config.py` | 推理前装配策略时，通常一次 | 已加载的 `Policy` |
| `policies/policy.py` | 每次 `infer` 请求 | 机器人格式的动作和计时信息 |
| `scripts/serve_policy.py` | 要对外提供 WebSocket 服务时 | 服务器接收请求/返回推理结果 |
| `policies/policy_test.py` | 测试时 | `create_trained_policy` / `infer` 的接口示例 |

三个机器人适配文件是**按配置择一**，不是依次通过 ALOHA、DROID、LIBERO。`config.py` 与 `pi0_config.py` 也不是同级的两个训练脚本：前者选整套实验，后者描述模型规格。

## 常见断点：看到某个变量以后向哪儿追

- 看见 `pi05=True`：先到 `Pi0Config.__post_init__` 看默认值，再到 `ModelTransformFactory` 看分词分支，再到 `TokenizePrompt` 看 `state` 是否传给 tokenizer，最后到 `PI0Pytorch.embed_suffix` 和 `gemma_pytorch.py` 看时间条件。
- 看见 `model(observation, actions)`：到 `PI0Pytorch.forward`，不要跳到 `sample_actions`；后者只在推理用。
- 看见 `tokenized_prompt`：向前追 `TokenizePrompt` 和完整 `main` 分支的 `models/tokenizer.py`；向后追 `embed_prefix` 的语言 embedding。
- 看见 `actions [B,H,D]`：向前追 `create_torch_dataset` 的 `delta_timestamps` 和变换链；向后追 `forward` 的插值与 loss，或 `sample_actions` 的积分输出。
- 看见 `adarms_cond`：从 `embed_suffix` 的 π₀.₅分支追到 `PaliGemmaWithExpertModel.forward` 的每层归一化；它不是新建一个普通文本 token。
- 看见 `past_key_values`：只在推理的 prefix 缓存路径中；每个去噪轮次复用固定的图像/语言条件，变化的是当前噪声动作和 flow 时间。
- 看见 `norm_stats`：训练来自数据配置/资产，推理优先使用 checkpoint 中对应资产；反归一化必须用与训练匹配的统计量。

## 复习时做两个手绘练习

1. 选 `pi0_aloha`，从原始 ALOHA 观测画到 `Policy.infer` 的最终动作：标出哪个文件改字段、哪个文件归一化、哪个函数生成动作、哪里反归一化。把每一步是“配置时创建”还是“每次请求执行”写在旁边。
2. 只把配置换成 `pi05_aloha`，沿 `state` 和 `flow t` 画两条线：`state` 如何进入 prefix；`t` 如何通过 `adarms_cond` 进入专家层。其它共同流程不重画。

完成标准：能解释一次训练为什么有真实 `actions` 而一次推理没有；能从 `get_config` 追到模型实际运行；能说清 `policy_config.py` 组装与 `policy.py` 执行的差别；能指出状态离散化的细节为什么要去完整 `main` 分支找。
