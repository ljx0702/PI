# VLA 预训练论文笔记：DM₀ / DM₀.₅ / π₀ / π₀.₅ / π₀.₆ / π₀.₇ / Motus / DreamZero

> 范围：只整理各论文/官方技术资料中与训练流程、目标函数、训练数据和消融直接相关的内容。这里的“预训练”按作者自己的阶段命名；不能把 VLM 的原始视觉语言预训练、机器人数据上的 VLA 预训练、目标任务后训练混为一段。公式中的时间变量统一写作 `s∈[0,1]`，原论文符号不同的地方在对应小节说明。

## 先看训练路线

| 模型 | 机器人能力进入训练的阶段 | 主要监督 | 后续适配 |
|---|---|---|---|
| π₀ | 预训练时直接学习连续动作 | 动作 flow matching | 目标任务少量数据后训练 |
| π₀.₅ | 先用 FAST 离散动作预训练，再加连续动作专家 | 第一阶段 token CE；第二阶段 CE + flow | 同第二阶段完成家庭移动操作专门化 |
| π₀.₆ | KI：离散动作 CE 与连续动作 flow 联合训练 | CE 更新 VLM，flow 更新动作专家 | π*₀.₆ 可再用 RECAP 经验改进 |
| π₀.₇ | 延续 KI，扩大条件与数据类型 | FAST/文本 CE + 动作 flow | 论文重点评估通用模型开箱性能 |
| DM₀ | VLM 预训练 → 动作中训练 → 目标机器人后训练 | 中、后训练联合 CE + flow | 缩小到目标本体 |
| DM₀.₅ | 官方描述为多源混合训练与下游微调 | 具身推理 AR + flow 动作，动态匹配 | 下游任务微调；未公开精确阶段配方 |
| Motus | 视频专家适配 → 三专家潜动作预训练 → 目标机器人 SFT | 视频/动作双 flow，潜动作 VAE | 目标本体有标签动作 SFT |
| DreamZero | 预训练视频模型 → 机器人视频-动作联合训练 | 共享时间的联合 flow | 可选任务后训练 |

## 1. π₀：直接在机器人预训练中学连续动作

**阶段。** 用已有 PaliGemma 3B 初始化视觉语言主干，随机初始化约 300M 参数的动作专家；在跨机器人混合数据上训练 700k 步，直接预测 50 步连续动作块。实验中也训练 160k 步的 compute-parity 版本。之后用每个下游任务约 5 到 100+ 小时数据后训练。论文所谓“预训练 + 后训练”是 VLA 生命周期两段；**VLA 预训练本身不是先离散、再连续的两段式**。[原文 §IV–V](https://arxiv.org/html/2410.24164)

**目标。** 给定图像、指令、机器人状态组成的观测 `o` 和真实动作块 `A`，采样 `ε~N(0,I)` 与 flow 时间 `s`：

```math
A^s=sA+(1-s)\epsilon,\qquad
\mathcal L_{\pi_0}=\mathbb E_{o,A,s,\epsilon}
\left\|v_\theta(A^s,o,s)-(A-\epsilon)\right\|_2^2.
```

每个动作步对应一个动作 token，动作 token 之间双向注意力，并在每一层读取图像/语言/状态前缀。论文从偏向低 `s`、即高噪声区间的 Beta 分布采样时间；推理从高斯噪声出发，10 次 Euler 积分生成动作块。这里没有把 FAST token CE 作为 π₀ 的主要机器人预训练 loss。[原文 §IV、附录 A-B](https://arxiv.org/html/2410.24164)

**数据。** 以机器人时间步计：自采 **903M steps**，其中单臂 106M、双臂 797M，覆盖 68 个定义较宽的任务；再混入 OXE Magic Soup、Bridge v2、DROID 等开放数据。开放数据在**训练采样混合**中的占比为 9.1%，这不是开放数据的原始库存比例。各任务-本体组合按样本数 `n^0.43` 加权，缓和大数据集独占训练。动作/状态统一填充到最大 18 维，图像少于所需视角时掩码。[原文 §V-A](https://arxiv.org/html/2410.24164)

**相关消融。** π₀-small 不使用 VLM 初始化，约 470M 参数；预训练后的 π₀、π₀-small、OpenVLA、Octo 及 160k 步 π₀ 在五个开箱任务比较。完整 π₀ 最好，160k 版本仍超过所列基线，π₀-small 也超过 OpenVLA/Octo。π₀-small 与 π₀ 参数规模不同，因此这组结果说明 VLM 初始化有价值，但不是严格等参数消融。下游数据量曲线显示预训练模型在少量数据、尤其相近任务上通常更有利。[原文 §VI-A、VI-C](https://arxiv.org/html/2410.24164)

## 2. π₀.₅：离散动作先训，连续专家后加

**阶段。** 第一阶段 **280k 梯度步**：在广泛机器人与网络数据上，把动作块用 FAST 压成离散 token，训练标准自回归下一 token 预测；此时连续动作专家尚未承担 flow loss（公式中的 `α=0`）。第二阶段 **80k 步**：随机初始化动作专家，联合训练文本/FAST 的 CE 和连续动作的 flow loss，`α=10`；数据范围转向家庭移动操作。推理时高层子任务文本自回归生成，低层连续动作由动作专家用 10 步 flow 积分生成。[原文 §IV](https://arxiv.org/html/2504.16054)

**目标。** `y` 包含普通文本、子任务及 FAST 动作 token，`A` 是同一轨迹的连续动作块；原论文式(1)写为：

```math
A^s=sA+(1-s)\omega,\quad \omega\sim\mathcal N(0,I),
\qquad
\mathcal L=\mathbb E\left[
H(y,f_\theta^{\rm text}(o,\ell))
+\alpha\left\|\omega-A-f_\theta^{\rm act}(A^s,o,\ell,s)\right\|_2^2
\right].
```

论文这里把目标速度写成 `ω-A`，与 π₀ 常用的 `A-ε` 是**符号/积分方向约定差异**，比较模型时应看各自原式。FAST 与连续动作分支互相不可见，避免答案泄漏；VLM 和动作专家仅通过逐层联合自注意力交互。与 π₀ 相比，机器人状态改为文本 token；flow 时间由独立 MLP 编码后经每层 adaptive RMSNorm 注入动作专家。[原文 §IV-B、附录 A-E](https://arxiv.org/html/2504.16054)

**数据。** 第一阶段的五类：`MM` 约 **400 小时**移动双臂家庭操作，分布于约 **100 个家庭**；`ME` 多家庭的固定单/双臂数据；`CE` 实验室多本体多任务数据，另含 OXE；`HL` 为 MM/ME/CE 的复杂轨迹人工标子任务、可见目标框；`WD` 为 CapsFusion/COCO caption、Cambrian-7M/PixMo/VQAv2 VQA、目标定位等网络视觉语言数据。所有动作按**各数据集各维的 1%/99% 分位数**归一化到 `[-1,1]`，再按最大动作维度补零。第二阶段保留 MM、ME 中成功且长度合适的轨迹、相应 HL 与 WD；去掉 CE，并加 `VI`（专家以语言逐步指挥低层策略得到的高层语言示范）。论文没有给 ME、CE、WD 的统一小时数或精确配比。[原文 §IV-C–D](https://arxiv.org/html/2504.16054)

**相关消融。** 去掉 `ME` 或 `CE`，模拟家庭完整任务和语言跟随都明显下降；两者都去掉更差。去掉 `WD` 对完整家庭任务影响不显著，但对未见物体的语言跟随及高层子任务预测有明显影响。另有随训练家庭数量增加的泛化曲线，区分环境多样性和单一环境数据量。[原文 §V-B–E](https://arxiv.org/html/2504.16054)

## 3. π₀.₆：知识隔离的联合预训练；π*₀.₆ 是后续 RECAP

**阶段。** π₀.₆ 的基础策略从 π₀.₅ 扩展：使用 Gemma 3 4B VLM、约 860M 动作专家、更广的多机器人数据，并采用 Knowledge Insulation（KI）。在机器人预训练中**同时**学文本/FAST 离散动作和连续动作；flow 分支读取 VLM 各层表示，但其梯度对 VLM `stop-gradient`。VLM 仍由文本、FAST、网络视觉语言任务更新，故“隔离”不等于冻结 VLM。论文未公开基础 π₀.₆ 的完整总小时数及训练步数。另一个 **π*₀.₆** 在基础策略之上增加 RECAP 的离线优势条件训练和目标任务真机迭代，不应把 RECAP 误作 π₀.₆ 基础架构。[KI 原文 §5](https://arxiv.org/html/2505.23705)；[RECAP 原文 §V](https://arxiv.org/html/2511.14759)

**基础目标。** KI 论文式(4)的形式是带掩码的联合损失：

```math
\mathcal L_{\rm KI}=\mathbb E\left[
-\sum_j M_j^{\rm text}\log p_\theta(y_{j+1}\mid x_{1:j})
+\alpha M^{\rm act}\|f_\theta^{\rm act}(A^s,o,s)-(\omega-A)\|_2^2
\right],\qquad A^s=sA+(1-s)\omega.
```

`M_text` 控制有文本/FAST 监督的 token，`M_act` 控制有连续动作的样本。关键操作是对**动作专家读取的 VLM K/V**停止 flow 梯度；CE 仍能更新 VLM。π₀.₆ 论文把联合概率分为高层文本、FAST 动作、连续动作三项，正对应这些监督。论文并未把三项解释为三个彼此隔离的网络。[KI 原文 §5.1–5.2](https://arxiv.org/html/2505.23705)；[RECAP 原文 §V-A](https://arxiv.org/html/2511.14759)

**数据。** π₀.₆ 沿用 π₀.₅ 的网络视觉语言、子任务、跨机器人低层动作混合，并扩展多机器人平台。KI 论文给出的 generalist 训练集包含 **12 种机器人配置**：ARX/UR5/Franka 单臂固定平台，ARX/AgileX/Trossen/UR5 双臂固定平台，以及 mobile Trossen、ARX slate、Galaxea G1、Hexmove H1、Fibocom 等移动双臂；另含 OXE。网络数据包括 CapsFusion/COCO 图像描述、Cambrian-7M/PixMo/VQAv2 VQA、室内物体框定位。RECAP 中 π₀.₆ 的实际主干与 KI 方法论文的实验主干规格不完全相同，不能把 KI 附录的 PaliGemma 2B/300M 当成 π₀.₆ 的 4B/860M。[KI 附录 A.3](https://arxiv.org/html/2505.23705)；[RECAP §V-A、V-D](https://arxiv.org/html/2511.14759)

**相关消融。** KI 论文比较了 `joint-training`（去 stop-gradient）、去 VLM 数据、只训练 flow 的 π₀、只用 FAST 的 π₀-FAST、冻结主干等。无 stop-gradient 在若干真机任务上损害语言跟随；冻结主干又不足以适应机器人数据；去 VLM 数据削弱 generalist 能力。桌面清理 generalist 曲线中，KI 达到相近性能所需训练步数比 flow-only π₀ 少，论文报告约 **7.5 倍**的差别。π*₀.₆ 的 RECAP 消融另比较基础 π₀.₆、离线优势预训练、目标任务 SFT、再加入真机 rollouts/纠正，以及 AWR/PPO；增益属于**经验改进阶段**，不能算成 KI 本身的消融。[KI §6](https://arxiv.org/html/2505.23705)；[RECAP §VI](https://arxiv.org/html/2511.14759)

## 4. π₀.₇：用更丰富的条件吸收混合质量数据

**阶段与目标。** 延续 KI 路线：VLM 预测文本/FAST token，860M 动作专家用 flow matching 预测 50 步动作；动作 flow 梯度不回传 VLM。论文式(1)以条件策略的近似对数似然描述目标：

```math
\max_\theta\;\mathbb E_{\mathcal D}
\log\pi_\theta(A_{t:t+H}\mid o_{t-T:t},C_t).
```

实际连续动作分支仍用 flow loss，不是直接计算可解析的 `log π`。`C_t` 除任务指令，还可包含子任务文本、子目标图像、速度/质量/错误标注、控制模式。训练中子目标图像只放入 **25%** 样本；有子目标图像时再以 **30%** 概率丢子任务文本；元数据整体以 **15%** 概率丢弃、各项另以 **5%** 概率独立丢弃，使推理可用不同条件子集。[原文 §III、V-E、VI](https://arxiv.org/html/2604.15483)

**数据。** 多平台、多环境的高质量示范；此前模型评测产生的自主成功/失败轨迹；真机干预纠正；开放机器人数据；人类第一视角视频；网页目标定位/属性预测、VQA、纯文本，以及机器人/网络视频描述。训练时不只保留最优示范：低质量、失败和自主轨迹通过 episode 速度、质量、是否犯错等元数据区别。子目标图像由真实轨迹未来帧和世界模型生成图共同提供；真实目标图中 25% 取片段末端，75% 取未来 0–4 秒均匀采样。论文未给各类数据的统一总小时数或精确采样比例。[原文 §VI-A、VI-C](https://arxiv.org/html/2604.15483)

**相关消融。** T-shirt/shorts 折叠实验把数据按质量和速度筛成 top 30%、50%、80%、全部，分别有/无 episode metadata 共八个从头训练模型：无 metadata 时数据越多可能越差；有 metadata 时纳入较低质量数据仍持续改善。另比较去掉**任务多样性最高的 20%**与随机去掉 **20%**：前者在未见短任务上更差，说明改善来自多样性而非单纯数据条数。[原文 §IX-E、Fig.18](https://arxiv.org/html/2604.15483)

## 5. DM₀：VLM 预训练、中训练、后训练三段

**阶段。** ① 训练 VLM 感知与推理主干：**1.2T tokens / 370k 步**，其中 900B 一般混合、300B 高质量混合；② 加动作专家做中训练，文本/离散动作/连续动作联合监督，**200M 采样样本**、一个 epoch；③ 将机器人数据聚焦目标本体，同时保留部分视觉语言数据，**50M 采样样本**并保持同一联合目标。论文图 4 把加权采样后的第一段统计为 **1.13T tokens**，正文优化设置写 1.2T tokens，两者是不同统计口径，笔记均按原文保留。[原文 §3](https://arxiv.org/html/2602.14974v1)

**目标。** 中、后训练的两个动作表示针对同一真实动作块 `A`。VLM 用 AR CE 学具身推理文本与离散动作 token；专家用 flow 学连续动作：

```math
\tilde A=sA+(1-s)\epsilon,\quad\epsilon\sim\mathcal N(0,I),
\qquad
\mathcal L_{\rm AR}=-\mathbb E_{\mathcal D}\log p_\theta(\hat\ell\mid o,\ell),
```

```math
\mathcal L_{\rm FM}=\mathbb E_{\mathcal D,s,\epsilon}
\|v_\theta(\tilde A,o,\ell,s)-(A-\epsilon)\|_2^2,
\qquad\mathcal L=\lambda\mathcal L_{\rm AR}+\mathcal L_{\rm FM},\quad\lambda=1.
```

动作专家的 flow 梯度不更新 VLM；VLM 由自身离散动作/文本监督及非具身视觉语言样本更新。动作块长度 50，离散动作量化为 **255 bins**；这里不是 π₀.₅ 的 FAST 压缩。[原文 §2.2、§3.2](https://arxiv.org/html/2602.14974v1)

**数据。** VLM 预训练覆盖网页交错图文及 LAION/COYO 等图文对、教育题、OCR/文档、框/点 grounding 与计数、VQA、GUI、驾驶场景、机器人场景定位/空间关系 QA。中训练的五类为：视觉语言（Cambrian-737k、过滤后的 Cambrian-10M、LLaVA OneVision 1.5、自采）、具身推理（任务分解、下一子任务、两帧 Action QA、时序推理、进度）、仿真（LIBERO、RoboTwin2.0、Habitat）、单臂（Franka/UR5/ARX-5/UMI、OXE、Fuse）、双臂（自采 ALOHA、RoboMind、AgiBot Alpha、Galaxea）。机器人记录按时间步构造 50 步窗口，重复/静止片段用关键帧采样；不同监督字段用对话模板组合，论文称每种数据组合有 500 种模板。后训练保留视觉语言子集，将机器人数据收窄到目标本体。[原文 §3.1–3.3](https://arxiv.org/html/2602.14974v1)

**相关消融。** 论文 §4 主要报告 RoboChallenge、视觉语言能力及对照模型，没有像 π₀.₅ 的 `no ME / no CE / no WD` 那样系统地单独删除预训练数据类别或 KI/动作专家模块。可引用其对照结果，但不能说论文证明了某个数据来源或三阶段中某一阶段的独立贡献。[原文 §4](https://arxiv.org/html/2602.14974v1)

## 6. DM₀.₅：官方技术博客披露的训练信息

> 截至本笔记整理时，以下依据 [Dexmal 官方技术博客](https://www.dexmal.com/blog/dm0.5)，不是一篇给出完整损失公式和数据配比的正式论文；因此只记录已公开的机制。

**阶段与目标。** 4B VLM + 680M 动作专家；在多源对齐数据上混合训练，机器人动作由 flow matching 生成，另对机器人数据加入 **11 个自回归具身推理任务**（任务规划、事件/环境预测、动作意图三组）。VLM 与动作专家采用不同学习率组，VLM 较小、专家较大。训练加入最多 **60 秒**历史视觉信息，历史槽位经时间/空间采样后压成固定 token 数；随机化历史长度。默认推理 10 次 flow 步生成 50 步动作块。官方没有给出可逐项复现的总损失公式、系数、训练阶段步数或完整阶段边界。

**动态动作匹配。** 对预测的固定长度动作序列与更细的真实轨迹锚点做**严格单调匹配**，用动态规划最小化动作误差并考虑相邻锚点间的轨迹连续性，减少不同遥操作速度造成的时间对齐噪声。官方描述了构造原则，但未公布精确匹配代价函数和完整 loss 方程；不应自行补写一个“论文公式”。

**数据。** 四类：多机器人操作（AgileX ALOHA、Galaxea R1 Lite、AgiBot G1、Franka Panda、UR5、ARX5、自研双臂移动平台）；开放/自采具身导航；日常生产环境中的人类第一视角手物操作；图像、视频、视觉指令与自动生成的空间定位、未来状态、动作结果、反事实推理数据。清洗包含异常状态/动作、静止帧、低价值动作、动作模式去重和错误标注重写。官方没有给出各类小时数/轨迹数及混合比例。

**相关实验。** 官方报告零样本指令类别/约束维度对照、RoboChallenge Table30 v2、LIBERO 等微调基准、长历史与扰动案例；这些能支持整体效果，但博客没有提供完整的单因素去历史、去 11 任务、去动态匹配、去数据清洗的量化消融表。

## 7. Motus：视频专家适配 + 潜动作三专家预训练

**阶段。** 使用现成 Qwen3-VL-2B 理解专家与 Wan2.2-5B 视频生成专家；① 用人类第一视角、合成、多机器人任务轨迹**只适配视频生成专家**；② 冻结 VLM，将视频、语言、潜动作输入三专家联合注意力架构做预训练；③ 用目标机器人的有标签动作轨迹做 SFT。潜动作 VAE 先把前后帧光流编码到潜动作，再与真实动作分布弱对齐。论文表 13 报告三阶段 batch 均 256，GPU hours 约 **8k / 10k / 400**。[原文 §4.3、附录 §9.3](https://arxiv.org/html/2512.13030)

**目标。** 潜动作 VAE 以 90% 无动作标签视频重建、10% 有标签轨迹弱监督：

```math
\mathcal L_{\rm latent}=\mathcal L_{\rm recon}
+\lambda_a\|a_{\rm real}-a_{\rm pred}\|_2^2
+\beta\mathcal L_{\rm KL}.
```

统一模型对视频与动作分别采样 flow 时间 `s_o,s_a` 及高斯噪声，预测两种速度，论文写法为：

```math
\mathcal L_{\rm action}=\mathbb E\|v_\theta^a-(\epsilon_a-a)\|_2^2,\quad
\mathcal L_{\rm obs}=\mathbb E\|v_\theta^o-(\epsilon_o-o_{\rm future})\|_2^2,
\quad\mathcal L=\mathcal L_{\rm action}+\mathcal L_{\rm obs}.
```

视频与动作可用不同噪声时间，因此同一个模型可切换视频生成、世界模型、逆动力学、VLA 或联合预测。视频帧比动作更稀疏，例如视频采样率取动作的 1/6，以免视频 token 淹没动作 token。[原文 §4.1–4.2](https://arxiv.org/html/2512.13030)

**数据。** 六层数据金字塔：L1 网络数据已体现在现成 VLM/VGM；L2 第一视角人类视频 Egodex **230,949**；L3 合成 RoboTwin **27,500**；L4 无任务动作采集 **1,000**；L5 多机器人 AgiBot **728,209**、RDT **6,083**、RoboMind Franka **9,589**、RoboMind ALOHA **7,272**；L6 目标 ALOHA 自采 **2,000**。数字按论文表 12 的 `Size` 列原样列出，表中没有把所有条目换算到统一小时数。Stage 1 用 L2/L3/L5，Stage 2 用 L2–L5，Stage 3 用 L6。[原文表 1、表 12](https://arxiv.org/html/2512.13030)

**相关消融。** RoboTwin2.0 比较无预训练、仅 Stage 1 视频适配、完整 Stage 2 潜动作预训练；完整版本整体更强。论文附录表 14 的 50+ 任务平均成功率：无预训练 **77.56% clean / 77.00% randomized**，仅 Stage 1 **82.26% / 81.86%**，完整 Motus **88.66% / 87.02%**。真机也比较完整模型与从头训练；要注意个别任务仍有例外，不能把平均提升写成每项都提升。[原文 §5.4、附录表 14–16](https://arxiv.org/html/2512.13030)

## 8. DreamZero：从视频基础模型转成视频-动作联合策略

**阶段。** 从 **Wan2.1-I2V-14B-480P** 视频模型初始化，加入状态编码器、动作编码器/解码器；在机器人数据上联合训练视频预测与动作预测。AgiBot 与 DROID 各自训练 **100k 步、global batch 128**。更新 DiT 块及新增状态/动作模块，冻结文本编码器、图像编码器、VAE。可选下游任务后训练 **50k 步/任务**，可用 5B 初始化作规模消融。[原文 §3.1、§4](https://arxiv.org/html/2602.15922)

**目标。** 把轨迹分块；第 `k` 块的干净视频潜变量 `z_1^k`、归一化动作 `a_1^k` 与独立高斯噪声 `z_0^k,a_0^k` 插值。**同一块内视频与动作共享 flow 时间 `s_k`**，不同块独立采样；上文真实干净块以 teacher forcing 作为上下文 `C_k`：

```math
z_s^k=s_k z_1^k+(1-s_k)z_0^k,\qquad
a_s^k=s_k a_1^k+(1-s_k)a_0^k,
```

```math
v^k=[z_1^k,a_1^k]-[z_0^k,a_0^k],\qquad
\mathcal L=\mathbb E\left[\frac1K\sum_{k=1}^{K}w(s_k)
\|u_\theta([z_s^k,a_s^k],C_k,c,q_k,s_k)-v^k\|_2^2\right].
```

视频生成与动作在同一 DiT 内联合去噪；论文将其分布解释为“未来视频预测 × 给定视频的逆动力学”，但实现上并非串联两个独立模型。它只在视频块维度自回归；执行后用真实观测更新缓存，再预测下一块。[原文 §3.1、附录 C](https://arxiv.org/html/2602.15922)

**数据。** AgiBot G1 自采约 **500 小时**遥操作，跨 **22 个环境**（住宅、餐馆、超市、咖啡店、办公室等）；平均每条 episode 约 **4.4 分钟 / 42 个子任务**。另用开放的 DROID 做 Franka 版本。过滤静止动作，默认用相对关节位置；AgiBot 视频 5 FPS、动作 30 Hz、动作块 48 步，DROID 视频 5 FPS、动作 15 Hz、动作块 24 步，二者每块均约 1.6 秒。后训练数据：折 T 恤 **33 小时**、装水果 **12 小时**、清理餐桌 **40 小时**。[原文 §4、附录 C](https://arxiv.org/html/2602.15922)

**相关消融。** 论文表 4 的消融统一用 **50k 步、batch 32**，在 PnP Easy 上计任务进度：相同 500 小时下重复数据 **33±4.2%**、多样数据 **50±6.3%**；多样数据 5B **21±4.2%**、14B **50±6.3%**；双向版本和自回归版本平均均约 **50%**，但自回归更平滑且推理约快 3–4 倍。上述是特定消融设置，不是 100k 步主实验的总成绩。[原文 §5.2、表 4](https://arxiv.org/html/2602.15922)

## 核心对照：预训练到底在学什么

1. **π₀ → π₀.₅ → π₀.₆/π₀.₇：** 从机器人数据直接学连续 flow，变为先用离散 FAST 建 VLM 的动作表征，再变为 KI 约束下同时学离散与连续动作；π₀.₇ 进一步把历史、子目标和数据质量写进条件。
2. **DM₀ → DM₀.₅：** DM₀ 明确给出 VLM 预训练、动作中训练、目标本体后训练及联合目标；DM₀.₅ 官方重点公开历史、具身推理和动态动作匹配，**完整公式、数据比例、阶段步数尚未公开**。
3. **Motus / DreamZero：** 都让未来视觉状态成为预训练预测目标。Motus 是理解/视频/动作三专家，并用光流潜动作利用无标签视频；DreamZero 从已有视频生成模型出发，直接在一个 DiT 中联合生成视频潜变量和动作。

## 原始资料

- [π₀: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/html/2410.24164)
- [π₀.₅: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/html/2504.16054)
- [Knowledge Insulating Vision-Language-Action Models](https://arxiv.org/html/2505.23705)
- [RECAP / π*₀.₆](https://arxiv.org/html/2511.14759)
- [π₀.₇](https://arxiv.org/html/2604.15483)
- [DM₀: An Embodied-Native Vision-Language-Action Model](https://arxiv.org/html/2602.14974v1)
- [DM₀.₅ 官方技术博客](https://www.dexmal.com/blog/dm0.5)
- [Motus: A Unified Latent Action World Model](https://arxiv.org/html/2512.13030)
- [DreamZero: World Action Models are Zero-shot Policies](https://arxiv.org/html/2602.15922)
