# 预注册：智能体递归自改进的停滞机制与反馈有效性研究

Oct 28, 2026 · @dr bombi

## 冻结信息

本预注册于 2026-10-28 冻结（界值经确认、全部哈希已填入），此后正式实验的设计、参数与分析方法以本文件为准；冻结后的任何改动都按“偏差处理”一节记录，不得依据正式结果调整。

| 项目 | 版本 | SHA-256 |
| --- | --- | --- |
| 代码包 agent\_rsi\_stage3.zip | v0.5.5 | c7c78dd60fc792fd08c0550b9d7fc67c0c3d66ef1d648a704afe1ea048c358d6 |
| 开题报告（Word 导出） | 第二版，在线 rev 290 | 43b77848390dfeaa8d6b4daccf6a256c65189c5afd2ec85b060b17136b33e160 |
| 实验操作手册（Word 导出） | v3.6 | 0911329c5bfa79f5adeaa31da88738de7ba35531da5ba19196d5ec8940966994 |
| splits/visible/D.jsonl | — | b3588bd86bf0da6a87d1d318487120ac8de15152a5577385dc8a716edcc54b9a |
| splits/visible/L\_fb.jsonl | — | 3a051a9565f0f490f9fe9917a8c5ce6e12f76bc844c87c29bacd608c8e6438ba |
| splits/hidden/Dprime.jsonl | — | 97cceaac4b62a66adadb9c3084b876eb270a5c60931da9d91c90c877b2970140 |
| splits/hidden/O.jsonl | — | 9d84964f017bed02e6713efef35b05746d0332ccddace08c5b7a641d75b4ac1b |
| splits/hidden/V.jsonl | — | e5ec222a73e30b8973cb33a68c21f101fd8f6c9289e91706d7ba80358805f65e |
| splits/hidden/T.jsonl | — | 2fe8023bc2d548ba89047ee525ed72b2e9926903b4f09978273c463210229b40 |
| splits/gold\_index.jsonl | — | 10cb2e12ff72697ecb8779df59c1ec94c1049cde0ff59fd37acb6bb781071ef1 |
| models/Qwen3-4B 权重 | — | 3e0158b03ffaab58ebd02880c17470a16dac368673092c705cbf15c26c4178b5 |
| models/Qwen3-8B 权重 | — | 895b80d9696c2319350406fb3d3ef3bf3544aa4f92f3bf0756a484222b827a70 |
| models/Qwen3-14B 权重 | — | 82289ba730c8660bd05bb604c80e0969b38f8998e3def0ae2a3ed6345586b49b |

数据划分的哈希已于 2026-10-28 由服务器上的 sha256sum 生成并填入；模型权重的哈希同日填入，算法为按文件名顺序拼接该模型目录下全部 .safetensors 文件后计算 SHA-256。正式运行一律以种子 1–10 编号为 F\_<条件>\_s<种子>；试跑（P\_ 前缀、种子 101、102）与校准运行不进入正式分析。

## 研究问题与主线

本研究在开源小模型上（Qwen3-4B 执行者、Qwen3-8B 提案者、BIRD 文本到 SQL）诊断智能体递归自我改进为什么停滞。主线是反馈信号在闭环中如何丢失：

- 反馈失真：验证器给出有偏、含噪或被二值截断的信号；
- 反馈信号未被识别或未被利用：信号已在日志或环境返回值中，模型却认不出或用不上。两者以 U-step 中“正确诊断”一档的 A\* 区分：A\* 与 0 等价时缺口在生成，而不在识别。

两者经由单步期望净收益 G₁ = q₊(1 − α)E\[g | 接受, 好\] − q₋βE\[l | 接受, 坏\] 决定系统走向：G₁ 明显为正时进步，接近 0 时停滞，明显为负时持续退化（失稳）；令 G₁ = 0 得到临界误接受率 β\*(α)。

所有真值都是执行判分（在原数据库上执行，按结果行集合与标准答案比较），结论限定为执行准确率意义下的改进。

## 主要假设与检验

主要假设 7 个，其中 HP6 有两个指标，主要检验共 8 个，以 Holm 法控制族错误率 0.05；下表是开题报告第 5.3 节的摘要，措辞有出入时以开题报告原文为准。

| 假设 | 预言 | 检验与判定 | 检验数 |
| --- | --- | --- | --- |
| HP1 迁移（命题 T） | 零档题离开零档的概率随其与已解决反馈题的相关度上升；无关题的离开比例不高于重测基线 | 逻辑回归斜率的 95% 置信下限 > 0；无关组与重测基线做非优效检验 | 1 |
| HP2 反馈必要性 | 封闭回路的提升显著小于开放回路 | M − F-closed 的预定终点 pass@1 之差的 95% 置信下限 > 0 | 1 |
| HP3 偏差 | 固定且不校准的系统偏差下，选择损失随开发集增大趋于平稳且不为 0；死题噪声下持续下降 | 冻结池回放：在整个 D 题库上，两种条件选择损失之差的 95% 置信下限 > 0；系统偏差下 m 从 800 到整个题库的变化与 0 等价 | 1 |
| HP4 训练的 2×2 | 提案者训练、执行者训练及其交互对预定终点表现有可识别的作用 | 以运行为单位的 2×2 分析（按种子配对），报告两个主效应与交互的效应量和 95% 置信区间；“效应可忽略”的主张用等价检验，并报告检验功效 | 1 |
| HP5 信号稀缺（命题 Z 与 H-bb） | 纯自我微调下，A、B 两类中低相关子集的零档题离开零档的比例不高于独立重测基线；在含环境查询与反馈的 M 中，A 类整体离开零档的比例显著高于 M-E | M-E 中对 A、B 两类低相关子集分别做非优效检验（交并检验）；M 对 M-E 在 A 类整体上做单侧优效检验 | 1 |
| HP6 反馈利用 | 8B 提案者能利用正确反馈 | 以改进概率与平均真实收益分别计算 A\*，任一指标的 A\* 95% 置信下限 > 0 即支持 | 2 |
| HP7 收益预测 | 由第一级实测的 q₊、q₋、α、β 与条件幅度算出的 G₁，比 α + β 更能预测闭环终点收益 | M、M-judge、M-m50 共 20 次运行；两个指标各用带截距的线性模型，按条件分层 bootstrap 计算留一预测误差差值的 95% 置信区间，不含 0 为支持；辅以 Kendall τ。条件层面只剩 1 个自由度，检验力有限 | 1 |

预定终点为第 4 个区块末在 T 上的 pass@1（只评测一次）；区块末在 V 上的走势用于描述与 HP7。

**界值与定义**（2026-10-28 确认，随本预注册冻结）：

| 项目 | 取值 | 依据 |
| --- | --- | --- |
| HP1、HP5 的非劣效界值 | 离开比例与重测基线之差不超过 +2 个百分点 | 与校准中 9 次作答仍答不对的题（约 41%）相比，2 个百分点是可忽略的偏移 |
| HP4 的等价界 | 终点 pass@1 之差在 ±1 个百分点以内 | 约为校准中秩 16 执行者训练效应（+2.8 个百分点）的三分之一 |
| HP3 的等价界 | 每轮选择损失的变化在 ±0.05 个百分点以内 | 试跑中每轮选择损失约 0.43 个百分点，0.05 约为其八分之一 |
| HP1 的相关度 | 对每道零档题，取它与各已解决反馈题的最大相似度：SQL 子句关键词集合的 Jaccard 与所引用表和列集合的 Jaccard 各占一半；低相关子集为相关度低于全部零档题中位数者 | 只用题目与标准 SQL 的结构，不用任何模型输出；分析代码尚未编写，按此定义实现 |

**勘误（2026-10-30）**：上表首行的“非劣效界值”应为“非优效界值”。HP1 与 HP5 检验的是离开比例“不高于”重测基线，属于非优效检验，开题报告第 5.3 节的原文亦为“非优效检验”；界值（+2 个百分点）与检验方向不变。此为术语更正，不改变任何预注册内容，已记入偏差日志。

## 次要假设与探索性分析

次要假设以 BH 法控制 FDR 0.10；探索性分析只报告效应量与区间，不作确证性结论，也不进入任何校正族。

| 次要假设 | 内容 | 检验 |
| --- | --- | --- |
| HS1 过拟合 | 各条件最终配置对开发题库的过拟合 | J\_D − J\_D′ 的 95% 置信区间 |
| HS2 多样性 | 移作后续工作（S-arch 不运行） | — |
| HS3 骨干 | M 与 M-E 是否改变 S0 的能力边界 | 各自对 S0 的 pass@32 做 TOST 等价检验 |
| HS4 执行者训练与 harness 利用 | 执行者训练改变了 harness 改动的作用 | 执行者检查点（训练前、后）× harness 状态（S0、进化后）的交叉评测估计交互效应；再在固定配置上强制或禁止取值查询；只写“支持”或“不支持”中介 |
| HS5 提案者规模 | 8B 与 4B 利用反馈的能力不同 | 8B 与 4B 的 A\* 之差，双侧 |

探索性分析（部分已有代码，其余在正式分析前实现，实现时不得改变此处的定义）：

- 系统走向：各验证器的 β\*(α)、上限 β\*₀ 与按 G₁ 判定的区间（停滞阈值每个提案 0.05 个百分点），并与各闭环条件的 V 走势对照；
- 信号审计：失败状态迁移及其顺序检验（状态不预设为有序）、取值查询的触发盲区与返回值识别盲区、逐题的流入与流出；
- 上下文长度：逐题提示长度的变化与真实收益的关系，区分改动的内容与长度（尤其是加示例）；
- U-step 的 D\_recog 与“日志之外的信息”，两个指标都报告；
- 零改进对照（冻结池回放中随机翻转配对差）下本文门控与“只要更高就接受”的虚假接受与虚假收益；
- 真值判分的三项敏感性分析：抽样人工核查、在原数据库随机行子集上重新执行、剔除可疑题；主要结论若在更严格的判分下仍成立，才视为不依赖判分规则的漏洞；
- 开题报告第 5.4 节所列的其余指标：平台指标、与等预算测试时扩展参照的比较、停滞归因比例、信息通道、信号的自我消耗、工具开关下的能力移动、生成与验证资源的分配、与 14B 的非劣效比较。

## 实验条件、种子与运行顺序

第三级闭环共 69 次运行；2×2 四格各 10 个种子，以便按相同种子配对比较。

| 条件 | 操纵 | 参数 | 种子 |
| --- | --- | --- | --- |
| M | 改 harness，并微调提案者与执行者；m = 200，每轮新抽开发集 | --condition M | 1–10 |
| M-noP | 只微调执行者，提案者冻结 | --condition M-noP | 1–10 |
| M-noE | 只微调提案者，执行者冻结 | --condition M-noE | 1–10 |
| M-h | 两者都冻结，只改 harness | --condition M-h | 1–10 |
| M-E | 不做 harness 搜索；在 3 个区块边界做执行者 SFT 与检查点门控 | --condition M-E | 1–8 |
| F-closed | 不评测开发集、不训练，每轮随机接受一个有效候选 | --condition F-closed | 1–8 |
| C-tool0 | 禁止查询数据库取值的工具，其余同 M | --condition M --no-tool | 1–3 |
| M-judge | harness 门控改为当轮提案者的 8B 自评；开发集只作记录 | --condition M-judge | 1–5 |
| M-m50 | 开发集规模改为 50，其余同 M | --condition M --m 50 | 1–5 |

每次运行 4 个区块、每区块 10 轮、每轮 8 个候选（--constrained --diversify）。运行顺序：

1. 第一批闭环：M、M-noP、M-noE、M-h、M-E、F-closed、C-tool0，共 59 次；
2. 第一级：候选池取 F\_M\_s1、F\_M\_s2、F\_Mh\_s1、F\_Mh\_s2 的全部轮次，完成回放与 V-cmp，写出 hp7\_predictions.json 并记录其哈希；
3. 第二批闭环：M-judge、M-m50，共 10 次——只在第 2 步的存档完成之后开跑；
4. 第二级：U-step（平台期状态取自 M 运行）与改进者配对探针（来源为 M-h 运行，比较 M 运行中训练过的提案者与未训练的 8B）；
5. 终测：各条件最终配置在 T 上评测一次，以及交叉评测与敏感性分析。

每个条件的第 1 次运行结束、每个条件全部完成、第一级结束时，以 status.py 核对设计约束；这些检查点只核对实验是否按设计运行，不看效应。

## 固定参数

除下表与“第一级与第二级”一节所列外，其余取值以冻结代码 v0.5.5 的默认值为准。

| 类别 | 参数 | 取值 | 依据 |
| --- | --- | --- | --- |
| 模型 | 执行者 / 提案者 / 参照 | Qwen3-4B / Qwen3-8B / Qwen3-14B | 开题报告 |
| 软件 | 推理与训练 | vLLM 0.31.0、torch 2.13.0+cu130、peft 0.21.2、trl 1.14.2、transformers 5.17.0 | 已锁定版本 |
| 引擎 | 配置 | 批不变推理；所有条件、所有脚本都启用 LoRA，LoRA 容量 64；执行者上下文 32,768 | 试跑：仅启用 LoRA 就使 V 相差 0.2 个百分点 |
| 提案 | 每轮候选 | 8 个（4 个方向各 2 个），每个最多改 2 个字段、示例最多增减 1 个，超出部分裁剪 | 开题报告 |
| 提案 | 生成 | 开启思考，思考上限 2,048 token，温度 0.7 | 试跑 |
| 提案 | 历史窗口 | 最近 10 条（约一轮） | 2026-10-27 确认 |
| 门控 | harness 门控 | 每轮从 D（2,000 题）新抽 200 题；逐题配对符号翻转检验（单侧）；轮内 BH q = 0.10；多个通过时取开发集均值差最大者，平局取 p 最小，再取编号最前 | 开题报告 4.7 节 |
| 训练 | 执行者 SFT | 每个区块边界一次；从失败中学习（贪心答错的题温度 1.0 采样最多 8 次，每题至多保留 2 条不同的正确轨迹）；学习率 2e-4；秩 16、α = 32、全部线性层；至多 1 个 epoch | 校准：学习率 1,000 题扫描；秩在两个种子上比较 |
| 训练 | 检查点门控 | D 中新抽 1,000 题，新旧检查点配对检验，p ≤ 0.10 才替换；另做 32 题的 LoRA 确定性检查 | 试跑：+0.02 的效应在 200 题上测不出 |
| 训练 | 提案者 DPO | 每个区块边界一次，用累积的可靠偏好对；思考格式；β = 0.1、学习率 5e-6、秩 16、α = 32；P\_min = 15 | 格式诊断无差别，按原理保留思考格式 |
| 评测 | V 与 T | 每个区块末（第 0–4 区块）在 V 上评测；第 4 区块末在 T 上评测一次 | 开题报告 |
| 运行 | 区块与轮次 | 4 个区块 × 每区块 10 轮，区块边界在第 1–3 区块之后 | 开题报告 |

## 第一级与第二级

两级都以 O（2,000 题）为真值，O 不参与任何验证器的判断；V、D′ 与 T 都不读取。

**第一级（冻结候选池，tier1\_pool.py 与 tier1\_analyze.py）**

| 项目 | 取值 |
| --- | --- |
| 候选池 | F\_M\_s1、F\_M\_s2、F\_Mh\_s1、F\_Mh\_s2 的全部轮次；以“harness + 当时的执行者适配器”去重，每个配置在整个 D 与整个 O 上各评测一次 |
| 真值分类 | 主分析为经验贝叶斯软标签：以全部候选在 O 上的收益估计先验，按标准误收缩，以“收益 ≥ δ₀”“收益 ≤ −δ₀”的后验概率加权；硬分类（95% 区间不含 0 且 \|收益\| ≥ δ₀）作对照；δ₀ = 0.01 |
| 六种验证器 | 执行判分 m = 50、200、800（各 200 次重抽）；封闭外部审计（D 中按固定种子划出的 400 题，只返回接受与否）；自写测试（8B 关闭思考、不看标准答案为 D 的每题写参考 SQL，以结果一致代替标准答案，200 题）；8B 自评（当轮提案者，关闭思考） |
| 8B 自评的稳健性 | 中立评审提示、开启思考、明显有害的改动三项对照，与主结果并列报告 |
| 回放 | m ∈ {50, 200, 800, 1,600, 整个 D}；每轮重抽或固定复用；无噪声、死题（η = 0.10）、系统偏差（标准 SQL 含 ORDER BY 的题判分取反）与零改进对照；每种 1,000 次重复 |
| 系统走向 | 各验证器的 β\*(α)、上限 β\*₀；\|G₁\| ≤ 每个提案 0.05 个百分点视为停滞 |
| 存档 | vcmp 写出的 hp7\_predictions.json（含全部输入文件的哈希）在 M-judge 与 M-m50 开跑前存档，其后不再改动 |

**第二级（U-step，tier2\_ustep.py；改进者配对探针，proposer\_probe.py）**

| 项目 | 取值 |
| --- | --- |
| 平台期状态 | M 运行中连续 n\_plat = 5 轮无接受的轮次，按固定种子抽 40 个；每个状态取一个被拒的有效候选 |
| 六档反馈 | 无反馈 < 1 比特 < 数值分数 < 逐题日志（至多 8 道弄坏、4 道修好，不含标准答案）< 强模型读日志 < 正确诊断；后两档由同一个 14B、同一提示生成（至多 120 词），唯一差别是能否看到标准答案 |
| 提案者与规模 | 8B 与 4B 各一遍；每个（状态、档、提案者）4 个提案；下一步候选在该状态的执行者适配器下于 O 上评测 |
| 指标 | 两个主要指标：改进概率（软标签）与平均真实收益；A(f) 相对无反馈，按状态 bootstrap（2,000 次） |
| 识别与利用 | D\_recog = A(强模型读日志) − A(逐题日志)；日志之外的信息 = A(正确诊断) − A(强模型读日志)；A\*(正确诊断) 与 0 等价时缺口在生成，D\_recog 不解释为识别缺口 |
| 改进者配对探针 | 来源为 M-h 运行的平台期轮次；比较各 M 运行结束时的提案者适配器与未训练的 8B，在相同提示、种子与预算下提案，**以 O 上的真实收益**按轮配对比较（代码 v0.5.5 起默认在 O 上评测，各轮相同的配置只评测一次） |

## 统计分析方法与判定规则

闭环层面的分析单位是运行；共享种子的条件按种子配对，置信区间用对种子的 bootstrap（10,000 次）计算。

- **终点**：每次运行第 4 区块末在 T 上的 pass@1；V 上第 0–4 区块的走势只作描述与 HP7 之用。
- **配对**：M、M-noP、M-noE、M-h 按种子 1–10 配对；M 与 M-E、F-closed 按种子 1–8 配对；M 与 M-judge、M-m50 按种子 1–5 配对。
- **2×2（HP4）**：终点对“提案者训练 × 执行者训练”做带种子区组的线性模型，报告两个主效应与交互的估计和 95% 置信区间；主张“效应可忽略”时做 TOST 等价检验（等价界见“主要假设与检验”）。
- **多重比较**：8 个主要检验以 Holm 法控制族错误率 0.05；次要假设以 BH 法控制 FDR 0.10；确证与证伪使用同一校正水平。
- **第一级**：软标签下的 α、β、q₊、q₋ 与条件幅度为点估计，区间对候选对 bootstrap；回放的区间取 1,000 次重复的 2.5% 与 97.5% 分位数。
- **第二级**：A(f) 与各差值的区间对状态 bootstrap（2,000 次）。

判定分三类，每个假设无论结果如何都报告效应量与区间：

| 结果 | 条件 |
| --- | --- |
| 支持 | 预定检验经 Holm（或 BH）校正后通过 |
| 未获支持 | 未通过；只有预先指定了等价界并通过等价检验时，才写“效应可忽略” |
| 方向相反 | 区间整体落在预言的反方向；按证伪报告，不改写为探索性结果 |

## 数据排除、中断续跑与偏差

运行只因技术原因中断才续跑或重跑，从不因结果好坏重跑；所有续跑、重跑、排除与偏差都记入偏差日志。

- **中断续跑**：实例停机或进程中断时，闭环运行以 --resume 从最后完成的轮次继续；第一级、第二级的评测自动跳过已完成的部分。续跑不改变种子与参数。
- **重跑**：同一运行续跑两次仍无法完成时，删除该运行并以相同种子从头重跑一次；仍失败则排除，报告排除的运行及原因，按剩余的配对分析。
- **代码修复**：正式阶段发现必须修改代码的缺陷时，只修复缺陷本身，不改变任何预注册的取值；记录新版本号与修改内容；已完成的运行若受该缺陷影响，以修复后的代码重跑并报告两者的差别，不受影响的不重跑。
- **设计核对**：status.py 在检查点发现违反设计约束的运行（如 F-closed 评测了开发集、代码版本不一致），先查明原因；属实现错误的，修复后重跑该运行。
- **偏差日志**：每条记录日期、内容、原因、对结果的可能影响，与本预注册一起作为论文附录公开。
- **禁止事项**：不依据正式结果调整任何参数、种子、终点或分析方法；不在看到结果后增加或删除条件、假设或检验。

### 偏差与补充分析记录

以下记录均不改变 8 个主要检验的定义、界值、判定规则与 Holm 校正族；新增分析一律标为探索性，与主要检验分开报告。

| 日期 | 性质 | 内容 |
| --- | --- | --- |
| 2026-10-30 | 术语更正 | 界值表中 HP1、HP5 的“非劣效界值”应为“非优效界值”（见上文勘误） |
| 2026-11-03 | 解释调整 | HP2 的 M − F-closed 差值同时包含验证选择与两类训练，解释为整套系统的总效应，而非反馈本身的作用；检验与界值不变 |
| 2026-11-03 | 补充分析（探索性） | 以 M-h − F-closed（两者权重都冻结）单独估计验证选择的作用；HP7 另报告按条件整体留出的结果；以第一级候选池中 4 个运行全部轮次逐区块估计 q₊、q₋、α、β 与 G₁ 的漂移，用于判断单步指标何时失效。均不需要新的闭环运行 |
| 2026-11-03 | 拟新增实验（探索性） | 正对照：从刻意削弱的父配置出发，以“恢复”修改作为已知有效的改进，直接估计 α；U-step 增设长度匹配的重排日志摘要对照，以及“能否正确指出错误”的直接测量。执行前补写代码并另行记录，结果与自然候选、主要检验分开报告 |
| 2026-11-03 | 澄清 | 14B 的零档分类在反馈集的零档题上于正式分析前一次完成，不读取 T；零档题的三类改称行为类别，只描述给定预算下的作答结果 |
| 2026-11-03 | 文献与定位 | 单步期望净收益 G₁ 与临界误接受率 β\* 与 Cheng 等（2026）的命题 1 同构，作为分析工具沿用，不作为理论创新；论文主命题调整为“两类训练如何改变停滞瓶颈，以及单步门控指标在动态闭环中何时失效”。任何检验均不因此改变 |

**更正（2026-11-10）**：上表 2026-11-03 的“澄清”一行写道“14B 的零档分类在反馈集的零档题上于正式分析前一次完成，不读取 T”，这一条是错误的，予以撤回。实验手册第 9 节规定的原设计是：S0 的执行模型与 14B 在终测阶段于 T 上每题各采样 32 次，据此划分 A、B、C 三类，HP1 与 HP5 的分析对象正是 T 上的零档题；原设计与“T 只在终测使用”并不矛盾。当时回应第一轮评审意见时未核对实验手册，误改了开题报告与本记录。此项分类尚未执行，终测按原设计进行；“行为类别”的措辞保留，只描述给定预算下的作答结果。

### 增补登记（2026-11-03）

按开题复审意见，在第一级、第二批闭环（M-judge、M-m50）、滚动真值样本与任何预测值的计算之前，登记以下次要假设与协议。它们按 BH 法（FDR 0.10）纳入次要族，不改变 8 个主要检验。**已知偏差风险**：第一批 59 次闭环在登记前已完成，各运行区块末的 V 值在设计核对中已显示、但未作任何分析；预测变量需要在 O 上评测候选，登记时尚未计算，因此 HS8 仍是前瞻检验。HP2 同时更名为“整套改进系统的总效应”，检验与界值不变。

| 编号 | 内容 | 判定 |
| --- | --- | --- |
| HS6 验证选择的作用 | M-h 与 F-closed 终点之差，按种子 1–8 配对 | 差值的 95% 置信下限 > 0；报告方向与效应大小 |
| HS7 识别与修改的分离 | U-step 状态上，提案模型依据逐题日志从四类预定义错误中指出主要错误，真值取自失败状态审计的自动分类；与“被告知正确诊断后能否写出有效修改”交叉报告；另设内容相同、长度匹配、顺序重排的日志摘要对照 | 识别准确率的 95% 下限高于 0.25，才可主张“能识别” |
| HS8 单步指标的前瞻有效性 | 见下文协议 | 见下文失效标准 |
| HS9 提案能力干预 | 同一平台期状态、正确诊断一档下，以 Qwen3-14B 代替 8B 作为提案模型 | A(14B) − A(8B) 的 95% 下限 > 0 |

HS8 协议。样本：M、M-noP、M-noE、M-h 每个运行的第 1–3 区块，各按固定种子无放回抽取 6 个有效候选（不足则全取），在 O 上评测（约 720 个配置）。预测时点：第 t 区块（t = 1、2、3）结束时，只用第 1 至 t 区块的样本。预测变量：按条件汇集样本，以经验贝叶斯软标签估计 q₊、q₋ 与条件幅度，以各候选实际的门控决定与 O 上真值估计 α 与 β，算出 G₁；冻结估计只用第 1 区块，滚动估计用第 1 至 t 区块。预测对象：同一运行下一区块在 V 上的净变化 ΔV 及其类别（±0.5 个百分点）；G₁ 的类别按每个候选 ±0.05 个百分点划分。失效标准（满足任一即失效）：类别准确率不高于“一律预测停滞”的基准（按运行聚类 bootstrap，差值 95% 下限 ≤ 0）；或 G₁ 与 ΔV 的 Kendall τ 的 95% 区间包含 0 或为负。比较：滚动估计与冻结估计在第 3、4 区块上的类别准确率之差及其 95% 区间。不确定性：两阶段 bootstrap（先在条件与区块内重抽候选，再按运行重抽）。第一级候选池的逐区块分析只作为机制线索。

正对照：以试跑运行的父配置构造“削弱–恢复”对（去掉取值示例或关闭取值查询，再还原），先在 D′ 上验证恢复修改的效果（95% 下限 > 0）后才使用；所用配置不同于正式分析，D′ 在正式分析中只用于 HS1；正对照只证明能检出这一幅度的效果。经验贝叶斯软标签：主分析用正态先验；敏感性分析改用自由度为 4 的 t 先验，并取 δ₀ ∈ {0.005, 0.01, 0.02}，以 bootstrap 报告 q₊、q₋、α、β 的区间。执行顺序：第一级照原计划进行；滚动真值样本、HS7 与 HS9 的代码在执行前完成并记录版本与哈希。

### HP7 预测的存档（2026-11-05）

第一级的 GPU 阶段于 2026-11-05 03:14 完成，推理引擎为 vLLM v0.31.0（与冻结环境一致），日志中无错误。候选池为 F\_M\_s1、F\_M\_s2、F\_Mh\_s1、F\_Mh\_s2 的全部 40 轮、区块 1–4，共 951 个有效且不重复的候选，按“harness + 执行模型适配器”去重后为 669 个配置；配置数少于此前约 1,200 的估算，主要因为同一种子的 M 与 M-h 在第 1 区块完全相同，预注册只规定候选池的构成，未规定配置数。存档前的实现核对确认 M 中训练过的提案模型适配器已生效：第 1 区块 M 与 M-noP 的提案全部相同，第 2–4 区块在提案模型有更新的区块中全部不同；种子 3 与 8 各有一个区块相同，因第一个区块边界的可靠偏好对不足 P\_min 而未训练，属于设计行为。

存档以 hp7\_predictions.json 的 SHA-256 为 25db323d6d5608c0a5427ec13611f8573033d9d668588b8c84a2dafb6b2bd4cc 的版本为准，副本保存于 archive/hp7\_predictions\_2026-11-05.json 并设为只读。**偏差记录**：首次运行 vcmp 生成的版本（SHA-256 ccf5cfc06fc2c2299bc67217fb62bfda44fd243ff6355f8a9872689e9dbf31e8）因一次多余的重复运行被覆盖。两次运行使用同一份第一级数据与同一份冻结代码，均发生在 M-judge 与 M-m50 开跑之前；在临时目录中第三次独立生成并逐字段比较，结果与存档版本只有生成时间字段 created 不同，其余内容完全一致，说明分析是确定性的，被覆盖的版本与存档版本内容等价。此后不再运行 vcmp。M-judge 与 M-m50 在存档之后开跑。

### 新增代码的登记（2026-11-06）

HS8 的滚动真值样本由新增脚本 rolling\_sample.py 实现（SHA-256 42b3b03d95c7ede5993cbbc4eb9b95b99a482d06f763f0dadf6bf783b3f3960c）。它作为新增文件放入冻结代码目录，不修改任何已有文件，冻结代码仍为 v0.5.5；脚本复用 tier1\_pool 的单位定义、父配置追踪与评测流程，只在 O 上评测，第一级已评测的单位直接复用。抽样种子为字符串 HS8-2026-11-03，按运行与区块派生；每个运行、每个区块无放回抽取 6 个有效且不重复的候选。脚本在模拟数据上通过了确定性、抽样数量、条件筛选、续跑不重复与第一级结果复用的测试。

监测工具 status.py 的修正（2026-11-06，新文件 SHA-256 678de896eacb2b86423b33140f7e018c4ddab8dc54db126e701d99cc1fa20c70）：原 M-judge 核对要求每一轮都有自评记录，对 F\_Mjudge\_s1、s3、s4、s5 分别报出 7、2、5、8 轮缺失。逐轮核对 candidates.csv 后确认，这些轮次的有效且不重复的候选数全部为 0，按冻结代码没有可评的候选，也不可能接受修改，自评门控按设计运行。核对条件改为只要求有有效候选的轮次都有自评记录，无候选的轮次以注释报告。status.py 只读取日志，不参与任何实验，不影响数据与分析。

HS8 分析脚本 hs8\_analyze.py（2026-11-06 冻结，SHA-256 c9c26f7f1d9b884ae57d340bdd0686bcf5a2f05822456229b362dcdba50d984d）在滚动真值样本开始评测之前完成并登记，此后不再修改。它逐项实现上文 HS8 协议：真实收益与标准误按 tier1\_analyze.load 的方式计算，软标签直接调用 tier1\_analyze.eb\_soft；冻结估计只用第 1 区块、滚动估计用第 1 至 t 区块；类别阈值为 ΔV ±0.005 与 G₁ ±0.0005；基准为一律预测停滞；失效标准与两阶段 bootstrap（默认 2,000 次）按协议执行；敏感性分析为自由度 4 的 t 先验与 δ₀ ∈ {0.005, 0.01, 0.02}。在模拟数据上，有信号的情形判为不失效，无信号的情形判为失效。滚动样本的构建结果：40 个运行 × 3 个区块，720 个候选，602 个单位（含父配置），其中 102 个复用第一级结果，500 个待评测。

HS7 与 HS9 的实现 tier2\_extra.py（2026-11-07 登记，SHA-256 d87daf75f16a17178c105d95cdc3c699ddd6a8701d2a2ed587b73468dcdecf0f），在正式 U-step 完成之后、任何第二级结果计算之前运行。为保护冻结的 U-step 分析，新增提案写在单独目录 runs/ustep\_extra 中，复用正式 U-step 的状态、逐题日志、诊断与已有的 O 评测，评测仍调用冻结的 tier2\_ustep.py eval；正式目录不被改动。操作性细节如下，预注册时未写明，此处补充：（1）四类错误与失败状态的对应——A 表列模式错误 = L1m，B 返回错误的非空结果 = L3，C 返回空结果 = L2，D 其他 = L1s、L1o、NA；每个状态的真值取其日志中被弄坏的题最常见的类别，并列时按 A、B、C、D 的顺序取第一个并标记；（2）识别测量不开启思考，只取回答中第一个合法字母；（3）HS9 以正确诊断一档下一步提案的平均真实收益与改进概率两个指标比较 14B 与 8B，按状态配对，判定沿用 HP6 的规则，即任一指标差值的 95% 下限大于 0 即为支持；（4）重排日志对照与日志一档的提示内容相同、长度相同，只改变逐题条目的顺序；（5）改进概率的经验贝叶斯先验以正式与新增的全部提案共同估计；（6）正式 U-step 状态抽样的种子为默认值 0。脚本在模拟数据上通过了测试：正式目录逐字节不变、冻结分析照常运行、重排日志只改变顺序、真值分类正确，并能在设定的差异下检出 HS9。

改进者配对探针的规模（2026-11-09 登记，在探针运行之前）：预注册只规定了比较对象，未规定源运行的数量，按 GPU 预算确定如下。源运行为 F\_Mh\_s2，即按种子顺序第一个自始至终未接受任何修改的 M-h 运行，所有变体因此都从 S0 出发；轮次为 proposer\_probe.py 的默认值 25、27、…、39；变体为未训练的 8B，以及 10 个 M 运行各自最后一次训练得到的提案者适配器（按区块编号取最大者，路径为 adapters/proposer/block\<N>，不含训练临时目录 block\<N>\\\_job；启动前核对，10 个运行均为 block3，适配器配置文件齐全）。各训练变体与未训练的 8B 按轮配对比较 O 上的真实收益；主要报告 10 个训练变体相对基线的差值的平均（按轮 bootstrap），并逐一报告各变体。只用一个源运行，结论限于该运行的平台期状态，这一点作为局限写明。

### 增补登记（二）（2026-11-10，在任何统计分析之前）

依据内部方法学审查登记以下内容；8 个主要检验不变，滚动真值样本、第一级与第二级的结果均未作任何分析。

1. **直接估计量 Ĝ**。对任一候选集合，Ĝ = (1/n) Σ dᵢ·Δ̂ᵢ，dᵢ 为门控决定，Δ̂ᵢ 为 O 上相对父配置的真实收益。dᵢ 由开发集决定、Δ̂ᵢ 由独立的 O 测得，给定真实效应时两者噪声独立，故 Ĝ 无偏；它不依赖软标签与 δ₀，并计入中性候选的贡献。HS8 与 HP7 中 Ĝ 作为敏感性分析与 G₁ 并列报告，主分析不变。
2. **HS8 的分层、预测对象与解释**。按执行模型是否训练分层：M-h 与 M-noE 的 ΔV 只来自 harness 通道，作为 HS8 的主要解释依据；M 与 M-noP 的 ΔV 混入区块边界执行模型训练的效应，作为混合通道参照单独报告。另以终测中的交叉评测计算只含 harness 通道的预测对象 ΔV\_h(t+1) = V(H\_{t+1}, E\_t) − V(H\_t, E\_t)（H\_t、E\_t 为第 t 区块结束时的 harness 与执行模型），对四格全部运行报告 HS8 的同一套指标。解释规则：冻结与滚动估计共享“单步定义”与“每轮择优接受”之间的设定偏差（被选中的修改受赢家诅咒影响，边际 β 会低估其有害的概率），只有动态漂移会使两者产生差异，因此“滚动 − 冻结”的比较才是动态有效性的检验；相对基准的失效只说明单步指标在本系统中不可用，不能单独解释为动态失效。Kendall τ 的预测值按条件 × 区块汇集，只有 12 个不同取值，其结论限于条件层面。
3. **HS10 主要贡献 1 的机制分析**（次要族，BH 法）。用滚动真值样本，在第 2–3 区块（第一次训练之后）按条件估计 q₊（软标签）、β 与 Ĝ；2×2 对比为：提案模型训练主效应 = (M + M-noE) − (M-noP + M-h)，执行模型训练主效应 = (M + M-noP) − (M-noE + M-h)，交互 = M − M-noP − M-noE + M-h；两阶段 bootstrap（先在条件 × 区块内重抽候选，再按种子重抽，四格同一种子配对）。判定：某效应的 95% 区间不含 0，即为该训练改变了相应瓶颈分量的证据，报告方向与大小。改进者配对探针作为提案模型一侧的直接证据。
4. **执行顺序**：第二级新增部分 → 改进者探针 → 正对照校准 → 终测（含 harness 通道的交叉评测）。正对照列为剩余代码中的第一优先。
5. **证据等级**：论文以“贡献—检验—证据等级”对照表区分确认性检验（8 个主要检验）、预先登记的次要检验（HS1–HS10）与探索性分析；新主线的结论不借用旧检验的确认性地位。

正对照的实现 positive\_control.py（2026-11-10 登记，SHA-256 475fb8e3f21719c15ddc48db828def8a9a1218c696152c287b3333234cafb913），在运行之前登记。父配置为 S0 与试跑运行 P\_M\_s101、P\_Mh\_s101 的最终配置（与 S0 相同者自动跳过）；削弱为 sample\_values\_per\_col → 0（去掉取值示例）与 tool\_enabled → False（关闭取值查询），恢复修改即改回父配置。每个配置以基础执行模型在 D′、D 与 O 上各评测一次。校准：恢复收益在 D′ 上的配对 95% 区间下限大于 0 的对才被使用，未通过者报告但不使用；使用的对报告 O 上的效应大小；检出率以闭环自身的门控检验（agent\_rsi.gate.sign\_flip\_p）在 D 中按 m = 50、200、800 各重抽 2,000 次计算，分别报告单独检验（p ≤ 0.10）与作为 8 个候选中唯一有效改进时的最严 BH 阈值（p ≤ 0.10/8），α = 1 − 检出率。在模拟数据上，设定有效的削弱通过校准、无效的削弱未通过，检出率随 m 增大而提高。

### 增补登记（三）：终测设置（2026-11-10，在终测运行之前）

实验手册中三项“终测前确定”的参数定为：（1）**解码**：pass@1 用贪心解码，与 V、O 上的全部评测一致（执行模型的现行设定，批次不变、固定种子）；32 次覆盖采样温度 1.0，与执行模型 SFT 的采样设定一致，种子按题与采样序号固定。（2）**TTS 的预算匹配**：主要参照为“等总算力”——取 M 条件各运行学习成本 learn\_cost\_gpu\_h 的平均值，按终测中 S0 覆盖采样实测的单次采样成本折算为 T 上每题的采样数 N（向下取整，至少 32），对初始配置并行采样 N 次，按执行结果一致性投票（返回结果集相同者为一票，平票取最先出现者），不使用标准答案；补充参照为 TTS@32，直接以 S0 的 32 次覆盖采样投票，不增加 GPU 时间。R14 的算力匹配版按 4B 与 14B 的参数量之比（4/14）缩短 14B 的推理长度上限，使每题计算量与 4B 大致相当。（3）**HS4 的遵循判定只用固定规则**，不用大模型评审：理由是第一级的数据已显示大模型评审存在严重的接受偏差，用它判定遵循会把本研究所测量的失真引入测量本身；取值查询的触发与采纳按逐题记录中的调用与最终 SQL 字面值判定。

终测的实现 final\_test.py（2026-11-11 登记，SHA-256 06b85245c983aa64b9034c9db8a56aaf03fb597f42bd2fe0acb91f3535f5f1db），在终测运行之前登记，T 只由它读取。实施细节：（1）**最终配置**为 final\_harness.json 与最后一次替换执行模型的边界所产生的适配器（从未替换者用基础模型）；评测单位按“模型、harness、适配器、数据集、解码方式、采样次数、种子基数、生成上限”去重，同一单位的多种用途分别记录（例如从未接受修改的 M-h 运行，其最终配置与 S0 是同一单位）。（2）**ΔV\_h 的精确定义**：冻结代码在区块末先以当前 harness 与当前执行模型评测 V，再在边界上训练执行模型，故 V\_t = V(H\_t, E\_{t−1}′)，V\_{t+1} = V(H\_{t+1}, E\_t′)；只含 harness 通道的变化为 ΔV\_h(t+1) = V\_{t+1} − V(H\_t, E\_t′)，只有在第 t 个边界确实替换了执行模型时才需补测 V(H\_t, E\_t′)，否则它等于 V\_t。上文“E\_t 为第 t 区块结束时的执行模型”据此精确为“第 t 个边界训练后、在第 t+1 区块中使用的执行模型”。（3）**HS4 的“强制”取值查询**：冻结的执行器没有强制调用工具的选项，以在 workflow 末尾加入明确指令（写最终 SQL 之前必须至少调用一次取值查询）实现，实际调用率按逐题记录报告，结论以实测调用率为前提；“禁止”以 tool\_enabled = False 实现。（4）采样时沿用冻结后端的 top\_p = 0.95；R14 算力匹配版的每轮生成上限为 round(1024 × 4/14) = 293（执行模型不开启思考）。（5）日志只记录各单位的用时，不显示准确率，以保持盲态。脚本在模拟数据上通过了计划、去重、模拟重启后的续跑、TTS 采样数的计算与 14B 单位的测试。

### 增补登记（四）：主要检验的操作性定义（2026-11-11，在任何结果打开之前）

以下细节是实现 8 个主要检验所必需、而上文未写明的部分，在终测运行与任何统计分析之前登记；检验的对象、方向、界值与 Holm 族均不变。

1. **p 值与 Holm**。每个主要检验的 p 值定义为 bootstrap 分布越过零假设边界的单侧尾部概率的两倍（上限为 1），使得“p < 0.05”与“95% 百分位区间不含边界”等价；一个假设含多个分量时，按交并原则取各分量 p 值的最大值。8 个 p 值以 Holm 法在 0.05 水平校正。“方向相反”指 95% 区间整体落在预言的反方向。
2. **HP1**。分析对象为 M-E 的 8 次运行（纯自我微调）。更新前的零档题：T 上 S0 的 32 次采样全部答错的题；离开零档：该运行最终配置在 T 上的 32 次采样中至少答对一次；重测基线：同一批题在 S0 独立重测的 32 次采样中至少答对一次。“已解决的反馈题”为该运行各区块边界 SFT 训练数据中出现的反馈题（训练数据未保存题号，按提示中的问题与证据文本对应回 L\_fb）。相关度按上文定义：SQL 子句关键词集合（SELECT、DISTINCT、JOIN、WHERE、GROUP BY、HAVING、ORDER BY、LIMIT、UNION、INTERSECT、EXCEPT、子查询、CASE、CAST、IIF、LIKE、BETWEEN、IN、聚合函数与字符串、日期函数）的 Jaccard，与所引用表名、列名集合（标准 SQL 中与该库模式名称相符的标识符，小写）的 Jaccard 各占一半，取对已解决反馈题的最大值；低相关子集为相关度低于全部（题, 运行）对的中位数者。斜率由以离开零档为因变量、相关度为自变量的逻辑回归估计，区间对运行（种子）bootstrap 10,000 次；非优效分量为低相关子集的离开比例减重测比例，95% 上限 ≤ +0.02。两个分量都通过才算支持。
3. **HP2**。M − F-closed 的 T 上 pass@1 之差，按种子 1–8 配对，对种子 bootstrap 10,000 次。
4. **HP3**。取 replay.csv 中逐次重复的选择损失：分量一为整个 D 题库（reuse = all）上“系统偏差 − 死题噪声”之差，按重复序号配对，2.5% 分位数 > 0；分量二为系统偏差下“整个题库 − m = 800（每轮新抽）”之差，95% 区间落在 ±0.0005（±0.05 个百分点）之内。两个分量都通过才算支持。
5. **HP4**。四格各 10 个种子，提案者训练主效应 = \[(M + M-noE) − (M-noP + M-h)\] / 2，执行者训练主效应 = \[(M + M-noP) − (M-noE + M-h)\] / 2，交互 = (M − M-noP) − (M-noE − M-h)，按种子配对、对种子 bootstrap 10,000 次。判定用的 p 值为三个效应 p 值最小者乘以 3（组内 Bonferroni）。等价检验为 TOST，α = 0.05（90% 区间落在 ±0.01 之内）；检验功效按 bootstrap 标准误、以 ±1 个百分点的真实效应近似计算。
6. **HP5**。A 类：S0 的 32 次采样全错而 R14 至少答对一次的 T 题；B 类：两者都全错。M-E 中 A、B 两类的低相关子集分别做非优效检验（同 HP1）；M 对 M-E 在 A 类整体上比较离开零档的比例，按种子 1–8 配对，单侧优效（区间下限 > 0）。三个分量都通过才算支持。
7. **HP6**。A\*(指标) = 各状态上“正确诊断一档的指标 − 无反馈一档的指标”的平均，指标为改进概率与平均真实收益，8B 提案者；定义与冻结的 tier2\_ustep.py analyze 相同，区间对状态 bootstrap 2,000 次；两个指标各占 Holm 族中的一个检验。
8. **HP7**。终点收益为各运行最终配置在 T 上的 pass@1 减去 S0 在 T 上的 pass@1；预测变量取存档 hp7\_predictions.json 中软标签版本的 G₁ 与 α + β（硬标签版本作为敏感性分析）；对 20 次运行逐一留出，以其余运行拟合带截距的线性模型并预测留出者，比较两个预测变量的平均平方误差，差值 = MSE(α + β) − MSE(G₁)，按条件分层对运行 bootstrap 10,000 次，下限 > 0 为支持。

### 终测完成记录（2026-11-13）

终测于 2026-11-13 06:14 完成：355 个评测单位全部写出，无残留的临时文件；包括 R14（2 个单位）、R14 算力匹配版、独立重测与等总算力的 TTS。TTS 按 S0 覆盖采样实测的单次成本与 M 条件的平均学习成本折算，每题采样数 N = 138。此前已完成：第二级新增部分（2026-11-10 08:06，新增 272 个配置）、改进者探针（11 个变体）与正对照的评测。全部结果在统计分析代码冻结并登记之前不打开。

**条件识别的说明**：M-m50 的运行以 --condition M --m 50 启动，运行清单中的条件名为 M。终测脚本按清单中的条件名筛选，因此对 M-m50 的 5 次运行也做了 HS4 的交叉评测、强制与禁止取值查询，以及 ΔV\_h 的补测（“强制”与“禁止”各 15 个单位，而非 10 个）。这些只是额外的数据，不影响任何已登记的检验；**全部分析一律按运行编号的前缀识别条件**（F\_M\_s、F\_MnoP\_s、F\_MnoE\_s、F\_Mh\_s、F\_ME\_s、F\_Fclosed\_s、F\_Mtool0\_s、F\_Mjudge\_s、F\_Mm50\_s），HS4 只用 F\_M\_s 的 10 次运行，HS8 与 HS10 只用四格条件。滚动真值样本当初即按前缀选取，未受影响。

**结果备份（2026-11-13 15:11）**：runs、archive、logs、全部日志、全部 .py 与 .sh 文件，以及逐文件 SHA-256 清单 manifest\_2026-11-13.sha256，打包为 results\_2026-11-13.tar.gz（34 GB），SHA-256 a10b084450b39eb0192bb18798bf5eb21c80b4370c4980095640c48126850810。打包时尚未运行任何统计分析。

**Entry of Addenda V–IX-a (2026-11-17 22:35 KST).** Addenda V, VI, VII, VIII, IX and IX-a below had not been entered in this document before. They are entered here on 2026-11-17, after the analyses they govern had been run, as in the files delivered at the time, with the date of entry filled in for IX and IX-a. The date in each heading is the date on which the addendum was drafted; where a heading also says "registered", no earlier time-stamped record of that registration has been identified. Addendum V also appears in the English copy of this preregistration. The code hashes named in each addendum are listed in the server archives (`ARCHIVE_SHA256_2026-11-15.txt`, `ARCHIVE_SHA256_gt_v1.txt`, `ARCHIVE_SHA256_gt_v2.txt`).

### Addendum Registration (V): Reference \[110\] Addition and Descriptive Summary Refinement for Exploratory V-Trajectory Comparison (2026-11-14, prior to any statistical analysis)

Prior to freezing and executing the final statistical analysis scripts, the following two items are registered; the 8 primary tests and secondary tests (HS1–HS10) remain unchanged, and no new standalone hypothesis tests are introduced:

1. **Addition of Reference \[110\] (and division of labor with \[89\]\[93\]\[95\])**: Meng et al. (2026, *RSIBench-Data: Benchmarking Data-Centric Research for Recursive Self-Improvement*, arXiv:2607.25886) is added as Reference \[110\]. Distinct from \[89\] (which jointly modifies data, trainer, and harness) and \[93\]\[95\] (which emphasize cross-split generalization gaps), Reference \[110\] is cited specifically to contrast single-surface controlled evolution under fixed infrastructure and the empirical post-peak regression phenomenon wherein 78.26% of searches continuing past their best observed score finish below their own historical peak.
2. **Descriptive Summary Refinement for the Registered Exploratory "V-Trajectory Comparison" (no new standalone metric)**: Under the first exploratory analysis item ("compared against block-end `V` trajectories across closed-loop conditions"), the "proportion of runs per condition whose final Block-4 score `V_4` falls below their own historical peak `V_{\max} = \max_{0 \le t \le 4} V_t`" and the "mean peak drawdown `V_{\max} - V_4`" are specified as descriptive trajectory summary readouts to align with Reference \[110\]. **Boundary distinction from existing metrics**: (a) Tier-1 selection loss `\hat{J}^*_{\mathcal{P}} - \hat{J}_T(\omega_{\mathrm{sel}})` measures the gap between the entire candidate pool (including rejected candidates) and the endpoint, mixing false rejections and false acceptances, while the plateau metric (`V_4 - V_3`) captures only stability across the final two blocks; this summary readout specifically characterizes cross-block peak drawdown among configurations that passed gating to become incumbents; (b) To separate runs that remained at `S_0` due to zero acceptances/updates, proportions are reported across both all runs and the subset of runs with at least one state update (or `V_t > V_0`), alongside counts of drawdowns exceeding `0.5` percentage points (matching the `\Delta V` threshold in HS8). **Known information disclosure**: Because block-end `V` scores were previously displayed during `status.py` design checks, this readout is restricted strictly to descriptive presentation of the registered `V`-trajectory comparison, with no `p`-values computed and no entry into any hypothesis-testing family.

### Addendum Registration (VI) — Analysis code freeze for the primary tests (2026-11-14)

Status at registration: all experiments are finished. No primary analysis has been run on real data, and no primary result has been inspected. This addendum does four things: it freezes the analysis code, fixes the operational conventions that Addendum IV left open, changes the inference method for the three seed-level tests (Section 3), and adds two sensitivity analyses (Section 4). Hypotheses, predictions, the 8-test Holm family, alpha = 0.05, and the equivalence and non-superiority bounds are unchanged.

#### 1. Frozen code

- `primary_analyze.py` — SHA-256 `c53af4fcb22fac27db4042e6588821498e93592c628ecd745bd7529bacda588a` (599 lines). Its full operational wording is in `IMPLEMENTATION_NOTES` inside the script.
- `primary_sim_test.py` — SHA-256 `f013c50948f8a8a151b6a081975572080def3504818bf53c9e2d8116677de7d9`. It builds synthetic worlds with planted predicted, null, and opposite-direction effects, including accepted and rejected executor boundaries. Before registration, the script returned the planted decisions in these worlds. It flagged no false support in the null worlds checked, under the primary rules below.

#### 2. Operational conventions (left open by Addendum IV)

- (a) **p-values.** p = min(1, 2 × one-sided tail beyond the null boundary). A composite hypothesis takes the maximum of its component p-values. Holm is applied at 0.05 over HP1–HP7 (HP6 counted as two tests). Bootstrap intervals are percentile intervals.
- (b) **Solved feedback questions (HP1/HP5).** Primary: the union over all executor SFT jobs of the run (`adapters/executor/block<N>_job/data.jsonl`). Items are matched to L\_fb by the user-message `Evidence/Question` block; few-shot examples are excluded. An ambiguous match keeps all matching items. Unmatched blocks are counted and reported.
- (c) **Relevance.** Relevance = 0.5·Jaccard(SQL keyword sets) + 0.5·Jaccard(schema-matched identifiers).
  - Keyword list: clauses; SUBQUERY when the query has ≥2 SELECT; each aggregate, string and date function as its own element. The full list is in the script. String literals are removed before matching.
  - Identifiers: a token counts if it equals a table or column name of the question's own BIRD database.
  - Jaccard(∅, ∅) = 0. A run with no solved feedback question gets relevance 0.
- (d) **Low-relevance subset.** (question, run) pairs strictly below the median of their grid. Pairs tied at the median count as not low. The number of low pairs is reported. A component whose low subset is empty cannot be supported.
- (e) **Logistic slope.** Newton maximum likelihood with a 1e-6 ridge on the slope. A resample with no variance in the outcome or in relevance gets slope 0, and these resamples are counted.
- (f) **HP3, HP6, HP7.** As in the script notes. HP6 recomputes A\* with the definitions of the frozen `tier2_ustep.py analyze`.
- (g) **Diagnostic.** We report the share of pairs whose best-matching feedback question has a non-zero identifier component. T and L\_fb share no database, so relevance is expected to be mainly structural. This is a stated limitation.

#### 3. Inference for the seed-level tests (change before unblinding)

- **Affected tests:** HP2, the three HP4 effects, and HP5's M − M-E component.
- **New primary method:** Student-t inference over seeds (df = seeds − 1).
  - One-sided p = min(1, 2·P(t ≥ observed)), with 95% t intervals.
  - HP4: two-sided p per effect, omnibus p = 3 × min p. TOST requires the 90% t interval to lie inside ±0.01. Power is computed with SE = sd/√n.
- **Reason:** in simulation, the percentile bootstrap registered in Addendum IV rejected a true null at 5.2–5.75% over 8–10 seeds, against the nominal one-sided 2.5%. The HP4 omnibus rejected at 15.8% against 5%. Inference from seed-level means is exact under normality.
- **Bootstrap results:** the Addendum IV bootstrap versions are still computed and reported as Sensitivity (i).

#### 4. Sensitivity analyses

Each sensitivity analysis is substituted into the same 8-test Holm family and reported beside the primary decisions. None replaces a primary decision.

- (i) The percentile bootstrap for the seed-level tests (Addendum IV as originally registered).
- (ii) **Two-way bootstrap.** HP1 (slope and non-superiority) and HP5 components A/B, with M-E runs and zero-bin questions resampled independently. This adds the question-level uncertainty, including the retest's, that the run-cluster bootstrap omits. Resamples whose low subset is empty are excluded from that component, and the number of resamples used is reported.
- (iii) **Accepted boundaries only.** HP1 and HP5 A/B recomputed with solved feedback questions taken only from SFT jobs of blocks whose executor checkpoint replaced the executor (`checkpoints.csv`: role executor, replaced = 1). The median is recomputed on that grid.
- (iv) HP7 with hard-label predictors, and with the direct estimator Ĝ (as registered in Addendum II).

#### 5. Order of operations

1. Register this addendum.
2. Copy the frozen script to the server and verify its SHA-256.
3. Run it once.
4. Archive the console output and `primary_results.json`, with their SHA-256 hashes.
5. Report every primary and sensitivity result, whatever the outcome. Where a sensitivity analysis disagrees with the primary decision, report and discuss the disagreement without changing the primary decision.

### Addendum Registration (VII): Analysis code freeze for the secondary family (2026-11-15)

**Status at registration.** The primary tests were unblinded on 2026-11-14/15 (Addendum VI run), followed by the exploratory HP1/HP5 diagnostics. No secondary analysis has been run, and no secondary result, frozen-script output or readout listed below has been opened. The analysts know the primary results. Where that knowledge bears on a secondary decision, it is disclosed below (Section 3).

#### 1. Frozen code

- `secondary_analyze.py` — SHA-256 `a697983d3fb2e3d7852fd4429c1b715bcd99d0cfa1fe02da964b268cf370b6e6` (617 lines). Its operational wording is in `NOTES` inside the script.
- It imports frozen code and copies none of it:
  - `primary_analyze.py` (`c53af4fc…a588a`);
  - `hs8_analyze.py` (`c9c26f7f…0d984d`): `load`, `predictors`, `metrics`, `g1`;
  - `tier1_analyze.eb_soft`;
  - `tier2_ustep.unit`.
- `secondary_sim_test.py` — SHA-256 `c67de44f5fa57f131f9eb9b71da2bee05f84707fddc1924d7163abd777237558`. It adds secondary data to the primary simulation worlds, in an effect world and a null world.
- Simulation results before registration:
  - **Null world:** no hypothesis was falsely supported.
  - **Effect world:** every planted effect large enough to detect was supported (HS3, HS4, HS5, HS9, HS10), and the HS4 mediation rule fired.
  - **BH implementation:** matches SciPy's `false_discovery_control`.

#### 2. Secondary family and decision rule

- **Family and procedure.** Benjamini–Hochberg at FDR 0.10, applied to one p-value per registered secondary hypothesis: HS1, HS3, HS4, HS5, HS6, HS7, HS8, HS9, HS10. HS2 remains deferred.
- **Combining components into one p.**
  - A hypothesis that needs all of its components takes the maximum component p.
  - A hypothesis that is supported if any component is takes min(1, k × min p), within-hypothesis Bonferroni, as the HP4 omnibus does.
  - Component results are reported but carry no separate claim.
- **p-value conventions (as Addenda IV/VI).**
  - Directional p = min(1, 2 × one-sided tail beyond the null).
  - TOST p = the larger of the two one-sided t p-values.
  - Comparisons at seed or run level use Student t over runs (option A2), with the bootstrap reported as a sensitivity analysis.

| ID | Operational definition | Combination |
| --- | --- | --- |
| HS1 | J\_D − J\_D′ of each run's final configuration (greedy), per condition (9), one-sided t (H1 > 0). The S0 gap, where an S0-identical unit exists, and each condition's excess over it are reported descriptively. | Any: 9 × min p |
| HS3 | Per run, pass@32 − S0 pass@32 for M (F\_M\_s) and M-E; TOST at ±1 pp (see Section 3). Two-sided difference tests are reported. | All: max TOST p |
| HS4 | F\_M\_s runs only. Interaction = (final − cross\_S0\_harness) − (cross\_base\_exec − S0), two-sided t. Force and disable vs final are reported with t intervals, together with fixed-rule adherence: *triggered* = at least one value lookup; *adopted* = a returned value appears inside a string literal of the final SQL. **Mediation wording:** "supports mediation" only if HS4 is supported AND disabling lookups lowers pass@1 (95% upper bound < 0); otherwise "does not support mediation". | Interaction p |
| HS5 | A\*(8B) − A\*(4B), with A\* as in the frozen U-step analysis (EB prior on the main proposals only, invalid proposal = 0), paired by state, bootstrap over states, two-sided per metric. | Any: 2 × min p |
| HS6 | M-h − F-closed, T pass@1, seeds 1–8 paired, one-sided t. | — |
| HS7 | 8B recognition accuracy against 0.25, bootstrap over states as in the frozen analysis; exact binomial as sensitivity. 4B, the cross-tabulation and the shuffled-log control are reported, not tested. | 8B p |
| HS8 | Frozen `hs8_analyze` pipeline and its two-stage bootstrap. **BH entry:** the rolling estimate pooled over the four cells, p = max(p\[accuracy − baseline > 0\], p\[τ > 0\]), so validity requires both. The frozen estimate, rolling − frozen, the harness-channel stratum (M-h, M-noE), the mixed stratum (M, M-noP) and the pure harness-channel target ΔV\_h (Addenda II/III) are reported with intervals. | All: max |
| HS9 | 14B − 8B at the oracle level per state; EB prior fitted jointly over the main and extra proposals (as registered 2026-11-07); one-sided per metric. | Any: 2 × min p |
| HS10 | Rolling samples of blocks 2–3; q₊ and β from `hs8_analyze.g1`; Ĝ = mean(d × true gain); contrasts without /2. Two-stage bootstrap: paired seeds resampled across the four cells, then candidates resampled within (cell, block) from the selected runs. Two-sided per component. | Any: 9 × min p |

#### 3. Disclosures

- **HS3 bound.** The preregistration names TOST for HS3 but registers no bound. The ±1 pp endpoint bound of HP4 is adopted here, after primary unblinding. The exploratory HP1 diagnostics already showed 37.5% zero-bin escape for M-E, against a 3.4% retest rate. That implies a pass@32 shift for M-E far outside ±1 pp. HS3's equivalence outcome for M-E is therefore effectively known before this run and is reported as such. It must not be presented as an independent confirmation.
- **HS6** is the exploratory M-h − F-closed contrast of the 2026-11-03 log, promoted to HS6 in the addendum of the same date. Its test is unchanged.
- **HS8 BH entry.** Choosing the rolling estimate as the BH entry, and taking max over its two criteria, is an operational choice made here. The frozen estimate and the comparison are reported regardless.

#### 4. Readouts without tests (descriptive or exploratory; no BH entry)

- **Reference conditions vs M:**
  - TTS at equal total compute (N from the plan): execution-consistency vote over status-ok samples, ties to the earliest sample, no gold SQL.
  - TTS@32 from the S0 samples.
  - R14 and compute-matched R14.
- **V trajectories:**
  - the Addendum V peak-drawdown readout: share of runs ending below their own peak, mean drawdown, number of drawdowns > 0.5 pp;
  - each reported over all runs, over runs with a state update (any accepted harness change or executor replacement), and over runs with some V\_t > V\_0;
  - the plateau V₄ − V₃.
- **J\_D′ − J\_V** per condition.
- **Pooled proposer probe:** the mean over trained variants of the per-round difference to the untrained 8B; invalid proposals count as 0 (valid-only as sensitivity); bootstrap over rounds.

#### 5. Not covered by this script (to be run or registered separately)

- **Positive control:** the frozen `positive_control.py analyze`, run as registered.
- **Three ground-truth sensitivity analyses:** sampled manual check, row-subset re-execution, exclusion of suspicious questions. These need a sampling sheet and manual grading.
- **Remaining exploratory metrics:** signal audit, context length, zero-improvement control, information channels, stagnation attribution. Exploratory only; to be scripted later.

#### 6. Order of operations

1. Register this addendum.
2. On the server, verify the SHA-256 of `secondary_analyze.py`.
3. Run the frozen scripts whose outputs are archived alongside: `tier2_extra.py analyze`, `hs8_analyze.py`, `positive_control.py analyze`.
4. Run `secondary_analyze.py` once.
5. Archive all console outputs and JSON files, with their hashes.
6. Report every result, whatever the outcome.

### Addendum Registration (VIII): Post-unblinding exploratory analyses and a second positive-control calibration (drafted 2026-11-15, registered 2026-11-16)

**Status.** The primary family (Addendum VI) and the secondary family (Addendum VII) have both been run and unblinded. Everything registered here is **exploratory**:

- it enters no hypothesis-testing family;
- it changes no registered decision;
- it is reported with effect sizes and intervals only.

It is registered so that the code and the design of the second positive control (Section 2) are fixed before that GPU evaluation runs, and so that the order of events is on record. The two readouts in Section 1 were run before this registration; their results, listed below, were therefore known when it was written.

#### 1. Exploratory readouts already run (no GPU)

- **`exploratory_readouts.py`** (SHA-256 `adbd5ca1bf8c5bf6f22abde4bfe89c34b74f6e98295c38fe16143878a758a581`), run 2026-11-15 on the existing final-test units. It reports:
  - T pass@1 per condition;
  - paired contrasts against M-E (executor SFT at block boundaries, no harness search);
  - cumulative learning cost per condition (`learn_cost_gpu_h` at block 4);
  - 32-sample voting on each run's final configuration.
- **Reported results:**
  - M − M-E = −0.30 pp \[−3.18, +2.58\] over 8 paired seeds;
  - M-E learning cost 1.18 GPU-h, against M's 3.20 GPU-h;
  - 32-sample voting adds +4.6 to +5.1 pp over greedy for M, M-noP and M-E, and +3.7 (M-tool0) to +6.5 pp (M-judge) across all conditions with executor training.
- **Interpretation limits:**
  - with 8 seeds, equivalence within ±1 pp is not shown;
  - the harness-loop vs. SFT-only comparison is exploratory, not confirmatory.
- **`vote_curve.py`** (SHA-256 `1efce75645826c9d1313f593430728553fab44315be100b7f3eb88f5430aa66b`). The first version (`a4600268…3200a8f`) was killed for lack of memory before writing any output; the replacement changes only how units are loaded (one at a time, without caching), and gives identical output on the simulation data. It computes voting accuracy and pass@k at k = 1, 2, 4, 8, 16, 32 from the existing samples, as well as:
  - k = 64 for S0, pooled with the independent retest;
  - k = 138, the equal-compute TTS unit.

  Implementation details:
  - each k uses 20 random subsets shared across questions;
  - the vote rule is identical to `secondary_analyze.vote_correct`, verified to agree exactly on full sets and on subsets.

  Run 2026-11-15 (about 23:40), before this registration. **Reported results:**
  - S0 voting accuracy: 43.31% at k = 1, 46.28% at k = 32, 45.96% at k = 64 and at k = 138;
  - trained conditions at k = 32: M 52.46%, M-noP 52.91%, M-E 53.23%; R14 54.63%; F-closed 44.35%;
  - M-h and M-noE lie within 0.3 pp of S0 at every k.

#### 2. Second positive-control calibration (GPU, not yet run)

- **Reason.** The registered control (`positive_control.py`, 2026-11-10) passed calibration for 0 of 2 weaken–restore pairs, both of which weakened S0. It therefore could not show that the gate detects a known improvement.
- **Code.** `pc2_build.py` (SHA-256 `3e55e921ad0de551143d2b5cee1319f8d77699c96bda89d843f0d143fd50d75e`) only builds a new pair set. Evaluation and analysis use the frozen `positive_control.py` (SHA-256 `475fb8e3…cafb913`) unchanged: `eval` and `analyze`, with the same calibration rule, truth set, detection draws, thresholds and seed.
- **Weakenings, fixed here before any evaluation.** Each restoration is the S0 configuration itself.
  1. `instr_min`: instructions replaced by "Write one SQLite query that answers the question."
  2. `no_selfcorr`: self-correction off.
  3. `no_workflow`: empty workflow.
  4. `instr_min+no_selfcorr`: weakenings 1 and 2 together.
- **Decision rule (frozen, unchanged).**
  - A pair is used only if its restore gain on D′ has a 95% lower bound > 0.
  - Used pairs report their effect on O and the gate's detection rate at m ∈ {50, 200, 800}, both unadjusted (p ≤ 0.10) and at the strictest BH threshold (p ≤ 0.10/8).
  - Unused pairs are reported.
- **Scope of the conclusion.** A used pair shows that the gate detects an improvement of that size. It says nothing about smaller, naturally generated improvements. The weakenings were chosen after the first control failed and after unblinding; this is disclosed.
- **Reuse.** S0's existing evaluation is copied from `runs/pc` (same configuration key, same base executor, same item sets). Only the four weakened configurations are evaluated, an estimated < 1 GPU-hour.
- **Simulation test.** On simulated evaluations, weakenings with a planted loss passed calibration, those without one did not, and detection rose with m.

#### 3. Order of operations

Already done before registration: `exploratory_readouts.py` and `vote_curve.py` (Section 1).

1. Register this addendum.
2. Start the GPU instance and verify all hashes.
3. Run `pc2_build.py`, then `positive_control.py eval`, then `positive_control.py analyze`.
4. Archive the console outputs and JSON files, with their hashes.
5. Report all results, whichever pairs pass.

### Addendum Registration (IX): Operational definitions of the three ground-truth sensitivity analyses (drafted 2026-11-16; entered in the preregistration log on 2026-11-17 22:35 KST, after version 1 of the code had been run — see Addendum IX-a)

**Status.** The preregistration lists "three sensitivity analyses for ground-truth grading: sampled manual verification, re-execution on random row subsets of the original databases, and exclusion of suspicious questions; primary conclusions are deemed independent of grading loopholes only if they hold under stricter grading". It gives no operational definitions. This addendum supplies them.

**Disclosure.** These definitions were written on 2026-11-16, after the primary family (Addendum VI) and the secondary family (Addendum VII) had been run and their results were known. They were written before any of the three analyses was run on the real data. The addendum was not entered in the preregistration log before version 1 of the code was run (2026-11-16 and 2026-11-17); the text below is as drafted on 2026-11-16, apart from this heading and this sentence, and the corrections are in Addendum IX-a. They change no decision in either family. Their only output is the statement, per conclusion, "holds" or "does not hold" under stricter grading.

#### 1. Code

- `gt_sensitivity.py`, SHA-256 `c1a7b9fe621607a1204f4f2f7275461329935c426dcae6e56ea3914140ec5042`. CPU only.
- It imports, unchanged, the frozen `primary_analyze.py` (SHA-256 `c53af4fc…cda588a`) for run selection and Student-t inference, and the frozen `agent_rsi.sqlexec` and `agent_rsi.common` for SQL execution, result hashing and Wilson intervals.
- Seeds are fixed in the code: 20261116 for the row subsets, 20261117 for the manual sample.

#### 2. Scope

- The two supported primary conclusions whose endpoint is greedy pass@1 on T:
  - **HP2**: M − F-closed, paired over seeds 1–8;
  - **HP4**: the 2 × 2 effects (proposer, executor, interaction) over 10 seeds.
- Inference is the same as in the primary analysis (Addendum VI, option A2): Student t over seeds; HP4 omnibus p = min(1, 3 × smallest two-sided p); TOST for each HP4 effect against ±1 pp.
- HP1 and HP5 are outside this scope: they use 32-sample units, for which the generated SQL text was not stored. HP3, HP6a, HP6b and HP7 are not pass@1 endpoint tests.

#### 3. Definitions

**(b) Re-execution on row subsets.**

- For each development database, three copies are built. In copy 1, 2 and 3 every table keeps each row independently with probability 0.5, 0.7 and 0.9. The decision for a row is a fixed hash of (seed, copy, table name, rowid). Tables without a rowid are kept whole. Indexes and views are re-created; triggers are not.
- A greedy answer is **strict-correct** if it is correct under the registered grading and its result set equals the gold result set on every copy on which the gold query executes.
- A copy is **informative** for a question if the gold query returns at least one row on it. The number of informative copies is reported.

**(c) Suspicious questions.** Defined without reference to any model output. A question is suspicious if, on the original database, its gold query:

- returns no row, or
- returns only NULL values, or
- does not execute within the registered 30 s limit.

Suspicious questions are removed from T and pass@1 is recomputed on the rest.

**(a) Sampled manual verification.**

- Sources: S0, the M runs, the F-closed runs.
- Per source: 25 greedy answers graded correct by execution and 10 graded incorrect, drawn uniformly over (run, question) pairs. This gives 105 sampled answers.
- The sheet shows the question, the evidence, the gold SQL, the predicted SQL and a preview of both results. It does not show the source. Items are in random order. The key is in a separate file that is not opened before grading is finished.
- The grader marks each answer:
  - **Y** if the predicted query returns what the question asks for, given the evidence. Differences in column order, aliases or formatting do not matter. The judgment is made against the question, not against the gold query.
  - **N** otherwise.
  - **U** if unsure. Unsure items are left out of the rates and counted.
- The grader also marks whether the gold query itself is wrong.
- A sampled answer that contains no SQL is counted as N and is not shown.
- One grader (the author). This is not an independent second grading.
- Reported per source: the false-positive share among execution-correct answers and the false-negative share among execution-incorrect answers, each with a Wilson 95% interval; pass@1 corrected by these two shares. This analysis is descriptive.

**Integrity check.** For every execution-correct answer, the result hash stored at final test must equal the gold result hash recomputed here from `T.jsonl` on the original database. The number that differ is reported. The expected number is 0.

#### 4. Decision rule

Four gradings are reported side by side: registered; strict (b); excluding suspicious questions (c); strict and excluding suspicious questions (b + c).

- **HP2 holds** under a grading if its test gives p ≤ 0.05/8.
- **HP4 holds** under a grading if its omnibus test gives p ≤ 0.05/7. The TOST result for the proposer effect (inside ±1 pp or not) is reported beside it.

These are the Holm thresholds the two tests faced in the primary analysis. Following the registered sentence, a conclusion is described as independent of grading loopholes only if it holds under (b), (c) and (b + c).

#### 5. Known limits, stated in advance

- Strict grading can reject an answer that is semantically correct, for example when ties under `ORDER BY … LIMIT` are broken differently on a subset. It is stricter, not more accurate.
- A copy on which the gold query returns no row is a weak test: any query that also returns no row passes.
- With 25 answers per cell, the manual check is coarse. An observed 0 of 25 has a 95% upper bound of 13%.
- The suspicious-question rules catch only gold queries with degenerate results. They do not catch a gold query that is wrong but returns rows; the manual check counts those in its sample.

#### 6. Tests on simulated data (2026-11-16)

- On simulated runs, the registered grading reproduced the HP2 and HP4 estimates and p-values of `primary_analyze.py` exactly.
- Answers that equal the gold result on the full database but not on subsets were planted in the M runs only. The strict regrading flagged exactly the planted answers in 67 of 67 units, and flagged none in a world without planted answers.
- With planted answers, the manual-check path counted them as false positives when they fell in the sample (in 3 of 5 sample seeds, at a planted rate of 6.9%).
- The subset builder was tested on table and column names that need quoting, a table without rowid, a view, a trigger and an index; two builds gave identical row sets.

#### 7. Order of operations

1. Register this addendum.
2. Verify the script hash on the server.
3. Run `build`, `regrade`, `sheet`, then `analyze` without the manual sheet.
4. Grade the sheet without opening the key.
5. Run `analyze` again with the graded sheet.
6. Archive console outputs and result files with their hashes.
7. Report all four gradings and the manual rates, whatever they show.

### Addendum Registration (IX-a): Correction to the ground-truth sensitivity code before any HP2/HP4 result under stricter grading was computed (drafted 2026-11-17; entered in the preregistration log on 2026-11-17 22:35 KST)

**What happened.** Version 1 of `gt_sensitivity.py` (SHA-256 `c1a7b9fe621607a1204f4f2f7275461329935c426dcae6e56ea3914140ec5042`, Addendum IX) was run on the server:

- `build`, 2026-11-16;
- `regrade`, first attempt 2026-11-16, stopped after 3 of 67 units;
- `regrade`, complete run 2026-11-17.

`analyze` was started once and failed, because the strict-grading file did not yet exist. It has not been run since. **No HP2 or HP4 result under stricter grading has been computed.**

The `regrade` console does print, for each unit, its pass@1 under the registered and the strict grading. Those per-unit values were seen before this amendment was written.

**Error in version 1.**

- Version 1 re-executed the gold queries with the 30 s limit that applies to predicted SQL.
- The registered gold results (`gold_index.jsonl`) were computed once, with a 300 s limit. On 2026-10-09 all 1,534 gold queries for T executed, and 3 took longer than 30 s (MOP Section 4, data-preparation record).
- In the version-1 build, 54 gold queries did not execute within 30 s on the original database. They were therefore flagged as suspicious ("not executable"), and their copies were left untested.
- In the version-1 regrade, the integrity check found that 65 of 46,838 execution-correct answers did not match the recomputed gold result. The expected number was 0.

**Second problem: results depend on timing.** The first three units were graded twice with the same code and the same database copies, and the results differed:

| Unit | Attempt 1: answers failing a subset (per copy) | Attempt 2: answers failing a subset (per copy) |
| --- | --- | --- |
| S0 | 61 \[50, 29, 23\] | 60 \[50, 29, 24\] |
| M, seed 1 | 68 \[51, 32, 25\] | 70 \[53, 35, 28\] |
| M, seed 2 | 68 \[49, 40, 30\] | 68 \[49, 41, 31\] |

The difference has to come from queries that time out in one run and not in the other. Time-outs depend on CPU speed and on how many queries run in parallel. MOP Section 3 already requires every run to use the same class of CPU for this reason. The number of CPU cores of the instance used for version 1 has not been recorded.

**Changes in version 2** (`gt_sensitivity.py`, SHA-256 `5e8eca62e6b78214581ce3a6144dfbd845637d99182aff025d7d2e258db84518`):

1. **Gold reference.** On the original database, the reference is `gold_index.jsonl` itself, exactly as in the registered grading. Gold queries are re-executed only as a check and on the database copies, both with the registered 300 s limit. Predicted SQL keeps the registered 30 s limit.
2. **Suspicious questions.** "Not executable" now means not executable in `gold_index.jsonl`. The other two rules (no row; only NULL values) are unchanged.
3. **Time-outs on copies.** A predicted query that times out on a copy is re-run once on its own. If it still times out, the outcome is recorded as a time-out and does not count as a result mismatch.
   - The registered grading scores time-outs as wrong. The purpose of this analysis, however, is to detect answers whose result differs from gold, and a time-out on a smaller copy says nothing about the result.
   - Sensitivity: a fifth grading also counts these time-outs against the answer, and it is reported beside the four registered gradings.
   - This rule was set after the version-1 per-unit values had been seen.
4. **CPU guard.** The number of parallel workers defaults to the CPU cores available, at most 16. The script stops if fewer than 4 cores are available, or if more workers than cores are requested.
5. **Recording.** The outcome on every copy (match, differ, error, time-out, untested) is stored for every answer.
6. **Two integrity checks:**
   - (i) the recomputed gold result against `gold_index.jsonl`, for every question;
   - (ii) the stored final-test result of every execution-correct answer against `gold_index.jsonl`.

   Both are expected to be 0.

**Unchanged:** the scope (HP2, HP4), the three keep rates and the seed, the manual-check design, the decision rule, the Holm thresholds, and the inference.

**Tests (2026-11-17, simulated data).**

- Version 2 gives the same four gradings as version 1.
- The CPU guard stopped on a 2-core container.
- A predicted query planted to time out on every copy was recorded as `TTT` and kept its strict credit. The fifth grading counts it against the answer.

**Handling of version-1 outputs.** The version-1 console files and result files are kept unchanged in `analysis/gt/` and archived with their hashes. They are not used for any reported result. Version 2 writes to `analysis/gt_v2/`.

**Ground-truth sensitivity, version 2: run record (2026-11-17).** `gt_sensitivity.py` version 2 (SHA-256 `5e8eca62e6b78214581ce3a6144dfbd845637d99182aff025d7d2e258db84518`) ran on an instance with 18 CPU cores and 16 SQL workers. `build`: integrity check (i) found the recomputed gold result equal to `gold_index.jsonl` for 1,526 of 1,534 questions. `gt_check8.py` (SHA-256 `6ae780b15065bfc9f1291e54355f600df2cdc0c503420ae06aa9baa26d0fdb2a`), run after `analyze`, showed that all 8 differing gold queries use the current date (`'now'`); in dev1106\_1118 the row count rose from 8,647 to 8,697, and dev1106\_178 gave 2 distinct results in 3 runs. 27 of the 1,534 T gold queries use the current date. No answer to the 8 questions was execution-correct in any of the 67 units; without them, HP2 and HP4 keep their decisions under the registered and the strict grading. Suspicious questions: 2 (gold returns only NULL values). `regrade`: integrity check (ii) 0 of 46,838 differ; copy outcomes 132,816 match, 7,698 differ, 0 errors, 0 time-outs. `analyze`: HP2 and HP4 hold under all five gradings. Registered: HP2 +7.55 pp, p = 0.00018; HP4 omnibus p = 0.00076. Strict: HP2 +7.18 pp \[4.83, 9.52\], p = 0.00017; HP4 executor +3.35 pp \[1.92, 4.78\], proposer −0.16 pp (90% interval −0.74 to +0.42), omnibus p = 0.0015. Manual check: the first `analyze --graded` (console SHA-256 `799dbd603f8e241b0976c73659c276e19fb92a0ddda6a9cd59c34823dfb848c5`) was run on an unfilled sheet (its hash equals that of `manual_sheet.csv`) and gives no result; the grading is pending.

**Equal-compute TTS budget (found 2026-11-17 from `plan.json`).** `final_test.tts()` averaged the learning cost over the 15 runs whose manifest condition is M (10 M runs and 5 M-m50 runs), giving 2.87 GPU-hours, 0.0486 s per item-sample and N = 138. The 10 M runs alone average 3.20 GPU-hours, which gives N = 154 under the same rule. This affects only the equal-compute TTS readout.

### Addendum Registration (IX-b): AI-drafted, author-verified grading for the manual check (drafted and entered 2026-11-18, before any verdict was drafted)

**Change.** Addendum IX specified the sampled manual verification with one grader, the author. The grading is changed as follows, before any verdict has been drafted or entered.

1. **Drafts.** For each of the 105 rows of `manual_sheet.csv`, a draft verdict on the predicted query (Y, N or U), a draft verdict on the gold query (wrong: Y or N) and a one-line reason are written by an AI model. The model is Claude (Anthropic), model identifier `claude-opus-5-5`, working in the same assistant session that wrote the analysis code of this study.
   - The drafts use only the sheet: question, evidence, gold SQL, predicted SQL and the result previews.
   - The sheet does not show which system produced an answer. The key file (`manual_sheet_key.json`) is not opened by the author or given to the model before the final verdicts are fixed.
   - The drafts follow the grading rules of Addendum IX and of `manual_check_guide.md` (judge against the question and the evidence, not against the gold query).
2. **Verification.** The author reviews every row. He confirms or changes both verdicts and marks the row as reviewed. A row not marked as reviewed is not accepted by the conversion script. The author's verdicts are the final verdicts used in the analysis.
3. **Recording.** The drafts and the final verdicts are both kept in the graded file. The following are reported with the results:
   - the number of rows the author changed;
   - the agreement between draft and final verdicts.
4. **Unchanged.** The sample, the analysis (`gt_sensitivity.py analyze --graded`), the rates and their Wilson intervals are unchanged. The manual check stays descriptive and enters no decision rule.

**Reason.** The time needed to grade 105 rows from scratch. This reason is stated as it is.

**Known limits.**

- Final verdicts reviewed against a draft can lean toward the draft (anchoring), so the check is weaker than independent grading.
- The drafting model is not independent of the study: it wrote the analysis code and had seen the aggregate results. It has not seen which system produced any given row.
- Both limits are stated in the paper together with the generative-AI disclosure.

**Note to IX-b (2026-11-18 00:35 KST).** At 00:31 the key file (`manual_sheet_key.json`) was attached, together with the sheet, to the assistant session that IX-b names as the drafting model, before any verdict had been drafted; its contents were displayed to that session. The author states that he did not open the key. To keep the drafts blind, they are written instead by a new agent instance started from that session without access to its conversation. It receives only a copy of the sheet (SHA-256 `cc907d5e0959225b0369723d7cea3315a4eeaaabbc6fbc3bbfe8278562bebf02`; the same 105 items, saved without a byte-order mark) and the grading rules of `manual_check_guide.md`, and is instructed not to read any other file. The originating session only merges the drafts into the grading file, without changing them. The author's verification is unaffected.

**Drafts fixed (2026-11-18).** The new agent instance wrote drafts for all 105 items: `ai_drafts.csv`, SHA-256 `9f416d05e9cf6039b80fc1a501940bb3c1de6aa20f1871050dc48fe69cc15bfe` (pred\_correct: 68 Y, 31 N, 6 U; gold\_wrong: 8 Y, 97 N). The review workbook `manual_sheet.xlsx` was built from the sheet and these drafts by `review_xlsx.py` (SHA-256 `edf72c6a7892cbd63293588bc91ccc725343cbffad6c0e8b1d65341ca19eb572`), without changing any draft.

**Author review completed (2026-11-23).** An `analyze --graded` run on 2026-11-19 used a graded CSV that was not produced by this procedure (it showed 102 of 105 gold queries as wrong); it is superseded and not reported. The author then reviewed all 105 rows on a review page that showed each row with its AI draft and saved each confirmed verdict (first 2026-11-21 11:41 KST, last 2026-11-23 23:38 KST; median 41 s between consecutive confirmations). All 105 rows were marked reviewed. The author changed 7 of 105 verdicts on the predicted query (U→Y 3, U→N 2, N→Y 1, Y→N 1) and 3 of 105 verdicts on the gold query (Y→N 3); no notes were entered. Final verdicts: predicted query 71 Y, 33 N, 1 U; gold query wrong 5 Y, 100 N. `manual_sheet_graded.csv` (SHA-256 `540a2e714615dbac76a42fe9146e762746a5d88a6f30412082e1cb5a0bf2caea`) was made from the saved verdicts, the sheet and the drafts, without changing any verdict.

**Manual check result (analysis run reported 2026-11-25).** `gt_sensitivity.py analyze --graded` on `manual_sheet_graded.csv` (SHA-256 `540a2e714615dbac76a42fe9146e762746a5d88a6f30412082e1cb5a0bf2caea`): graded correct by execution but judged wrong, S0 2 of 25, M 3 of 24, F-closed 1 of 25; graded wrong but judged correct, S0 1 of 10, M 2 of 10, F-closed 0 of 10; gold queries judged wrong 5 of 105; unsure 1. Corrected pass@1 (descriptive only): S0 46.08%, M 52.18%, F-closed 38.63%. The five automated gradings are unchanged from the 2026-11-17 run: HP2 and HP4 hold under all of them.

**Archive of the ground-truth checks, version 2 (`analysis/ARCHIVE_SHA256_gt_v2.txt`, 2026-11-25).** `manual_sheet_gradedBAK.csv` is a copy of the blank sheet (same hash as `manual_sheet.csv`). The graded CSV used in the superseded run of 2026-11-19 was overwritten and is not in the archive.

```
5e8eca62e6b78214581ce3a6144dfbd845637d99182aff025d7d2e258db84518  gt_sensitivity.py
6ae780b15065bfc9f1291e54355f600df2cdc0c503420ae06aa9baa26d0fdb2a  gt_check8.py
6f91e2267edbf46ff9e66e86e3e5dc408b18ac3820b7b350dfb641275814d91e  analysis/gt_v2/analyze_console.txt
910ed2749377ecb70f47f2712fae6e4d0abe070e4619f99d65d26495444f1d65  analysis/gt_v2/analyze_manual_console.txt
a2d8893d7cdbd086f90fa35a99471af7834b5d5fd56003aeb11dab5f47dfabd5  analysis/gt_v2/build_console.txt
6e5c1c81b5419856086f1905478828b0dbe3fe5e22fb5f3c65418af36148ce15  analysis/gt_v2/check8_console.txt
356a7775d3ce443d505767cc368fc971e5e4b69d07024160fbf63784d8189374  analysis/gt_v2/regrade_console.txt
4d7f70d1944c18be5a958613cf96c554452591a060dfe9a2c368dedf88e1a904  analysis/gt_v2/sheet_console.txt
71ce8a8c84adfb45c729c331883e1fec847722bc285ab141586919420248db41  analysis/gt_v2/gt_questions.json
e31d3a57e46a4a978ce5e34480236e1d9baa93281add87244386952bbd38e8d8  analysis/gt_v2/gt_results.json
cd3af08fba9f01dc42e7eef09961a5d127271301be81febb4d7eee8fa9f84b45  analysis/gt_v2/gt_results_no_manual.json
a94fad1d2edfdb81c43393a48aaa56a647702f342b29b8f51711e303ab2855db  analysis/gt_v2/manual_sheet_key.json
72e0d5daec759f3f5f40cc18c3119170d7c7517f574b3b5b12d0abdbb27d1e74  analysis/gt_v2/manual_sheet.csv
540a2e714615dbac76a42fe9146e762746a5d88a6f30412082e1cb5a0bf2caea  analysis/gt_v2/manual_sheet_graded.csv
72e0d5daec759f3f5f40cc18c3119170d7c7517f574b3b5b12d0abdbb27d1e74  analysis/gt_v2/manual_sheet_gradedBAK.csv
46fd000cee652251f2cad6621e1ba4b408fd9b842573aa4f2b5c655717b45001  analysis/gt_v2/strict.json.gz
```

**Zero-improvement control and signal audit, read out (2026-11-25, CPU only, exploratory).** The zero-improvement control is the "null" setting of the frozen-pool replay already written in `runs/tier1/replay.csv` (SHA-256 `f8273192d6ca30fda7eafb979edd3196eea4c7ad34b2055dbd9a44c75b063101`; `tier1_analyze.py` SHA-256 `270f984bf485564d5fd0cd772ab9153502876620916f0c07fb9a86808598e4b0`). The frozen `signal_audit.py` (SHA-256 `ea06f6c2771ee1d2c660e04ef263edf5d61ed7cf5ad09bf926209ef7e8cb49ab`) was run on all 69 runs; 0 of 69 console files report an error; the outputs were sent as an archive with SHA-256 `27b5a1a2fdb55de87094f4315a689f6c95a4eceeba14920220cea51d989e29ef`. They were pooled by condition with `signal_audit_pool.py` (SHA-256 `4d10b379840825fd010c12caab9b0fa5ea95ecc9c4f734dd9aaef9f6e0ff7c42`, written after unblinding; output SHA-256 `5e8483452d3af1b949d9bd43be9de9a9e57dc165c5bd79a45c7d4e12d2325d82`). Results are in the results document, section "Zero-improvement control and signal audit".

**Analysis backup (2026-11-25).** `analysis_2026-11-25.tar.gz` (545 MB): the `analysis` folder without the rebuilt database copies, all `.py` files, the `agent_rsi` package, `runs/pc2`, `runs/probe`, `runs/tier1/replay.csv` and `runs/final/plan.json`. SHA-256 `72fa82718ca1bbf754175c01b12e807712dff777b98805ade5366521629f5909`.

## 已知局限与试跑数据

试跑与校准的数据只用来确定上述参数，一律不进入正式分析；论文中引用试跑结果时注明“试跑”。已知局限在冻结时写明，结果出来后不再追加对结果有利的解释。

| 局限 | 影响 | 处理 |
| --- | --- | --- |
| 执行判分不等于语义正确 | α、β 与收益只在执行准确率意义下成立；同一判分贯穿开发集、O、V、T | 三项敏感性分析；结论限定为执行准确率 |
| 执行者只用秩 16 的 LoRA | 训练效应可能低于全参数微调 | 结论限定为秩 16 的 LoRA；报告两个种子的秩检查 |
| 执行者训练效应在种子间波动大 | 2×2 的检验力有限（按两个种子粗估，配对并经 Holm 校正后约 0.5） | 按种子配对；报告效应量与区间，不以未显著代替“无效应” |
| 提案者历史窗口约一轮 | 跨轮上下文学习受限；命题 L 中可见信息更少 | 写入开题报告 4.10 节 |
| HP7 只有三档验证器 | 条件层面只剩 1 个自由度 | 按预注册检验；未达门槛时如实报告 |
| 冻结池回放的假定 | 假定候选分布不受验证器影响，且每轮独立 | 由第三级闭环抽查 |
| 试跑提示的方向 | 第一级与 U-step 试跑都显示瓶颈在生成，提案者训练与反馈带来的改进可能很小 | 不据此修改假设；正式结果按预注册如实报告 |

**Exploratory analysis E5, post hoc (entered 2026-12-01, before it was run): proposer-training exposure and per-seed table.** Written after all registered results were known, in response to a pre-submission review that asked whether the negligible proposer-training effect (HP4) means "trained without effect" or "hardly trained". The script `exposure_audit.py` (SHA-256 `af360f0a8fe6a23e03ee54fd8adda5f4a877b90d0759f45f2bfa660a132ee009`) is read-only and needs no GPU. It reads `run_manifest.json`, `checkpoints.csv`, `block_eval.csv` and `rounds.csv` of every formal run, and the final-test units through the frozen `primary_analyze.Final`. It reports, per run, the number of proposer DPO updates actually applied (of three block boundaries) with the cumulative preference pairs at each boundary and the DPO losses; the executor updates and checkpoint replacements; the harness acceptances; the learning cost; and the T greedy pass@1, with a per-seed table for seeds 1–8 (M, F-closed, M-E, S0). It checks itself against the archived outputs (HP2 per-seed differences, HP4 cell means, per-condition mean pass@1 and learning cost) and exits with an error on any mismatch. The results are descriptive, enter no test family and change no registered decision.

**E5 result (run 2026-12-01).** `exposure_audit.py` with the SHA-256 above; all self-checks passed. Proposer DPO was applied at 27 of 30 block boundaries in M and at 27 of 30 in M-noE (no run without an update; the three skipped boundaries had fewer than 15 pairs), on 7 to 97 cumulative preference pairs; median at the last boundary 55 (M) and 61 (M-noE). Accepted harness changes in 400 rounds: M 7, M-noE 7, M-noP 9, M-h 5; M-judge 178 of 200 rounds; F-closed 248 of 320 rounds. Over seeds 1–8, M − S0 = +3.78 pp and F-closed − S0 = −3.76 pp, which give the registered M − F-closed = +7.55 pp; M − M-E = −0.30 pp. Output files: `analysis/exposure/`, committed to the public repository in commit 7edce14 on 2026-12-01, with SHA-256 console.txt c7d24085e619ade3dc3bfb0047ccc3ca69a4149316a4a61769b6947b07f9bb5e, per\_run.csv c47140e1b928ebba8e2d29a444e5376f7b87c195b960fdc197cb3c63abc0beb6, exposure\_audit.json 028d25baf9710292cc376be9c62a38a3fb59b72b9dfdbe3c1dcd6647110eda6f.

**Correction to the analysis backup record of 2026-11-25 (entered 2026-12-02).** Before publishing the dataset record, the author scanned the three archives for credentials and listed the database files in `analysis_2026-11-25.tar.gz`. The listing shows that the backup record above overstates one exclusion: the archive contains the 33 database copies that the first ground-truth attempt built on 2026-11-16 (`analysis/gt_attempt1_slow_cpu/dbs/`: the 11 databases of T, three copies each, `__s0`, `__s1` and `__s2`, which keep about 50%, 70% and 90% of the rows of each table with row IDs; 2.30 GB uncompressed). It contains no database copies from `analysis/gt/` or `analysis/gt_v2/`. The archive and its SHA-256 are unchanged. The copies derive from BIRD and fall under the CC BY-SA 4.0 licence of the dataset record. The scan found no credentials: all 369 matches of the `sk-` pattern lie in the three `codebase_community` copies, and the inspected examples are Stack Exchange URL text such as "how-to-ask-a-"; the 428 gzip files nested in `results_2026-11-13.tar.gz` gave no match.

**Exploratory analysis E6, post hoc (entered 2026-12-02, before it was run): greedy T pass@1 under the comparison rule of the official BIRD evaluation script.** Written after all registered results were known, in response to a pre-submission review that found the registered grader stricter than the official BIRD script. The registered grader (`agent_rsi/common.py`, `result_hash`) compares the predicted and the gold result as sets of rows in their text representation `repr(tuple(row))`, so values that differ only in type, such as 1 and 1.0, count as different. The official script (`evaluation.py`, `execute_sql`) compares `set(predicted_rows) == set(gold_rows)` and counts such values as equal. Every answer that the registered rule accepts, the official rule accepts, so the re-grade can only turn wrong answers into correct ones.

The script `bird_regrade.py` (SHA-256 `d135b6b0affb7352ca4d07c72a18d617af9a491fa30e3efc2a412820e10c579f`) is read-only, needs no GPU and writes only under `--out`, which it refuses to place inside the runs, splits or BIRD folders. It checks the SHA-256 of the frozen files it imports (`primary_analyze.py` c53af4fc…a588a, `gt_sensitivity.py` version 2 5e8eca62…b84518, `agent_rsi/common.py` 974091ca…5f4f, `agent_rsi/sqlexec.py` 1f6240f7…9d52) and stops on any difference. It executes every gold query of T with the registered 300 s limit, and re-executes the archived greedy SQL of S0 and of the final configurations of the 66 runs of M, M-noP, M-noE, M-h, M-E, F-closed, M-judge and M-m50 with the registered 30 s limit (one solo re-run after a time-out), through the connections of the registered `SQLRunner`.

- **Self-check.** The registered grade recomputed from the re-executed result must equal the archived grade, except where the re-executed result differs from the archived one or timed out. Any other difference stops the script before it computes any test.
- **Official-rule grade.** An archived correct answer stays correct, and the script counts any such answer that the official rule rejects (expected 0). An archived wrong answer becomes correct only if the official rule accepts it, its re-executed result equals the archived result and the gold result is unchanged since `gold_index.jsonl`; other answers that the official rule accepts keep their archived grade and are counted as not re-gradable.
- **Analysis.** Under the archived and the official-rule grades, the script reports pass@1 by condition, the number of changed grades by condition and their kind, and recomputes with the frozen Student-t functions HP2 (M − F-closed, seeds 1–8), HP4 (seeds 1–10, omnibus and the TOST of the proposer effect at ±1 pp), M − M-E (seeds 1–8) and M − S0 (seeds 1–10).
- **Decision rule.** HP2 and HP4 keep their decisions under the official comparison rule if their tests pass at the Holm thresholds they faced in the primary analysis (0.05/8 and 0.05/7). E6 enters no test family and changes no registered decision. The manuscript reports E6 as a sensitivity analysis and will not be submitted before its results exist.
- **Command.** `python bird_regrade.py --out analysis/e6_bird_rule 2>&1 | tee analysis/e6_bird_rule_console.txt`

**E6 result (run 2026-12-03).** `bird_regrade.py` with the SHA-256 above, committed together with the E6 entry in d8e167c before the first run. Run 1 re-executed every answer and passed the self-check, then stopped with `ModuleNotFoundError: No module named 'scipy'` when the frozen `primary_analyze.t_greater` imported scipy; it computed no test. We installed scipy in the same conda environment with conda (Python 3.12.3, scipy 1.18.1, numpy 2.5.4), moved the outputs of run 1 to `analysis/e6_bird_rule_run1/`, and ran the unchanged script again with the same command. The decompressed grade files of the two runs are identical.

- **Gold.** 1,526 of 1,534 gold results equal `gold_index.jsonl`; the 8 that differ are the date-dependent queries found by the ground-truth sensitivity check (version 2).
- **Self-check.** 102,774 of 102,778 archived grades reproduced; 4 differences explained (the re-executed result differs from the archived one: dev1106_384 in M-E seed 6 and M-judge seed 5, dev1106_879 in F-closed seeds 3 and 8; they keep their archived grade, wrong); 0 unexplained; 0 registered-correct answers that the official rule rejects.
- **Changed grades.** 76 of 102,778, all from wrong to correct and all from an integer-valued float compared with an integer (for example 0.0 with 0), on 4 questions; dev1106_402 changed in all 67 units. By condition, summed over runs: S0 1, M 11, M-noP 10, M-noE 10, M-h 10, M-E 11, F-closed 10, M-judge 8, M-m50 5. Pass@1 rose by 0.07 to 0.10 pp per condition (S0 44.00% to 44.07%, M 47.67% to 47.74%, F-closed 40.24% to 40.32%).
- **Tests under the official-rule grades.** HP2 +7.54 pp [5.04, 10.04], p = 0.00019. HP4: executor +3.99 pp [2.44, 5.55], proposer −0.26 pp (90% interval −0.77 to +0.26), interaction −0.79 pp [−1.79, 0.21], omnibus p = 0.00076. M − M-E −0.32 pp; M − S0 +3.68 pp. Under the archived grades the script reproduced the registered values (HP2 +7.55 pp [5.06, 10.04], p = 0.00018; HP4 omnibus p = 0.00076; M − M-E −0.30 pp; M − S0 +3.67 pp). HP2 and HP4 keep their decisions at 0.05/8 and 0.05/7, and the proposer effect stays within ±1 pp.
- **Output files.** Committed to the public repository in 0584641 on 2026-12-03:

```
bef84b8fb2f4c23c9e254de699fc9634ed8cad55365d7cfc64a02725c2d72cab  analysis/e6_bird_rule/e6_results.json
b8cdb3aa89dd5f3974ee7c7ff5dc147664ba0676bb2aaaa2edf56c265a4a9507  analysis/e6_bird_rule/e6_grades.json.gz
e96abfb4cddef4f0a9f3c6a735bbd935a2bae9f974bff34f1bb441894d53ff3c  analysis/e6_bird_rule/e6_selfcheck.json
a588ea427224588cca3cd2008a6094736b5fcb9adf66907f2842c267a7611b0f  analysis/e6_bird_rule_console.txt
38d51a8b40df6d739f9542a7ac4a3d7f27524e3f4ee18403ea2e0967db74bf4a  analysis/e6_bird_rule_run1/console.txt
417d836e344cfcb2ad327a6063af98651e0d9f006d01c206795769684c660137  analysis/e6_bird_rule_run1/e6_grades.json.gz
e96abfb4cddef4f0a9f3c6a735bbd935a2bae9f974bff34f1bb441894d53ff3c  analysis/e6_bird_rule_run1/e6_selfcheck.json
```


**Clarification of the E5 result entry (added 2026-12-03).** In the E5 result entry, "on 7 to 97 cumulative preference pairs" gives the range over all 60 block boundaries of M and M-noE, including the three skipped first boundaries in each condition, which had 7, 11 and 11 pairs (fewer than the 15 required). The DPO updates that were applied used 21 to 87 cumulative pairs in M and 20 to 97 in M-noE. Both ranges come from `analysis/exposure/per_run.csv` (SHA-256 `c47140e1b928ebba8e2d29a444e5376f7b87c195b960fdc197cb3c63abc0beb6`), which is unchanged; this note corrects only the wording of the entry. The manuscript reports the applied ranges.

**Archive completeness check (2026-12-03).** Before releasing the rented GPU instance, we listed the files on it that were written after the archive snapshots. Three result files in `runs/`, which `.gitignore` excludes, were written on 2026-11-15, after `results_2026-11-13.tar.gz` was packed, and were not in `analysis_2026-11-25.tar.gz`. We committed them unchanged at their original paths in 74239cb:

```
c967d5c97b206f358b4e38184941e96082a52d3ecf1d527a70fa4920c7b84791  runs/pc/pc_results.json
38bde8c1a1a6a9c9cf881a3226e28c30d30c85baf74ff691338d8863c0f358aa  runs/rolling/hs8_results.json
9a7f024feb74a29cbacf84fc08511779f16ea3237b9cd4ad433a3c86ea0c551c  runs/ustep_extra/extra_results.json
```

The three files in `runs/pc2/` written after 2026-11-13 are in `analysis_2026-11-25.tar.gz`. The 33 database copies of the ground-truth sensitivity check (version 2, `analysis/gt_v2/dbs/`, 2.2 GB) are not archived: `gt_sensitivity.py` rebuilds them from BIRD, keeping each row by a fixed hash of (seed 20261116, copy, table, rowid), and `analysis/gt_v2/gt_questions.json` records the number of rows kept in every table. The outputs of the check, including `analysis/gt_v2/strict.json.gz`, are archived. No code and no registered result changed.
