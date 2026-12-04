# 来源笔记：Step 1 负载画像

## S001 / S003 / S005：较新的 3D DRAM 系统工作簿

### 能支持什么

- 逻辑单副本下的 Decode stage 负载：Attention、MoE、Dense/LM。
- 权重池与实际每步权重读取的区分。
- KV/Indexer/KDA 驻留与单步读取/写入的区分。
- BS 对激活专家、路由 token 对、缓存读写的影响。
- 部分算子可选显式临时量（索引分数、TopK）上下界。

### 不能支持什么

- 不能把默认 D/L 芯片、DP/TP/CP/EP 或整柜吞吐当成模型固有限制。
- 不能用 HBM 权重/KV 读取替代网络流量。
- 不能将 FP4 研究场景写成官方发布精度。
- 不能由“每层通信 μs”反推出唯一通信字节数。

### 采用方式

作为统一模型参数账本的主参考，并与 S002/S004/S006 的逐算子公式交叉核对。系统/芯片配置留到后续，不作为本轮 stage 负载的约束。

## S002 / S004 / S006 / S007：模型 Roofline 工作簿

### 能支持什么

- 模型几何、矩阵形状、算子级 FLOPs 与缓存读取推导。
- MoE 均匀独立路由下的独立专家激活估算。
- GLM IndexShare、DeepSeek CSA/HCA、Kimi KDA+DSA 等结构差异。
- K3 与 K3.1 的稠密 MLA→DSA 结构对照。

### 主要差异与处理

| 项目 | 发现 | 处理 |
|---|---|---|
| GLM | 78层、MLA+21独立Indexer、75个MoE层；5.2/5.3几何一致 | 共用一套几何，不制造5.2/5.3负载差 |
| DeepSeek | 61层CSA/HCA；384选6；无Dense FFN；FP4专家为研究假设，官方配置写FP8 | 用V4 Pro代理并标精度情景；下一代Pro不虚构 |
| Kimi | 93层=69 KDA+24 DSA；92层LatentMoE | K3.1为主，K3仅反事实对照 |
| Kimi首层Dense FFN | S006写27648，S005/官方配置为33792 | 采用33792并在校验中披露，不以旧表隐藏差异 |
| 中间激活 | 原Roofline表有的未计，新系统表有显式索引临时量开关 | 主口径不计普通融合激活；索引临时量单列敏感性 |
| 通信 | Roofline表提供每层μs；系统表提供具体并行场景消息量 | 本轮不把μs当网络字节；保留后续系统映射输入 |

## S009–S013：官方模型配置与模型卡（访问日期 2026-12-02）

- [GLM-5.3 config](https://huggingface.co/zai-org/GLM-5.3/raw/main/config.json)：78层、H=6144、64头、MLA/DSA、TopK=2048、256选8，与S003/S004核心几何一致；发布配置有FP8量化信息。
- [GLM-5.2 config](https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json)：核心几何与GLM-5.3一致，支持用户关于“结构未变”的判断。
- [Kimi-K3.1-Pro config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/main/config.json)：93层、69 KDA+24 DSA、H=7168、896选16、latent=3584、TopK=2048；首层Dense FFN=33792。
- [Kimi-K3.1-Pro Model Card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/main/README.md)：2.8T/104B、MXFP4权重/MXFP8激活，并明确K3.1以Gated DSA替代K3的全量Gated MLA。
- [DeepSeek-V4-Pro config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base/raw/main/config.json)：61层、30 CSA+31 HCA、H=7168、128头、384选6、expert_dtype=fp8。

### 证据边界

官方配置可支撑模型几何与公开量化配置，但**不能自动证明**：KV部署精度、特定kernel融合程度、HBM实测流量、路由独立性、物理网络字节数或未来模型参数。上述内容须单列为工作簿假设、独立复算或情景估算。
