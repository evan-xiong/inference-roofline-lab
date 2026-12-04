# 新模型输入与原始资料使用指南

## 当前启动脚本

- `start-app.cmd`：只在本机启动，打开 `http://localhost:8501`。
- `start-shared.cmd`：在可信内网共享当前网页；不需要同事安装 Python。
- `bootstrap-environment.cmd`：首次安装或环境损坏时创建 `.venv`、安装依赖并运行测试。

修改 YAML 或源码后，通常刷新网页即可；模型配置读取发生在应用启动/重载时，若新模型未出现，重启启动脚本。

## 目前支持的模型输入方式

### 方式 A：最小 YAML 配置（推荐新模型使用）

不需要先做 Roofline 表，也不需要 AI 预处理。

复制：

```text
examples/model-template.yaml
```

到：

```text
configs/models/<你的模型key>.yaml
```

修改几何、Attention 类型和精度后重启网页。每个 YAML 对应一个模型；`model.key` 必须唯一，只用字母、数字、下划线或短横线。

程序启动时读取 `configs/models/*.yaml` 和 `*.yml`，自动加入网页的模型列表。错误配置会在侧栏显示，不会静默作为有效模型。

**示例配置 `examples/config-to-yaml-example.yaml` 是合成参数，不是厂商模型。**

### 方式 B：原始官方 config.json

直接把官方 `config.json` 作为原始证据保存，不要求先改写。

推荐的目录：

```text
inputs/<family>/config.json
```

官方字段通常可以映射到 YAML：

| 原始字段 | YAML 位置 |
|---|---|
| `hidden_size` | `geometry.hidden_size` |
| `num_hidden_layers` | `geometry.num_layers` |
| `num_attention_heads` | `geometry.attention_heads` |
| `num_key_value_heads` | `attention.kv_heads` |
| `vocab_size` | `geometry.vocab_size` |
| `first_k_dense_replace` | `moe.num_dense_layers` |
| `intermediate_size` | `moe.dense_intermediate` |
| `n_routed_experts` / `num_experts` | `moe.expert_count` |
| `num_experts_per_tok` / `num_experts_per_token` | `moe.experts_per_token` |
| `n_shared_experts` / `num_shared_experts` | `moe.shared_experts` |
| `moe_intermediate_size` | `moe.expert_intermediate` |
| `routed_expert_hidden_size` / `moe_latent_size` | `moe.expert_hidden` |
| `q_lora_rank` | `optional.q_lora_rank` |
| `kv_lora_rank` | `optional.kv_lora_rank` |
| `qk_nope_head_dim` | `optional.qk_nope_dim` |
| `qk_rope_head_dim` | `optional.qk_rope_dim` |
| `v_head_dim` | `optional.value_dim` |
| `index_topk` | `optional.index_topk` |
| `index_n_heads` / `index_num_heads` | `optional.indexer_heads` |
| `index_head_dim` | `optional.indexer_dim` |

**注意：各家 config 的键名不完全一致。** 不要盲猜字段；应保留原始 config，并在 YAML 的 `official_config` 或 `source_ids` 中注明来源。

`configs/models/` 目前只自动读取 YAML。原始 JSON 是证据和映射输入，不会忽略 YAML 模板直接成为完整研究配置；缺少的结构/精度假设仍需人工确认。

### 方式 C：原始 Excel 参数表

不要求先有 AI 生成的 Roofline 结果表。只要 Excel 能清楚表达下列参数，就可以映射成 YAML：

| 分类 | 字段 |
|---|---|
| 模型标识 | 模型名、版本、来源、日期 |
| 几何 | 层数、隐藏维、头数、词表 |
| Attention | 类型、KV头数/低秩维、head dim、稀疏规则 |
| MoE | MoE层数、Dense层数、专家总数、TopK、共享专家、专家中间维、专家输入维 |
| 缓存 | KV/Indexer/KDA元素数、格式、压缩比、窗口 |
| 精度 | 权重、KV、Router、LM Head、Norm等存储字节 |

原始 Excel 继续作为证据/对拍材料保存，不改原件。后续映射为 YAML 时，应记录“哪个单元格/字段对应哪个参数”。

## 当前支持的 Attention 公式

| `attention.kind` | 适用范围 |
|---|---|
| `gqa` | 标准MHA/GQA：Q/K/V/O投影、K/V缓存、全长注意力 |
| `mla_dsa` | GLM类MLA + IndexShare DSA |
| `csa_hca` | DeepSeek类CSA c4a + HCA c128a |
| `kda_dsa` | Kimi类KDA + Gated DSA |
| `kda_dense` | Kimi K3类KDA + 稠密Gated MLA |

如果新模型不是这些结构，应先补充独立的 stage 公式和验证，不要选择最相似的现有类型硬套。

## 精度怎么填

YAML 的 `precision` 描述的是**存储字节数**，不是宣称芯片一定支持该精度计算。

常用值：

- FP8 / INT8：1.0；
- BF16 / FP16：2.0；
- FP32：4.0；
- FP4裸权重：0.5；
- 带block scale的FP4示例：0.53125；
- Indexer是否带scale应单独核对，不能简单套权重字节。

YAML 提供的自定义精度会成为该模型“原生 W4/KV8”研究场景；统一 W8/KV8 和 BF16 仍用于结构比较。

## 不需要提供的内容

使用 YAML 时，不需要提前填写：

- FLOPs；
- AI；
- 每步GB；
- Roofline图；
- TPS或TPOT；
- 真实网络带宽；
- AI分析后的汇总表。

程序会根据结构参数计算Decode stage负载。真实部署格式、实际融合/片上驻留、路由直方图、物理网络流量仍需单独证据，不能从config或Roofline估算中冒称。

## 旧 AI 分析 Excel 和原始资料的角色

- AI分析过的 Excel：可继续作为公式、权重账本和对拍参考，不是新模型的必要入口。
- 原始 config / 原始参数表：作为首选证据和YAML映射来源。
- 人工假设：显式写入YAML/notes，包括精度、稀疏规则、缓存格式、融合下界、路由去重。
- 未来原始资料未完整时：可以先用“假设/待确认”标识，不强行自动补全为厂商事实。

## 修改与验证

```bat
set TEMP=%CD%\build\temp
set TMP=%TEMP%
.venv\Scripts\python.exe -m compileall -q src tests scripts
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前共27项回归测试通过，覆盖YAML加载、错误检查、GQA计算、原有工作簿锚点和网页交互。

## 当前边界

- 网页暂不支持直接上传任意Excel/JSON并自动识别全部模型结构；推荐“原始证据 + 简洁YAML”。
- `gqa` 是最小通用公式路径，不替代新稀疏Attention/线性Attention结构的独立推导。
- 自定义模型会进入图表；原始Excel、configs/models中的实际研究配置默认不随Git上传。可公开的模板/合成示例放`examples/`。
