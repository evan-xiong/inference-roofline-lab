# Step 1 负载画像版本

## 当前版本：`step1-v0.2`

这是模型负载画像研究原型的第二个基准版，在 `step1-v0.1` 之上完善了按技术路线组织的参数化演进分析。

### 本版主要变化

- Attention 按稀疏、线性/递归、压缩历史、跨层信息流组织，并按当前模型动态过滤实际采用的技术。
- MoE 按路由、共享专家、LatentMoE、专家粒度、精度和路由分布组织。
- 连续扫描参数随 Attention/MoE 观察范围和当前模型动态更新。
- 区分 GLM IndexShare、Kimi DSA 索引计算层、DeepSeek CSA 压缩索引层。
- 增加 Kimi KDA 专属敏感性：层数、状态头维、状态精度、计算/读写/驻留。
- 增加 Kimi LatentMoE 潜空间上下投影与专家内部矩阵说明。
- MoE 参数输入明确为“情景值”，并按模型独立保存，紧跟显示基准→情景及指标变化率。
- “架构演进”页仅保留 DeepSeek CED 与 GLM Loop Transformer，移除 Kimi AttentionRes。

### 验证状态

- 43 项回归测试通过。
- 源代码编译通过。
- 发布预检查通过。
- 原始工作簿保持只读，未上传原始 Excel。

## 历史基准：`step1-v0.1`

第一版包含三家模型 Decode stage 级负载分析、BS/上下文/精度联动、曲线/热力图、基础参数化演进、GitHub 首页截图和本地快照机制。

## 后续版本建议

- `step1-v0.3`：新的结构模型、计算口径或分析能力扩展。
- `step1-v0.2.1`：仅修正文案、布局或小错误，不改变计算口径。
- `step2-v0.1`：形成 SLA、系统能力和 Rack/芯片映射的第一版。

## 版本与回退

```bat
git checkout step1-v0.2
```

查看后续开发分支：

```bat
git checkout master
```

正式远程分支为 `main`；本地开发分支当前为 `master`，推送时映射为 `master:main`。

### 本机非 Git 快照

原有本地基准快照位于：

```text
snapshots/step1-v0.1/
```

创建新的本地快照：

```bat
.venv\Scripts\python.exe scripts\snapshot.py create step1-v0.2
```

恢复快照前脚本会自动创建带时间戳的安全快照。原始输入、真实配置、虚拟环境和临时结果不被覆盖或删除。
