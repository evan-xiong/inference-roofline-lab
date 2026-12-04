# Step 1 负载画像基准版

**建议版本标签：`step1-v0.1`**

## 版本含义

这是模型负载画像研究原型的第一个基准版，后续所有结构演进、SLA、系统映射和芯片规格工作都应能与此版本对比。

## 本版包含

- GLM、Kimi K3.1 Pro、DeepSeek V4 Pro、Kimi K3 的 Decode stage 级负载分析。
- BS、上下文和精度场景联动。
- Attention / MoE / Dense-LM 的计算量、权重/KV/状态访问、AI、驻留与路由分析。
- 合并大算子组与细分 stage 两级表格。
- 多模型曲线、BS×上下文热力图、独立色标和 AI 指标。
- Attention/MoE 参数化演进 what-if。
- 独立的架构演进页签：CED、Loop Transformer、AttentionRes 的后续建模入口。
- 原始模型 YAML 输入模板及 GQA 通用计算路径。

## 验证状态

- 41 项回归测试通过。
- 源代码编译通过。
- 发布预检查通过。
- Streamlit 健康检查返回 HTTP 200。
- 原始工作簿保持只读，未上传原始 Excel。

## 后续版本建议

- `step1-v0.2`：结构/界面或参数化演进功能的显著扩展。
- `step1-v0.1.1`：仅修正文案、布局或错误，不改变计算口径。
- `step2-v0.1`：形成 SLA、系统能力和 Rack/芯片映射的第一版。
- 若计算口径、模型基准或阶段定义发生破坏性变化，优先升高次版本号，不覆盖旧版本。

## Git Tag 使用方式（安装 Git 后）

在本项目根目录执行：

```bat
git init
git add .
git commit -m "Step 1 workload characterization baseline"
git tag -a step1-v0.1 -m "Step 1 workload characterization baseline"
```

推送私有远程仓库后再执行：

```bat
git push origin main
git push origin step1-v0.1
```

回退查看：

```bat
git checkout step1-v0.1
```

恢复到后续开发：

```bat
git checkout main
```

**不要将 `git checkout step1-v0.1` 误当作删除后续版本的操作；它只是查看基准版。**

## 本机非 Git 快照

当前已创建本地基准快照：

```text
snapshots/step1-v0.1/
```

包含49个源码/文档文件，不含 `.venv/`、原始Excel、真实配置、缓存和临时结果。恢复快照在隔离目录中完成依赖检查及全部41项测试。

### 创建新的本地快照

```bat
.venv\Scripts\python.exe scripts\snapshot.py create step1-v0.2
```

### 查看快照

```bat
.venv\Scripts\python.exe scripts\snapshot.py list
```

### 恢复基准版

```bat
.venv\Scripts\python.exe scripts\snapshot.py restore step1-v0.1
```

恢复前脚本会自动创建 `before-restore-<时间>` 安全快照，避免当前未保存的源码修改丢失。原始输入、真实配置和虚拟环境不被覆盖或删除。

### 重要边界

- 快照是本地源码备份，不是 Git 提交，也不替代 GitHub 的版本管理。
- `snapshots/` 默认被 Git 忽略，不应把整个历史快照目录上传为研究源码。
- 恢复后如需运行，仍使用 `start-app.cmd`；若环境损坏，先运行 `bootstrap-environment.cmd`。
- 建议关键阶段保留 `step1-v0.1`、`step1-v0.2` 等快照，不覆盖旧版本。
