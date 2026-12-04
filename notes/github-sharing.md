# GitHub 分享方式与提交边界

## 先区分两件事

**GitHub 仓库页面**不是 Streamlit 应用本身。把代码提交到 GitHub 后，别人可以看源码、文档、CSV 和静态图，但不能直接拖动 Streamlit 的滑块。

如果希望别人直接在网上拖拉看动态图，需要另外部署 Streamlit 服务；如果允许下载到本地运行，则只需提交可运行的源码和配置。

## 方式 A：下载到本地运行（建议先做）

### 应提交

- `src/`：网页、计算内核、模型配置与图表代码。
- `tests/`：回归测试。
- `examples/`：模型 YAML 模板、合成示例和可公开的轻量基准数据。
- `requirements.txt`、`requirements.lock`：依赖约束。
- `bootstrap-environment.cmd`：首次安装/恢复环境。
- `start-app.cmd`：本地启动。
- `start-shared.cmd`：可信内网共享启动。
- `README.md`、`VERSION.md`、`CHANGELOG.md`。
- `outline.yaml`、`sources.csv`、`notes/` 中可分享的方法与来源说明。
- `.gitignore`、`.gitattributes`、`.github/workflows/`（如使用 CI）。

### 不提交

- `.venv/`、Python 缓存和本机环境。
- `build/`、`out/`、临时结果和大规模扫描结果。
- `snapshots/`：本机回退快照，不是正式源码。
- 原始 Excel 和未确认可公开的模型资料。
- `configs/` 中真实芯片/模型配置（默认被忽略）。
- `notes/environment.md`：本机权限与路径诊断。
- 凭据、Token、密码、代理配置和内部敏感路径。

### 同事如何运行

同事安装 Python 3.12 后，在项目目录执行：

```text
bootstrap-environment.cmd
start-app.cmd
```

浏览器打开 `http://localhost:8501`。不需要复制你的 `.venv`，也不需要原始 Excel；当前网页使用已整理在源码中的模型配置和来源链接。

## 方式 B：网上直接拖拉看图

仅有 GitHub 仓库还不够，需要部署应用：

- 内部服务器：长期在线、配置认证和访问控制，适合公司共享。
- 云托管平台：适合公开演示，但需要单独配置运行环境和访问权限。
- 个人电脑临时共享：运行 `start-shared.cmd`，同事通过内网 IP 访问；窗口关闭或电脑休眠后服务停止。

对于你的研究代码，建议先做 Private 仓库 + 本地运行。等确实需要公开演示时，再部署到 Streamlit Community Cloud 或内部服务器。

## 版本与回退

- 正式 Git 标签：`step1-v0.1`。
- 本机非 Git 快照：`snapshots/step1-v0.1/`，不要上传整个快照目录。
- 原始工作簿保持只读，不需要随代码上传。
