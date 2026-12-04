# Inference Roofline Lab

低时延推理芯片规格设计研究原型：从模型 stage 级 Roofline 负载出发，逐步关联 SLA、系统能力与芯片算力、内存带宽、容量和通信约束。

> **当前状态：Step 1 负载画像 v0.2（基准 Tag：`step1-v0.2`）。** 已实现 GLM、Kimi、DeepSeek 的 Decode stage 计算、权重/KV/状态访问与容量分析，支持 BS、上下文和精度场景动态变化，并提供按技术路线组织的参数化演进分析。结果为工作簿/官方配置驱动的复算与估算，不是实测 HBM 流量、物理网络流量或芯片性能预测。
>
> 版本说明与回退方式见 [VERSION.md](VERSION.md)。

## 页面预览

![Step 1 模型负载画像总览](docs/images/step1-dashboard.png)

上图是 **Step 1 模型负载画像总览**，展示 GLM、Kimi K3.1 Pro、DeepSeek V4 Pro 在 Decode、BS=1、128K 上下文下的计算量、总访存量、权重读取、驻留和阶段分解。

- 左侧可选择模型、精度和 BS/上下文；其他页签提供 Attention、MoE、容量/数据交换、参数化演进和架构演进分析。
- 图中数值是工作簿与公开模型配置驱动的复算/估算，**不是实测 HBM 流量或芯片性能预测**。
- 本截图来自独立源码副本启动后的实际页面，不代表 GitHub 页面本身可以直接拖动滑块。

## 当前网页

- **总览**：各模型/Stage 的 GFLOPs、权重读取、缓存访问、AI、驻留、GEMM 激活参数和完整权重池。
- **Attention**：上下文曲线、BS×上下文热力图、MLA/DSA/CSA/HCA/KDA 分解。
- **MoE**：独立专家激活、路由专家权重去重、路由扇出与 BS 关系。
- **容量与数据交换**：缓存/状态容量与逻辑路由/共享输入；紧耦合系统视角下不伪造物理网络字节。
- **演进情景**：K3 稠密 MLA→K3.1 DSA、TopK、索引层和精度敏感性。
- **口径与验证**：模型版本、公式边界、工作簿差异与来源。

默认 BS=1、S=128K。原生 W4 场景中，GLM/Kimi 为矩阵 FP4 + KV/Indexer FP8；DeepSeek 为 Attention/共享 FP8 + 路由专家/Indexer FP4。另提供统一 W8/KV8 结构对照与 BF16 敏感性。

## 技术路线

- **Python**：计算内核、参数扫描、回归测试；后续作为唯一公式来源。
- **Streamlit + Plotly**：本地交互网页与动态图表。
- **Excel**：原始模型导入、独立对拍与后续审计/导出。
- **Windows 独立虚拟环境**：运行不需要 WSL，不需要修改 PowerShell 执行策略。

## GitHub 与数据边界

**建议先使用 Private 仓库。** 代码和原始模型资料分开管理，原始表格、真实芯片配置和生成结果默认被 `.gitignore` 排除。模型几何及官方来源链接保留在 `src/model_catalog.py`，网页运行不要求上传原始 Excel。

| 内容 | 默认提交 | 说明 |
|---|---|---|
| `src/`、`tests/`、启动与安装脚本 | 是 | 通用代码，不含个人绝对路径 |
| `requirements.txt`、`requirements.lock` | 是 | 可复现依赖约束 |
| `examples/` | 后续可选 | 仅合成或确认可公开的脱敏示例 |
| `inputs/` 中的 Excel/CSV | **否** | 原始模型资料，来源和授权需单独确认 |
| `configs/` 中的真实模型/芯片配置 | **否** | 可能包含未公开规格 |
| `out/`、`build/`、`notes/environment.md` | **否** | 结果、缓存和本机诊断信息 |
| `.venv/`、`.env`、密钥与凭据 | **否** | 本机环境和敏感信息 |

`.gitignore` 不能删除已上传文件的历史副本；提交前仍必须查看 `git status --short --ignored` 和暂存差异。公开仓库前还需由所有者选择开源许可证，并确认所有模型资料、图表和引用的授权。

## 从 GitHub 克隆后的首次安装

### Windows

需要已安装的 Python **3.12**（可由 `py -3.12`、`python` 或自定义路径调用；不要求命令名是 `python3.12`）。在本项目目录双击：

```text
bootstrap-environment.cmd
```

脚本自动寻找 `py -3.12` 或 `python`，创建 `.venv/` 并安装 `requirements.txt` 中的兼容依赖，然后执行测试。也可在 CMD 中显式指定解释器：

```bat
set ROOFLINE_BOOTSTRAP_PYTHON=C:\path\to\python.exe
bootstrap-environment.cmd
```

不要求 Python 位于上面这个示例路径，不依赖 DSH 自带环境；示例不会被执行。只有首次安装、环境损坏或迁移机器时需要联网下载依赖，安装脚本不会覆盖已锁定的 `requirements.lock`。

日常启动无需联网，双击：

```text
start-app.cmd
```

然后访问 [http://localhost:8501](http://localhost:8501)。关闭启动窗口即可停止应用；默认仅监听本机 `localhost`，不是公开网站。

### 如何确认是“新下载目录”启动的网页？

`localhost:8501` 只表示本机端口，不能单凭 URL 判断是哪一个目录在服务。建议按下面顺序验证：

1. **先关闭所有旧的 `start-app.cmd` / `start-shared.cmd` 窗口**。访问 `http://localhost:8501` 应提示无法连接。
2. 在新的下载目录运行 `bootstrap-environment.cmd`，再运行该目录下的 `start-app.cmd`。启动窗口应显示 `Uvicorn server started on localhost:8501`。
3. 保持这个新窗口开启，再访问 `http://localhost:8501`。此时页面才是新目录启动的应用。
4. 若要进一步确认进程目录，可在新目录的命令行执行：
   ```bat
   .venv\Scripts\python.exe -c "import os, streamlit; print(os.getcwd()); print(streamlit.__file__)"
   ```
   输出应指向新下载目录，而不是原项目目录。
5. 使用完毕后关闭新启动窗口，避免下次又混淆服务来源。

**验证结论**：本项目已在不含原 `.venv` 的独立源码副本中完成依赖安装、全部 41 项测试和 Streamlit 启动，健康检查返回 HTTP 200；首页截图来自该独立副本。

### 标准 Python 环境（跨平台）

适用于自行使用终端的开发者：

```bash
python3.12 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.lock
python -m unittest discover -s tests -v
python -m streamlit run src/app.py --server.address localhost --server.port 8501
```

Windows `.cmd` 启动器不适用于 Linux/macOS；当前网页程序本身使用跨平台 Python。

## 当前验证

- Python 3.12、Streamlit 1.68、Plotly 7.2、NumPy、Pandas、openpyxl、XlsxWriter 和 PyYAML。
- `pip check` 无依赖冲突。
- 环境、Plotly 序列化与 Streamlit 页面渲染测试；不需要浏览器、模型文件或外部服务。
- Windows 启动脚本已实测，Streamlit `/healthz` 返回 HTTP 200。
- 已配置 GitHub Actions：推送后在 `windows-latest` / Python 3.12 上使用 `requirements.lock` 执行同一组测试；尚未实际上传或触发。
- 已在不含 `.venv` 的隔离源码副本中验证 Windows 安装脚本、依赖检查与全部测试；临时副本随后删除。

## 目录

```text
inference-roofline-lab/
├── brief.md                 # 项目目标、边界和待确认事项
├── inputs/                  # 本地原始表格，默认不入 Git
│   ├── glm/
│   ├── kimi/
│   └── deepseek/
├── configs/                 # 本地真实配置，默认不入 Git
├── examples/                # 可选的脱敏/合成示例（后续添加）
├── src/                     # 计算内核与网页应用
├── tests/                   # 可移植的回归与页面测试
├── scripts/                 # 发布前本地预检查
├── notes/                   # 假设与口径；本机诊断记录默认忽略
├── build/                   # 中间结果，默认不入 Git
├── out/                     # 版本化交付物，默认不入 Git
├── .github/workflows/       # 自动化测试
├── requirements.txt         # 依赖兼容范围
├── requirements.lock        # 本次验证的完整依赖版本
├── bootstrap-environment.cmd # Windows 首次安装/恢复环境
├── start-app.cmd            # Windows 日常启动
└── CONTRIBUTING.md          # 开发、提交与数据边界
```

## 放置原始表格

文件保留原名，放入对应目录：GLM → `inputs/glm/`、Kimi → `inputs/kimi/`、DeepSeek → `inputs/deepseek/`。

后续先记录来源、工作表结构、模型版本、参数口径和公式映射，再制作统一配置；不直接改写原始工作簿。一个模型先与 Excel 基准点对拍，再扩展扫描和芯片规格反推。

已收到三组原始工作簿：GLM（Roofline 与 3D DRAM）、Kimi（K3/K3.1 Pro 与 3D DRAM）、DeepSeek（V4 Pro 与 3D DRAM）。保持当前文件名，后续以文件清单区分基准版本。

**新增文件、提需求和默认工作方式见 [workflow.md](notes/workflow.md)。** 用户当次明确指令优先于该文档的默认约定；无需逐项管理代码实现步骤。

**网页修改见 [editing-guide.md](notes/editing-guide.md)。** 当前版本支持 Kimi-K3/K3.1、按模型筛选 Stage 表、合并大算子/细分两级视图及紧凑布局。

**内部共享见 [internal-sharing.md](notes/internal-sharing.md)。** 默认 `start-app.cmd` 仍仅本机访问；需要临时给同事看图时，先关闭本地启动窗口，再运行 `start-shared.cmd`，把本机真实内网 IP 和端口 8501 发给同事。该方式无登录认证，仅限可信内网。

## 使用与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。未添加 `LICENSE` 前，本项目不视为已授予开源使用权；保留 Private 仓库也不能替代访问权限管理。
