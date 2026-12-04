# 网页修改指南（v0.2）

## 日常使用

1. 双击项目根目录的 `start-app.cmd`。
2. 浏览器打开 http://localhost:8501。
3. 关闭启动命令行窗口即可停止服务。
4. 修改源码后，Streamlit 通常会自动检测文件变化；浏览器点击 Rerun 或刷新即可。如果组件状态异常，关闭并重新运行 `start-app.cmd`。

不需要每次修改都重新安装 Python 或依赖。

## 常见修改入口

| 要修改的内容 | 文件 | 说明 |
|---|---|---|
| 页面结构、标题、筛选项、表格 | `src/app.py` | `main()` 管理六个页签；`render_*()` 管理各页面 |
| 页面紧凑程度 | `src/app.py` 的 `APP_CSS` | 控制留白、指标卡、标题、表格高度 |
| 图表高度、颜色、间距 | `src/charts.py` | `base_layout()` 控制公共样式 |
| 模型名称、几何参数、来源链接 | `src/model_catalog.py` | `MODELS` 和 `PRIMARY_MODELS` 管理可选模型 |
| 精度场景 | `src/model_catalog.py` 的 `precision_for_model()` | 区分原生 W4、统一 W8/KV8、BF16 |
| 计算公式 | `src/workload.py` | 按 Attention、MoE、Dense/LM 计算；修改需配套测试 |
| 合并大算子组 | `src/stage_groups.py` | 默认融合/功能组映射及汇总；不会改变底层公式 |
| 扫描与汇总 | `src/analysis.py` | BS、上下文、精度、路由专家扫描 |
| 工作簿/来源说明 | `sources.csv`、`notes/` | 保留来源、用户判断与冲突 |
| 自动化测试 | `tests/` | 公式、表格汇总和页面交互回归 |
| 轻量基线数据 | `examples/results/` | 可随研究代码共享；原始Excel不必上传 |

## 表格粒度

默认“合并大算子”是功能/融合算子组，不等同于厂商实际融合 kernel：

- Attention 投影与输出；
- Attention 核心计算；
- 稀疏索引与状态；
- MoE 路由与共享；
- MoE 路由专家；
- Dense / LM。

细分 stage 用于追溯权重、缓存和来源。汇总时 FLOPs、Bytes、容量分别求和，AI 必须按合并后的 FLOPs/Bytes 重算，不能直接求和或平均。

新增 stage 时，需要在 `stage_groups.py` 中添加归类规则，并测试合并前后总量是否闭合。

## 修改名称或增加模型

模型显示名在 `src/model_catalog.py` 的 `display_name` 中修改。例如 DeepSeek 当前显示为 `DeepSeek-V4-Pro`，版本边界只放在“口径与验证”。

Kimi-K3 已加入正常模型选择，key 为 `kimi_dense`；它表示稠密 Gated MLA 的上一代结构对照，不影响 K3.1 主基准。

## 修改公式后的验证

在项目目录执行：

```bat
set TEMP=%CD%\build\temp
set TMP=%TEMP%
.venv\Scripts\python.exe -m compileall -q src tests scripts
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

如果临时目录权限导致退出时清理警告，不影响测试断言，但应分别检查测试结果与错误信息。修改原始工作簿不在网页中进行，原表继续只读保存。

## 本次 v0.2 修改

- Kimi-K3 加入正常模型选择与总览，K3.1 Pro 继续作为稀疏化主基准。
- DeepSeek 显示名去掉“代理”；代理/版本边界仍在“口径与验证”。
- 总览改为并排模型卡片，减少标题、留白、表格与图表高度。
- Stage 表增加模型筛选、合并大算子/细分 stage 两级视图。
- 共 16 项回归测试通过；网页健康检查 HTTP 200。实际浏览器视觉布局请用户刷新后确认。
