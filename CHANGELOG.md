# CHANGELOG

## 2026-12-02 — 项目初始化

- 用户选择方案 B：Windows 独立虚拟环境。
- 新建 `inference-roofline-lab`，与既有 `dsv4-roofline-audit` 分开。
- 建立原始输入、配置、源码、测试、笔记、中间结果和交付物目录。
- 记录 Python 计算内核、Streamlit 网页、Plotly 图表的技术路线。
- 已建立 `.venv` Windows 隔离环境，安装 Streamlit 1.68.0、Plotly 7.2.0、NumPy 2.5.5、Pandas 3.1.2、openpyxl 3.1.5、XlsxWriter 3.3.5、PyYAML 6.0.4。
- `pip check` 无依赖冲突，Python 导入、数值计算和 Plotly 序列化冒烟测试通过。
- 新增 `start-app.cmd` Windows 启动入口与 `bootstrap-environment.cmd` 恢复环境入口。
- 尚未导入用户模型表格，尚未实现或验证 Roofline 计算模型。

### GitHub 发布准备

- 去除安装脚本对本机 DSH Python 的硬编码，支持 Python 3.12 标准启动器或用户指定路径。
- 默认忽略 `.venv/`、输入表格、真实配置、生成结果、本机环境日志和可能的凭据文件。
- 新增 `.gitattributes`、`CONTRIBUTING.md` 和 GitHub Actions 测试工作流。
- 环境检查不再写入本机 Python 路径，报告输出改为可选。
- 新增占位网页和无需浏览器、外部服务或模型输入的回归测试。
- 仓库默认保持私有；未选择开源许可证，未上传或公开任何模型资料与芯片参数。
- 新增 `scripts/check_release.py`，不读取模型资料内容，仅检查发布清单、常见本机路径与许可证提示。
- 本机未安装 Git 或 GitHub CLI，因此未执行实际 `git status`、提交、远程关联或推送；已准备但不宣称执行 GitHub Actions。

## 2026-12-02 — Step 1 负载画像 v0.1

- 建立 `outline.yaml`、`sources.csv`、用户观点与来源笔记，按用户确认的三家模型开展 Decode 负载画像。
- 主基准：GLM-5.2/5.3共同结构、Kimi-K3.1-Pro、DeepSeek-V4-Pro代理；K3仅用于稠密MLA→DSA结构对照。
- 从7个原始工作簿提取模型几何、stage公式和固定校验锚点，并用官方配置/模型卡交叉核验。
- 实现 `model_catalog.py`、`workload.py`、`analysis.py`：按Attention、MoE、Dense/LM拆解FLOPs、权重、KV/Indexer/KDA访问、驻留、AI和路由扇出。
- 实现6页Streamlit + Plotly：总览、Attention、MoE、容量与数据交换、演进情景、口径与验证；BS、S、精度场景联动。
- 精度修正：GLM/Kimi矩阵FP4+FP8缓存；DeepSeek Attention/共享FP8+路由/Index FP4；另设统一W8结构对照，不混淆官方与研究格式。
- 公式边界：完整权重池、单步权重读取、GEMM激活参数、上下文核计算分列；激活默认按融合/片上驻留下界，索引临时量单列敏感性。
- 工作簿修正记录：GLM BS=1 MoE补共享专家；Kimi采用官方Dense FFN=33792、较新KDA近似和小权重；DeepSeek mHC/Norm小项单列。
- 紧耦合系统视角不伪造物理网络字节；网络映射所需的路由扇出、共享/去重和状态访问单独展示。
- 13项回归测试通过，覆盖工作簿锚点、精度隔离、BS/S、缓存、临时量、网页渲染和BS滑块；源代码编译通过，服务健康检查HTTP 200。
- 导出`out/step1-*-v0.1.*`数据及校验说明；`examples/`保留轻量可复核基线，不上传原始工作簿。
- 未做浏览器截图视觉检查：Chrome无头模式被当前沙箱进程权限拦截，且没有审批渠道。未宣称视觉检查完成。

## 2026-12-02 — Step 1 页面迭代 v0.2

- 对应 `outline.yaml` ch1：Kimi-K3 加入正常模型选择和总览，作为上一代稠密 Gated MLA 结构对照；K3.1 Pro 主基准保留。
- 对应 ch1/ch6：DeepSeek 显示名去掉“代理”，版本边界仍保留在口径与验证页。
- 对应全部页面：减小页面上下留白、指标卡、标题、表格和图表间距；总览改为最多四张并排模型卡片。
- 对应 ch1/ch2：Stage 数值表新增按模型筛选，提供“合并大算子/细分 stage”两级视图；底层公式和来源不变。
- 新增 `src/stage_groups.py`，按融合/功能组汇总；FLOPs、Bytes、容量保持闭合，AI按汇总值重算。
- 新增 `notes/editing-guide.md`，说明网页修改入口与验证方法。
- 新增表格汇总及K3选择回归测试，共16项测试通过；重启Streamlit后健康检查HTTP 200。视觉密度待用户刷新确认。

## 2026-12-02 — Step 1 页面迭代 v0.3

- 对应全部页面：修复模型卡片长文本、指标标签基线和图表图例空间；缩短说明文字，避免文字遮挡图表。
- 对应 `outline.yaml` ch2：Attention 新增跨模型合并曲线，统一BS、上下文和指标比较四个模型；原分模型/分阶段曲线保留在折叠区。
- 新增 `tests/test_charts.py`，验证合并曲线轨迹、BS一致性和指标数据。
- 共18项回归测试通过；重启网页服务。实际视觉对齐请用户刷新确认。

## 2026-12-02 — Step 1 页面迭代 v0.4

- 对应 `outline.yaml` ch2：Attention合并曲线增加独立模型选择，可关闭K3或只比较指定模型；新增线性/对数Y轴。
- 对应 ch2：新增BS变化数据测试，确认曲线随左侧BS重算，而非仅修改标题。
- 对应 ch1：总览增加“KV Cache / 线性Attention状态读取”指标及按数据类型分色图，区分Attention权重、KV/Indexer/KDA读取、MoE权重和Dense/LM权重。
- 解释Attention流量随BS不一定线性：共享权重与随BS增长的缓存读取构成不同；新写入与读取分开。
- 共21项回归测试通过。

## 2026-12-02 — Step 1 页面迭代 v0.4.1

- 对应 `outline.yaml` ch1：明确“主存储流量”的Attention段为“Attention权重 + KV/Indexer/KDA读取”，不再与纯权重口径混淆。
- 对应 ch1/ch2：统一四个总览指标及数据类型图的阶段配色：Attention蓝、MoE紫、Dense/LM灰、KV/状态橙；MoE不再与KV共用橙色。
- 新增颜色语义回归测试，共22项测试通过。
- 对应 ch1：图表X轴不再直接显示`glm`、`kimi_dense`等内部模型键名，统一显示GLM-5.2/5.3、Kimi-K3、DeepSeek-V4-Pro等正式名称。
- 对应 ch2：Attention上下文X轴改为固定档位32K/64K/128K/256K/512K/1M，消除对数轴自动生成的2~9次刻度；按1024进制显示，悬停保留精确token数。
- 新增模型标签和上下文刻度测试，共23项测试通过。
- 对应 ch3/ch4：MoE专家激活、专家权重读取和容量驻留图的BS轴统一改为实际档位类别轴，去除对数轴2~9小刻度。
- 新增声明式YAML模型输入、通用GQA公式和配置接入测试；`examples/model-template.yaml`及`notes/model-input-guide.md`说明原始config/Excel到YAML的映射，不要求AI预处理Roofline表。
- 共28项回归测试通过。

## 2026-12-03 — Attention BS 曲线 v0.5

- 对应 `outline.yaml` ch2：新增固定当前上下文的“Attention vs BS”跨模型曲线，支持计算量、主存储流量、KV/状态读取和AI。
- 支持“仅Attention”与“按阶段分组”曲线及线性/对数Y轴；BS轴使用实际档位。
- 页面顺序改为BS曲线→上下文曲线→BS×上下文二维热力图，兼顾单变量解释与二维拐点分析。
- 新增BS曲线场景一致性测试，共29项回归测试通过。
- 对应 ch2：BS曲线新增独立模型多选，可关闭K3或只比较部分模型；“按阶段分组”改为“按功能阶段比较”，明确显示所选第一个模型的Attention/MoE/Dense-LM。
- 移除集成测试用的`Synthetic GQA Example`本地配置，保留`examples/`中的合成YAML模板；测试改为隔离目录注入，避免污染正式模型列表。
- 共30项回归测试通过。
- 对应 ch2/ch3：移除Attention页的“按功能阶段比较”，避免与MoE页重复。BS曲线仅比较各模型Attention大类，通过指标切换区分Attention总流量、权重、KV/状态和AI；MoE的BS分析统一留在MoE页。
- 对应 ch1/ch2：将“主存储流量”统一更名为“总访存量”，强调每step访问流量而非容量；内部`traffic_gb`字段不变。
- 对应 ch2：二维热力图改为多模型并列，可筛选模型，并提供统一色标和各模型独立色标，便于绝对比较与单模型内部趋势分析。
- 新增多模型热力图、刻度与页面测试，共31项测试通过。
- 对应 ch2/ch4：热力图“缓存/状态驻留”更名为“历史缓存/状态驻留”，明确是本step开始前保留的历史KV/Indexer/KDA容量，不是读取量。
- 对应 ch2：热力图新增AI计算强度指标，统一采用FLOPs/(权重读取+状态读取)，不把新增KV写入或驻留容量混入AI分母。
- 修正汇总AI使用读取口径而非含新增写入的traffic；增加逐阶段/全模型比值测试，共32项测试通过。
- 对应 ch2：热力图改为大尺寸近方形布局，2模型为2×1、3～4模型为2×2；默认热力图不包含K3，仍可手动加入。
- 新增热力图布局和色标测试，共33项测试通过。
- 对应 ch2：核对Attention曲线与热力图AI，确认同一BS/精度下逐点数值一致，GLM/Kimi/DeepSeek均随上下文增加；新增逐模型一致性回归测试。
- 热力图色标明确显示AI (FLOPs/B)，注明颜色越深AI越大，避免将色标或旧会话状态误读为其他容量指标；共34项测试通过。
- 对应 ch2：新增BS=16趋势验证，确认GLM随上下文AI下降、DeepSeek上升、Kimi当前公式下缓慢上升；解释索引扫描与核心Attention的强度及占比差异。
- 修复热力图默认模型的会话初始化，默认不包含K3；共35项测试通过。
- 对应全部模型选择器：统一默认仅GLM/Kimi-K3.1/DeepSeek，K3保留为手动加入项；仅“演进情景”保留K3与K3.1结构对照。同步修复全局、BS曲线、上下文曲线与热力图默认状态。
- 对应 ch3：MoE页新增路由专家计算量/AI切换曲线，明确与独立专家数、独立专家权重读取的区别；计算量随BS×TopK，AI按独立专家权重读取计算。
- 新增MoE计算指标测试，共36项测试通过。
- 对应 ch3：修正MoE计算量图横轴，使用真实BS数值轴，使严格线性的BS×TopK计算量正确显示为直线；AI与独立专家读取保留非线性曲线。
- 对应 ch5：GLM文案改为“模型结构相同”；明确GLM/Kimi以MLA/DSA索引稀疏为主，DeepSeek采用SWA+压缩块历史，不将不同稀疏化路径混称。
- 对应 ch5/ch5b：拆分为“参数化演进”和“架构演进”两个页签。前者支持Attention/MoE自定义what-if和连续参数扫描；后者保留CED、Loop Transformer、AttentionRes的后续独立建模入口。
- 新增 `evolution.py` / `evolution_ui.py`：TopK、索引层数、KV精度、CSA/HCA压缩比、SWA、专家池、TopK、共享专家、专家中间维/潜空间维可编辑，显示基准vs情景、AI/访存/驻留/完整权重池及变化率。
- 明确专家池扩大同时影响Router参数与路由专家池，不改变单token路由专家FLOPs；增加相应回归测试。
- 共41项回归测试通过。
- 新增 `VERSION.md`，将当前研究原型标记为建议基准 Tag `step1-v0.1`，记录版本含义、验证状态和后续版本/回退方式。当前环境未安装Git，因此未实际创建Git提交或Tag。
- 新增本地非Git快照机制：`scripts/snapshot.py` 支持创建、列出和恢复快照；`snapshots/step1-v0.1/` 保存49个源码/文档文件。
- 恢复前自动创建带时间戳的安全快照；原始输入、真实配置、`.venv` 和临时结果不复制、不删除。
- 新增 GitHub 首页实际页面截图及说明，明确截图为独立源码副本启动的页面，不代表 GitHub 页面可直接交互。
- 新增独立运行验证：在不含原 `.venv` 的源码副本中安装锁定依赖，全部41项测试通过，Streamlit 健康检查 HTTP 200；补充如何区分旧服务与新下载目录服务。
- 在隔离目录恢复快照后完成依赖检查和全部41项测试，临时验证目录已清理。
