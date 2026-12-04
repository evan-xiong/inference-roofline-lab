# 开发与提交约定

## 原则

- 通用算法与可复现测试进入 Git；原始数据、真实芯片规格和本机环境不进入 Git。
- Python 计算内核是唯一公式来源；网页负责展示，Excel 用于导入、审计与导出。
- 模型 FLOPs、访存流量、AI、TPOT、TPS 等必须标明单位、阶段（prefill/decode）与精度。
- 每个模型先与原始 Excel 基准点对拍，再扩展场景扫描和规格反推。
- 合成示例必须明确标注，不能将示例数值表述为实测或未公开芯片规格。

## 提交前检查

```bat
set TEMP=%CD%\build\temp
set TMP=%TEMP%
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -v
python scripts\check_release.py
git status --short --ignored
git diff --check
```

`check_release.py` 不读取原始表格或真实配置的内容，只验证发布清单和常见敏感路径规则；它是 Git 提交前检查的补充，不能替代 Git、人工审查或秘密扫描。某些受限 Windows 沙箱在 Python 退出时可能提示系统临时目录清理失败，设置项目内 `TEMP`/`TMP` 后再运行即可。

检查 `git status --short --ignored` 时，应确认 `.venv/`、`build/`、`out/`、`inputs/` 中的表格、`configs/` 中的真实配置和 `notes/environment.md` 均为忽略状态，而不是待提交文件。

不要把 GitHub Token、公司代理凭证、内部服务器地址或个人文件路径写进代码、截图、配置、提交信息或 Issue。

## 分支与迭代

- 使用功能分支与 Pull Request，不直接向主分支推送大型改动。
- 修改计算公式时同步更新回归基准和单位说明。
- 导入材料或结果报告保留本地版本记录；发布前单独确认来源和授权。
- 不为了“清理历史”反复改写已公开提交；若敏感文件曾经提交，立即撤销访问权限并按泄露处理，而不只是删除最新文件。

## 许可证

仓库未指定许可证前，默认不是开源授权。公开仓库前由所有者明确选择许可证，并确认所引用的模型资料、公式、图表和第三方素材允许以该许可证发布。
