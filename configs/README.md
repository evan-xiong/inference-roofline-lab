# 配置目录

本目录保存经确认的模型、芯片、场景配置，默认可包含敏感的架构规格。

**Git 默认忽略本目录全部内容，仅保留本说明。** 如需公开示例，必须：

1. 确认来源、授权与保密要求；
2. 去除公司/客户内部规格、未公开参数、路径和个人信息；
3. 将可公开的最小示例另存到 `examples/`；
4. 提交前再次检查 `git status --ignored` 和待提交差异。

后续推荐配置结构：

```text
examples/
├── models/example_model.yaml
├── chips/example_chip.yaml
└── scenarios/example_decode.yaml
```

示例必须使用明确标注的合成或公开参数，不能暗示来自真实芯片规格或用户表格。
