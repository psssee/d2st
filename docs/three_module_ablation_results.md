# 三模块消融实验记录

## 实验基线

- 基础提交：`c8baf93`
- 分支：`codex/original-best-three-module`
- 数据集：SSv2-Full
- 训练任务数：30,000
- 训练配置：沿用 `ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY.yaml`
- 评估路径：沿用原始源码的 test/val 路径
- 训练和测试：`TRAIN.ENABLE: true`，`TEST.ENABLE: true`
- 结果目录：服务器工作树 `/mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module/output/`

## 实验矩阵

| 实验 | TASK_MATCH | MULTI_VELOCITY | CLASS_CONDITIONED_CROSS_ATTENTION | 配置文件 | 输出目录 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 三模块完整组合 | true | true | true | `..._THREE_MODULES.yaml` | `..._THREE_MODULES` | 运行中 |
| 去掉 TASK_MATCH | false | true | true | `..._WITHOUT_TASK_MATCH.yaml` | `..._WITHOUT_TASK_MATCH` | 排队 |
| 去掉 MULTI_VELOCITY | true | false | true | `..._WITHOUT_MULTI_VELOCITY.yaml` | `..._WITHOUT_MULTI_VELOCITY` | 排队 |
| 去掉交叉注意力 | true | true | false | `..._WITHOUT_CROSS_ATTENTION.yaml` | `..._WITHOUT_CROSS_ATTENTION` | 排队 |

## 结果

| 实验 | 训练验证 10k | 训练验证 20k | 训练验证 30k | 测试 1-shot | 测试 5-shot | 相对完整组合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 三模块完整组合 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 | — |
| 去掉 TASK_MATCH | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 去掉 MULTI_VELOCITY | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |
| 去掉交叉注意力 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 | 待填写 |

## 填写规则

- 训练验证指标来自各自目录的 `train.log`
- 测试指标按 `test.log` 中两个 `val_epoch` 的顺序填写为 1-shot、5-shot
- 记录 traceback、解码错误、重复启动和缺失 checkpoint
- 实验完成后填写总体结论和每个模块的边际贡献

