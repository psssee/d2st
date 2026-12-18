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
| 三模块完整组合 | true | true | true | `..._THREE_MODULES.yaml` | `..._THREE_MODULES` | 完成 |
| 去掉 TASK_MATCH | false | true | true | `..._WITHOUT_TASK_MATCH.yaml` | `..._WITHOUT_TASK_MATCH` | 完成 |
| 去掉 MULTI_VELOCITY | true | false | true | `..._WITHOUT_MULTI_VELOCITY.yaml` | `..._WITHOUT_MULTI_VELOCITY` | 完成 |
| 去掉交叉注意力 | true | true | false | `..._WITHOUT_CROSS_ATTENTION.yaml` | `..._WITHOUT_CROSS_ATTENTION` | 完成 |

## 结果

| 实验 | 训练验证 10k | 训练验证 20k | 训练验证 30k | 测试 1-shot | 测试 5-shot | 相对完整组合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 三模块完整组合 | 60.668% | 65.938% | 67.230% | 67.182% | 81.962% | — |
| 去掉 TASK_MATCH | 60.828% | 65.036% | 65.834% | 65.626% | 80.822% | 1-shot −1.556 pp；5-shot −1.140 pp |
| 去掉 MULTI_VELOCITY | 60.490% | 65.672% | 65.860% | 66.024% | 80.890% | 1-shot −1.158 pp；5-shot −1.072 pp |
| 去掉交叉注意力 | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% | 1-shot −0.082 pp；5-shot +0.342 pp |

## 填写规则

- 训练验证指标来自各自目录的 `train.log`
- 测试指标按 `test.log` 中两个 `val_epoch` 的顺序填写为 1-shot、5-shot。顺序由 `TEST.SHOT: [1, 5]` 和 `runs/run.py` 中的配置循环确认
- 记录 traceback、解码错误、重复启动和缺失 checkpoint

## 结果解读

- 两个已有模块都呈现正向边际贡献。移除 `TASK_MATCH` 后，1-shot/5-shot 分别下降 1.556/1.140 个百分点；移除 `MULTI_VELOCITY` 后分别下降 1.158/1.072 个百分点。
- `CLASS_CONDITIONED_CROSS_ATTENTION` 没有显示稳定收益。移除它后，1-shot 仅下降 0.082 个百分点，5-shot 反而提高 0.342 个百分点。三模块组合没有超过对应的双模块消融，因此当前证据不支持把它作为有效的第三个提升模块。
- 训练验证曲线在 30k 时已接近稳定。三模块组从 20k 到 30k 增加 1.292 个百分点；其余三个组分别增加 0.798、0.188、0.946 个百分点。这里只能描述本次训练曲线，不能据此推断其他随机种子或更长训练会怎样。
- 四组都完成了 30,000 个训练任务和测试，没有发现 `Traceback`，均生成 `checkpoint_best.pyth`。训练日志有 44–49 次视频解码失败记录，测试日志各有 69 次。数据集代码对损坏视频会返回零张量，因此这些失败样本可能影响指标。失败记录出现在四组，比较时仍应保留此数据质量限制。
- 这是单次随机种子实验。消融能支持本轮内部的方向性比较，尚不能证明统计显著性。

## 评估协议说明

- 测试日志中两个 `val_epoch` 按配置顺序对应 1-shot、5-shot，四组结果都已记录。
- 本分支遵照用户要求保留原始源码的数据加载路径。训练期评估调用 `build_loader(cfg, "test")`，而数据集实现会把非训练 split 映射到 `test_few_shot.txt`。因此训练期 checkpoint 选择实际使用了测试列表，`TEST.TEST_SET: val` 没有改变这一行为。这里的 10k/20k/30k 指标不能视为独立验证集结果，最终测试指标也不应包装成独立验证结论。
- 旧双模块结果 `67.426% / 82.338%` 仅作为历史参考，不与本次结果作严格胜负判断。应优先解释这四组同批次、同配置协议下的 leave-one-out 差值。

