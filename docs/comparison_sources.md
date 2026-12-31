# 3060 对比实验来源与复现记录

2026-12-31 · SSv2-Full · 分支 `codex/3060-ssv2-frozen-comparisons`

本组比较冻结 CLIP 图像编码器时三种距离函数的差异。三行都没有微调、训练任务、文本提示、额外分类器或检查点选择。表格引用时请保留“冻结 CLIP + 匹配规则”的完整名称，不能当作原论文训练模型的准确率。

## 核验后的结果

每项为正确查询数 / 50000，括号内为 Top-1 准确率。使用一次固定随机种子。

| 冻结 CLIP ViT-B/16 | 验证 1-shot | 测试 1-shot | 测试 5-shot |
|---|---:|---:|---:|
| F01 均值原型 | 17081 (34.162%) | 14563 (29.126%) | 20987 (41.974%) |
| F02 双向 OTAM | 17360 (34.720%) | 14922 (29.844%) | **21341 (42.682%)** |
| F03 Bi-MHM | 17498 (34.996%) | **14968 (29.936%)** | 21138 (42.276%) |

两种帧匹配方法在这组测试中均高于均值原型。Bi-MHM 在 1-shot 比 OTAM 多答对 46 个查询，在 5-shot 少答对 203 个。未检验多种子稳定性。

正式评分用的是同一台 3060 服务器的 CPU，原因是 GPU 温度保护中断了首次评分。使用完整特征缓存，CPU 评分从第 0 个任务重新开始。提交 `8c014c8f9b6c0ebc4ff7f87fcb643910f6b2aa96`，命令 `bash comparisons/score_cpu.sh comparisons/ssv2_cpu.yaml`。配置写入了两个缓存文件的 SHA-256。最终目录为 `output/3060_ssv2_frozen_v4_cpu`，每个方法子目录分别保存 val.log、test.log 与 predictions.tsv。只有这个目录中的结果用于上表。

- sampler.log 对照项目历史采样函数，验证与两种测试条件各抽查 200 个任务。验证共 91502 帧，测试共 136385 帧，每个集合各有一个不足 8 帧的短视频。
- audit.log 对照 9 万行任务记录复算 45 万个预测，验证候选类别、任务顺序、帧索引哈希和分割清单。三组结果全部通过。核验命令为 `python comparisons/audit.py comparisons/ssv2_cpu.yaml`。
- 分支拉取命令为 `git fetch origin codex/3060-ssv2-frozen-comparisons`。在独立工作区使用 `git switch --track origin/codex/3060-ssv2-frozen-comparisons`。当前服务器无需再次运行。复跑应给每个阶段分配新输出目录，同步修改缓存路径并校验新特征哈希。先检查散热，尤其是 GPU 1 的风扇。

## 文献与代码逐项对应

| ID 与结果子目录 | 文献（同行评审） | 本次执行的代码、算法及差异 |
|---|---|---|
| F01 · proto | Jake Snell, Kevin Swersky, Richard Zemel. [Prototypical Networks for Few-shot Learning](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html). NeurIPS 2017. | 按论文的类原型和平方欧氏距离自行实现，见 comparisons/evaluate.py 的 distances。支持集对同类视频与帧取均值，查询视频对帧取均值。无特征归一化。原论文的可学习嵌入改为冻结的 CLIP 视频帧特征，未运行作者训练代码。 |
| F02 · otam | Kaidi Cao, Jingwei Ji, Zhangjie Cao, Chien-Yi Chang, Juan Carlos Niebles. [Few-Shot Video Classification via Temporal Alignment](https://doi.org/10.1109/CVPR42600.2020.01063). CVPR 2020. | 使用 [D²ST-Adapter 的 OTAM_dist](https://github.com/qizhongtan/D2ST-Adapter/blob/bc99d4f2d52ac2193bced88a5d2aa00b3cb9e75d/models/base/adapter.py#L35-L55)，经项目 4179eda 的同名函数复用。只取动态规划距离。先对同类支持视频逐帧平均，余弦距离双向对齐相加，平滑参数 0.5。没有训练 OTAM 网络。 |
| F03 · bimhm | Xiang Wang, Shiwei Zhang, Zhiwu Qing, Mingqian Tang, Zhengrong Zuo, Changxin Gao, Rong Jin, Nong Sang. [Hybrid Relation Guided Set Matching for Few-shot Action Recognition](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Hybrid_Relation_Guided_Set_Matching_for_Few-Shot_Action_Recognition_CVPR_2022_paper.pdf). CVPR 2022. | [HyRSM 作者仓库](https://github.com/alibaba-mmai-research/HyRSM/tree/82100b62b34f9efa440b27f2591e10e2d370d8aa)用于核对出处。实际使用 [D²ST-Adapter 的 Bi-MHM](https://github.com/qizhongtan/D2ST-Adapter/blob/bc99d4f2d52ac2193bced88a5d2aa00b3cb9e75d/models/base/adapter.py#L652-L666) 等价批量实现。同类支持视频逐帧平均，帧间余弦距离的行最小值与列最小值各自求和再相加。未使用 HyRSM 混合关系模块与训练流程。 |

## 共同来源

- 编码器为 Alec Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，ICML 2021。[OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) 安装版本来自包的 direct_url.json。ViT-B/16 权重取自本机缓存，文件 SHA-256 与 [官方加载器](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) 一致，完整值在 YAML 和 extract.log。
- 匹配参考实现来自 Wenjie Pei, Qizhong Tan, Guangming Lu, Jiandong Tian, Jun Yu，[D²ST-Adapter: Disentangled-and-Deformable Spatio-Temporal Adapter for Few-Shot Action Recognition](https://arxiv.org/abs/2312.01431)，ICCV 2025，链接为作者预印本。核对的是 [作者代码的固定提交](https://github.com/qizhongtan/D2ST-Adapter/tree/bc99d4f2d52ac2193bced88a5d2aa00b3cb9e75d)，没有执行同机历史工作区的修改。
- 划分清单来自 [项目基线](https://github.com/psssee/d2st/tree/4179edae8b906ef691e6b1dba82ad65fc815c99e/config/ssv2_full)。三个清单与 [6bd18b1](https://github.com/psssee/d2st/tree/6bd18b17dfac5ead51b245129af272fdb3fdc593) 一致。按该提交的 datasets/base/few_shot_dataset.py 和 base_dataset.py 抽样，独立编写批量评估器。代码保留类别次序来统计结果，省去不改变分类的末尾支持集和查询集洗牌。特征先按全视频帧缓存，编码为半精度，距离计算为单精度。应与同一评估器下的结果比较。
- 特征提取代码为 [psssee/d2st](https://github.com/psssee/d2st) 分支 codex/3060-ssv2-frozen-comparisons 的 `ee1574f2a32fbe37b6e92f644360c17efe1a3ff6`。comparisons/extract.py 负责视频解码、变换和编码，evaluate.py 负责抽样、三种距离和计数，run.sh 负责进程与温度控制。没有修改项目原模型。

## 执行协议与存档

- 工作区 `/mnt/data/yanyi2025/lrc/code/D2ST-comparisons`，数据 `/mnt/data/yanyi2025/lrc/action_data/ssv2/videos/videos/*.webm`。环境 `/mnt/data/conda_envs/yanyi2025/D2ST-Adapter`，Python 3.9.23、PyTorch 1.10.2+cu113、decord 0.6.0。GPU 0 为 RTX 3060 12 GB。
- SSv2-Full 清单 67013 / 1926 / 2857 条，依次为训练、验证、测试。本次只读取验证与测试视频。每视频分 8 段，每段随机抽一帧，段宽为总帧数整除 8，短片线性重复采样。双线性缩放至 256×256，中心裁剪至 224×224，按 CLIP 均值和标准差归一化。
- 固定 5-way，每类 1 个查询。每个条件 10000 个任务、50000 个查询。类别和视频种子为 18 + 2026 + 任务序号，帧种子为 20261211 + 任务序号。独立的 val_few_shot.txt 执行一次 1-shot 验证，test_few_shot.txt 分别执行 1-shot 与 5-shot 测试。没有使用旧训练循环的测试集选模。配置中的 TRAIN.ENABLE 保留项目格式，MODE=frozen_no_updates 且训练任务数为零。
- 提取命令为 `bash comparisons/run.sh comparisons/ssv2_cooled.yaml`。输出根目录 `output/3060_ssv2_frozen_v3`，该版本仅采用完整的 val.pt 和 test.pt 特征。其评分阶段因温控退出，所有部分预测均废弃。特征、逐任务预测保留在 3060。复跑需复制完整 YAML 并更换 OUTPUT_DIR，脚本拒绝覆盖。逐任务预测前五列类别 ID 为真值兼候选顺序，后五列为对应预测，前三个字段为划分、shot、任务序号。
- 中断记录见 docs/innovation_history.md。v1 因 GPU 1 达 96°C 停止，v2 由 GPU 0 的 86°C 保护停止。两者均无有效成绩。v3 从头提取，GPU 0 达 79°C 暂停，降到 72°C 继续，86°C 或传感器异常退出。未调整硬件设置。
