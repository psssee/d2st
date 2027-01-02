# 对比实验代码与结果归档规则

代码、评估器、模板和启动脚本保存在本目录。结果必须写到同级共享目录：

/mnt/data/yanyi2025/lrc/code/comparison_results/<日期_实验名>/<运行名>/

禁止将新的对比实验输出写入本目录的 output/，也不要写到某个模型仓库的 output/。../comparison_results/README.md 是总索引。每次实验先检查 tmux、进程、温度和目标路径，复制模板到该实验文件夹，记录来源和完整配置。运行名唯一，已有路径拒绝覆盖。日志、配置、原始预测、审计记录以及中断日志都归入对应实验文件夹。大型特征缓存可以留在服务器，但记录绝对路径和 SHA-256。

已完成的 SSv2-Full 实验归档在 ../comparison_results/2026-12-31_ssv2_frozen_clip_vitb16/。
