#!/usr/bin/env python3
"""Run only fixed-episode few-shot tests with per-query confusion output."""
import os
import sys

sys.path.append(os.path.abspath(os.curdir))

from utils.config import Config
from utils.launcher import launch_task
from test_net_few_shot import test_few_shot


def main():
    cfg = Config(load=True)
    cfg.TRAIN.ENABLE = False
    if not cfg.TEST.ENABLE:
        raise ValueError("TEST.ENABLE must be true in the diagnostic config")
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.CUDA_VISIBLE_DEVICES
    for shot in cfg.TEST.SHOT:
        cfg.SUPPORT_SHOT = int(shot)
        launch_task(
            cfg=cfg.deep_copy(),
            init_method=cfg.INIT_METHOD,
            func=test_few_shot,
        )


if __name__ == "__main__":
    main()
