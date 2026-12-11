#!/usr/bin/env python3
# Copyright (C) Alibaba Group Holding Limited. 
# -----------------------------------------------
# Modified by Qizhong Tan
# -----------------------------------------------

"""Train a video classification model."""
import numpy as np
import pprint
import torch
import torch.nn.functional as F
import utils.checkpoint as cu
import utils.distributed as du
import utils.logging as logging
import utils.metrics as metrics
import utils.misc as misc
from utils.meters import ValMeter
from models.base.builder import build_model
from datasets.base.builder import build_loader

logger = logging.get_logger(__name__)


def _unwrap_meta_episode(task_dict):
    """Remove the DataLoader dimension for the single-episode meta learner."""
    episode_batch = int(task_dict["target_labels"].shape[0])
    if episode_batch != 1:
        raise ValueError(
            "Meta-batch evaluation currently processes one episode per forward; "
            f"set TEST.BATCH_SIZE=1, got {episode_batch}."
        )
    return {key: value[0] for key, value in task_dict.items()}


@torch.no_grad()
def test_epoch(val_loader, model, val_meter, cur_epoch, cfg):
    model.eval()
    val_meter.iter_tic()
    top1_per_class = {}
    num_per_class = {}
    ablation_queries = rescued = broken = ablation_correct = 0

    for cur_iter, task_dict in enumerate(val_loader):
        if cur_iter >= cfg.TRAIN.NUM_TEST_TASKS:
            break
        task_dict = _unwrap_meta_episode(task_dict)
        if misc.get_num_gpus(cfg):
            for k in task_dict.keys():
                task_dict[k] = task_dict[k].cuda(non_blocking=True)

        model_dict = model(task_dict)
        target_logits = model_dict['logits']
        loss = F.cross_entropy(
            model_dict["logits"], task_dict["target_labels"].long()
        )

        # Compute the errors.
        labels = task_dict['target_labels']
        preds = target_logits
        if "logits_without_cross_attention" in model_dict and misc.get_num_gpus(cfg) <= 1:
            without_residual = model_dict["logits_without_cross_attention"].argmax(1) == labels
            with_residual = preds.argmax(1) == labels
            ablation_queries += labels.numel()
            ablation_correct += without_residual.sum().item()
            rescued += (with_residual & ~without_residual).sum().item()
            broken += (without_residual & ~with_residual).sum().item()
        num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
        _top_max_k_vals, top_max_k_inds = torch.topk(preds, 1, dim=1, largest=True, sorted=True)
        for index, score in enumerate(top_max_k_inds):
            if str(task_dict['real_target_labels'][index].cpu().item()) in num_per_class:
                num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1
                # top1_per_class[str(task_dict['real_target_labels'].cpu().item())] += 1
            else:
                num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 1
            if str(task_dict['real_target_labels'][index].cpu().item()) not in top1_per_class:
                top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 0
            if score[0] == labels[index]:
                top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1

        top1_err, top5_err = [(1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct]

        # Gather all the predictions across all the devices.
        if misc.get_num_gpus(cfg) > 1:
            loss, top1_err, top5_err = du.all_reduce([loss, top1_err, top5_err])

        # Copy the stats from GPU to CPU (sync point).
        loss, top1_err, top5_err = (loss.item(), top1_err.item(), top5_err.item())
        val_meter.iter_toc()
        # Update and log stats.
        val_meter.update_stats(top1_err, top5_err, val_loader.batch_size * max(misc.get_num_gpus(cfg), 1))
        val_meter.update_predictions(preds, labels)
        val_meter.log_iter_stats(cur_epoch, cur_iter)
        val_meter.iter_tic()

    # Log epoch stats.
    val_meter.log_epoch_stats(cur_epoch)
    if ablation_queries:
        logger.info(
            "Cross-attention ablation (%d-shot): residual-zero accuracy=%.4f, "
            "rescued=%d, broken=%d, queries=%d",
            cfg.SUPPORT_SHOT, 100.0 * ablation_correct / ablation_queries,
            rescued, broken, ablation_queries,
        )
    for perclass in top1_per_class:
        # top1_per_class[perclass] = num_per_class[perclass]
        logger.info("class: {}, acc: {}".format(perclass, top1_per_class[perclass] / num_per_class[perclass]))

    val_meter.reset()


def test_few_shot(cfg):
    # Set up environment.
    du.init_distributed_training(cfg)

    # Set random seed from configs.
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)
    torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
    torch.backends.cudnn.deterministic = True

    # Setup logging format.
    logging.setup_logging(cfg, cfg.TEST.LOG_FILE)
    logger.info("Evaluating %d-shot episodes", cfg.SUPPORT_SHOT)

    # Print config.
    if cfg.LOG_CONFIG_INFO:
        logger.info("TEST with config:")
        logger.info(pprint.pformat(cfg))

    # Build the video model and print model statistics.
    model = build_model(cfg)

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    model_bucket = None
    cu.load_test_checkpoint(cfg, model, model_bucket)

    # Create the video train and val loaders.
    val_loader = build_loader(cfg, "test") if cfg.TRAIN.EVAL_PERIOD != 0 else None
    val_meter = ValMeter(len(val_loader), cfg) if val_loader is not None else None
    cur_epoch = 0
    test_epoch(val_loader, model, val_meter, cur_epoch, cfg)
