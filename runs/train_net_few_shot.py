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
import math
import torch.nn as nn
import models.utils.optimizer as optim
import utils.checkpoint as cu
import utils.distributed as du
import utils.logging as logging
import utils.metrics as metrics
import utils.misc as misc
from utils.meters import TrainMeter, ValMeter
from models.base.builder import build_model
from datasets.base.builder import build_loader, shuffle_dataset

logger = logging.get_logger(__name__)


def _unwrap_meta_episode(task_dict):
    """Remove the DataLoader dimension for the single-episode meta learner."""
    episode_batch = int(task_dict["target_labels"].shape[0])
    if episode_batch != 1:
        raise ValueError(
            "Meta-batch training currently processes one episode per forward; "
            f"set TRAIN/TEST.BATCH_SIZE=1, got {episode_batch}."
        )
    return {key: value[0] for key, value in task_dict.items()}


def _log_fusion_state(model):
    model_without_ddp = model.module if hasattr(model, "module") else model
    fusion_module = next(
        (
            module
            for module in model_without_ddp.modules()
            if hasattr(module, "get_fusion_weights")
        ),
        None,
    )
    if fusion_module is None:
        return

    fusion_weights = fusion_module.get_fusion_weights()
    if fusion_weights:
        logger.info(
            "Fusion weights: %s",
            ", ".join(
                "{}={:.6f}".format(name, value)
                for name, value in fusion_weights.items()
            ),
        )
    if hasattr(fusion_module, "get_calibration_diagnostics"):
        diagnostics = fusion_module.get_calibration_diagnostics()
        if diagnostics:
            logger.info(
                "Prototype calibration: %s",
                ", ".join(
                    "{}={:.6f}".format(name, value)
                    for name, value in diagnostics.items()
                ),
            )
    if hasattr(fusion_module, "get_multi_velocity_diagnostics"):
        diagnostics = fusion_module.get_multi_velocity_diagnostics()
        if diagnostics:
            logger.info(
                "Multi-velocity matcher: %s",
                ", ".join(
                    "{}={}".format(name, value)
                    for name, value in diagnostics.items()
                ),
            )


def _relation_objective(loss, outputs, task, weight):
    """Supervise episode-local class scores before the fusion gate."""
    if weight == 0:
        return loss, None
    ce = F.cross_entropy(outputs["relation_logits"], task["target_labels"].long())
    return loss + weight * ce, ce


def _relation_gradients(model, main, auxiliary):
    """Probe a single episode without changing accumulated .grad or the optimizer."""
    shared = next(p for name, p in model.named_parameters()
                  if name.endswith("transformer.resblocks.2.Adapter.up.weight"))
    a, b = [torch.autograd.grad(term, shared, retain_graph=True)[0].flatten()
            for term in (main, auxiliary)]
    stats = torch.stack((a.norm(), b.norm(), F.cosine_similarity(a, b, dim=0)))
    if not torch.isfinite(stats).all():
        raise FloatingPointError("Nonfinite shared gradient probe")
    return stats.tolist()


def _selection_split(cfg):
    split = getattr(cfg.TRAIN, "SELECTION_SPLIT", "test")
    if split not in ("val", "test"):
        raise ValueError("SELECTION_SPLIT must be val or test")
    return split


def train_epoch(train_loader, model, optimizer, train_meter, cur_epoch, cfg, val_meter, val_loader):
    # Enable train mode.
    model.train()
    norm_train = False
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm3d, nn.LayerNorm)) and module.training:
            norm_train = True
    logger.info(f"Norm training: {norm_train}")
    train_meter.iter_tic()

    aux_weight = float(getattr(getattr(cfg, "L3_RELATION", None), "AUX_CE_WEIGHT", 0.0))
    if not math.isfinite(aux_weight) or aux_weight < 0:
        raise ValueError("AUX_CE_WEIGHT must be finite and nonnegative")
    probe_period = int(getattr(getattr(cfg, "L3_RELATION", None), "GRAD_LOG_PERIOD", 0))
    aux_totals = None
    best_val_acc = float("-inf")
    bad_eval_count = 0
    early_stop_cfg = getattr(cfg.TRAIN, "EARLY_STOP", None)
    early_stop_enabled = bool(
        early_stop_cfg is not None
        and getattr(early_stop_cfg, "ENABLE", False)
        and val_loader is not None
    )
    early_stop_patience = int(getattr(early_stop_cfg, "PATIENCE", 0))
    early_stop_min_delta = float(getattr(early_stop_cfg, "MIN_DELTA", 0.0))
    accumulation_steps = max(int(cfg.TRAIN.BATCH_SIZE_PER_TASK), 1)
    normalize_accumulated_gradients = bool(
        getattr(cfg.TRAIN, "NORMALIZE_ACCUMULATED_GRADIENTS", False)
    )
    gradient_scale = accumulation_steps if normalize_accumulated_gradients else 1
    logger.info(
        "Gradient accumulation: steps=%d, normalize=%s",
        accumulation_steps,
        normalize_accumulated_gradients,
    )

    held_out = _selection_split(cfg) == "val"
    if held_out and (val_loader is None or cfg.TRAIN.VAL_FRE_ITER % accumulation_steps):
        raise ValueError("Held-out selection requires a loader and completed optimizer updates")

    def validate(cur_iter):
        nonlocal best_val_acc, bad_eval_count
        logger.info("Selection split=%s task=%d after_update=%s",
                    _selection_split(cfg), cur_iter + 1, held_out)
        cur_epoch_save = cur_iter // cfg.TRAIN.VAL_FRE_ITER
        val_meter.set_model_ema_enabled(False)
        val_acc = eval_epoch(
            val_loader,
            model,
            val_meter,
            cur_epoch_save + cfg.TRAIN.NUM_FOLDS - 1,
            cfg,
        )
        _log_fusion_state(model)
        if val_acc > best_val_acc + early_stop_min_delta:
            best_val_acc = val_acc
            bad_eval_count = 0
            model_bucket = None
            checkpoint_path = cu.save_checkpoint(
                cfg.OUTPUT_DIR,
                model,
                optimizer,
                cur_epoch_save + cfg.TRAIN.NUM_FOLDS - 1,
                cfg,
                model_bucket,
                checkpoint_name="checkpoint_best.pyth",
            )
            logger.info(
                "New best validation accuracy: %.4f; checkpoint=%s",
                best_val_acc,
                checkpoint_path,
            )
        else:
            bad_eval_count += 1
            logger.info(
                "Validation accuracy %.4f did not improve best %.4f "
                "(%d/%d evaluations without improvement).",
                val_acc,
                best_val_acc,
                bad_eval_count,
                early_stop_patience,
            )
            if early_stop_enabled and bad_eval_count > early_stop_patience:
                logger.info(
                    "Early stopping at iteration %d; best validation "
                    "accuracy was %.4f.",
                    cur_iter + 1,
                    best_val_acc,
                )
                return True
        model.train()
        return False

    for cur_iter, task_dict in enumerate(train_loader):
        if cur_iter >= cfg.TRAIN.NUM_TRAIN_TASKS:
            break
        cur_epoch = cur_iter // cfg.SOLVER.STEPS_ITER
        due = val_loader is not None and (cur_iter + 1) % cfg.TRAIN.VAL_FRE_ITER == 0
        if due and not held_out and validate(cur_iter):
            break

        task_dict = _unwrap_meta_episode(task_dict)
        if misc.get_num_gpus(cfg):
            for k in task_dict.keys():
                task_dict[k] = task_dict[k].cuda(non_blocking=True)

        # Update the learning rate.
        lr = optim.get_epoch_lr(float(cur_iter) / cfg.SOLVER.STEPS_ITER, cfg)
        optim.set_lr(optimizer, lr)

        model_dict = model(task_dict)
        target_logits = model_dict['logits']

        if hasattr(cfg.TRAIN, "USE_CLASSIFICATION_VALUE"):
            loss = F.cross_entropy(
                model_dict["logits"], task_dict["target_labels"].long()
            ) + cfg.TRAIN.USE_CLASSIFICATION_VALUE * F.cross_entropy(
                model_dict["class_logits"],
                torch.cat(
                    [
                        task_dict["real_support_labels"],
                        task_dict["real_target_labels"],
                    ],
                    0,
                ).long(),
            )
        else:
            loss = F.cross_entropy(
                model_dict["logits"], task_dict["target_labels"].long()
            )

        main = loss
        loss, relation_ce = _relation_objective(main, model_dict, task_dict, aux_weight)
        if relation_ce is not None:
            if not held_out and not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite total loss at task {}".format(cur_iter + 1))
            if probe_period and ((cur_iter + 1) % probe_period == 0 or cur_iter == 3):
                norms = _relation_gradients(model, main, aux_weight * relation_ce)
                logger.info("L3 Adapter.up task=%d main_norm=%.8g weighted_aux_norm=%.8g cosine=%.5f",
                            cur_iter + 1, *norms)
            with torch.no_grad():
                targets = task_dict["target_labels"].long()
                predictions = model_dict["relation_logits"].argmax(dim=-1)
                accuracy = predictions.eq(targets).float().mean()
                scores = model_dict["relation_logits"]
                positive = scores.gather(1, targets[:, None]).squeeze(1)
                other = scores.scatter(1, targets[:, None], -torch.inf).amax(1)
                values = torch.stack((relation_ce.detach(), accuracy, scores.std(1, unbiased=False).mean(),
                                      (positive - other).mean()))
                aux_totals = values if aux_totals is None else aux_totals + values
                if (cur_iter + 1) % cfg.LOG_PERIOD == 0:
                    mean_ce, mean_acc, spread, margin = (aux_totals / cfg.LOG_PERIOD).tolist()
                    logger.info("Relation-only train task=%d mean_ce=%.6f top1_pct=%.3f spread=%.6f margin=%.6f",
                                cur_iter + 1, mean_ce, 100 * mean_acc, spread, margin)
                    aux_totals = None
                if (cur_iter + 1) in (4, 20, 100):
                    logger.info("Relation auxiliary task=%d weight=%.4f raw_ce=%.6f added=%.6f",
                                cur_iter + 1, aux_weight, relation_ce.item(),
                                aux_weight * relation_ce.item())

        # check Nan Loss.
        if held_out and not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at task {cur_iter + 1}")
        if not held_out and math.isnan(loss.detach().item()):
            loss.backward(retain_graph=False)
            optimizer.zero_grad()
            continue
        (loss / gradient_scale).backward(retain_graph=False)

        # optimize
        if ((cur_iter + 1) % cfg.TRAIN.BATCH_SIZE_PER_TASK == 0):
            inspect_relation = (cur_iter + 1) in (4, 20, 100) and getattr(
                getattr(cfg, "L3_RELATION", None), "ENABLE", False
            )
            if inspect_relation:
                params = dict(model.named_parameters())
                gate = next((p for n, p in params.items() if n.endswith("relation_alpha")), None)
                enc = next(p for n, p in params.items() if n.endswith("relation_head.encoder.0.weight"))
                before = gate.detach().item() if gate is not None else None
                grad_norm = enc.grad.detach().norm().item()
                if not math.isfinite(grad_norm) or (gate is not None and not torch.isfinite(gate.grad).all()):
                    raise FloatingPointError("Nonfinite relation gradient")
            optimizer.step()
            if inspect_relation:
                logger.info("Relation update task=%d loss=%.6f encoder_grad=%.8g alpha=%s->%s",
                            cur_iter + 1, loss.item(), grad_norm, before, gate.item() if gate is not None else None)
            optimizer.zero_grad()

        # Compute the errors.
        preds = target_logits
        num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
        top1_err, top5_err = [(1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct]

        # Gather all the predictions across all the devices.
        if misc.get_num_gpus(cfg) > 1:
            loss, top1_err, top5_err = du.all_reduce([loss, top1_err, top5_err])

        # Copy the stats from GPU to CPU (sync point).
        loss, top1_err, top5_err = (loss.item(), top1_err.item(), top5_err.item())

        train_meter.iter_toc()
        # Update and log stats.
        train_meter.update_stats(top1_err, top5_err, loss, lr, train_loader.batch_size * max(misc.get_num_gpus(cfg), 1))
        train_meter.log_iter_stats(cur_epoch, cur_iter)
        if due and held_out and validate(cur_iter):
            break
        train_meter.iter_tic()

    # Log epoch stats.
    train_meter.log_epoch_stats(cur_epoch + cfg.TRAIN.NUM_FOLDS - 1)
    train_meter.reset()


@torch.no_grad()
def eval_epoch(val_loader, model, val_meter, cur_epoch, cfg):
    model.eval()
    val_meter.iter_tic()

    relation_correct = 0
    relation_seen = 0
    for cur_iter, task_dict in enumerate(val_loader):
        if cur_iter >= cfg.TRAIN.NUM_TEST_TASKS:
            break
        task_dict = _unwrap_meta_episode(task_dict)
        if misc.get_num_gpus(cfg):
            for k in task_dict.keys():
                task_dict[k] = task_dict[k].cuda(non_blocking=True)

        # preds, logits = model(inputs)
        model_dict = model(task_dict)

        target_logits = model_dict['logits']
        if "relation_logits" in model_dict:
            truth = task_dict["target_labels"].long()
            relation_correct += model_dict["relation_logits"].argmax(-1).eq(truth).sum().item()
            relation_seen += truth.numel()
        loss = F.cross_entropy(
            model_dict["logits"], task_dict["target_labels"].long()
        )

        # Compute the errors.
        labels = task_dict['target_labels']
        preds = target_logits
        num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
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
    if relation_seen:
        logger.info("Relation-only selection %d/%d top1_pct=%.3f",
                    relation_correct, relation_seen, 100.0 * relation_correct / relation_seen)
    val_acc = 100.0 - val_meter.num_top1_mis / val_meter.num_samples
    val_meter.log_epoch_stats(cur_epoch)
    val_meter.reset()
    return val_acc


def _freeze_backbone(model, optimizer):
    # Keep the pretrained CLIP backbone frozen while training D2ST extensions.
    trainable_markers = (
        'class_embedding',
        'temporal_embedding',
        'Adapter',
        'ln_post',
        'classification_layer',
        'focus_branch',
        'focus_alpha',
        'task_matcher',
        'task_match_alpha',
        'proto_calibrator',
        'proto_calib_alpha',
        'multi_velocity_matcher',
        'multi_velocity_alpha',
        'relation_alpha', 'relation_head',
        'class_conditioned_cross_attention',
        'class_conditioned_cross_attention_alpha',
    )
    for name, param in model.named_parameters():
        if not any(marker in name for marker in trainable_markers):
            param.requires_grad = False
        if name.endswith("relation_alpha") or 'relation_head.' in name:
            included = any(param is p for group in optimizer.param_groups for p in group["params"])
            if not param.requires_grad or not included:
                raise RuntimeError("Relation head and gate must be trainable and in the optimizer")


def train_few_shot(cfg):
    """
    Train a video model for many epochs on train set and evaluate it on val set.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)

    # Set random seed from configs.
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)
    torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
    torch.backends.cudnn.deterministic = True

    # Setup logging format.
    logging.setup_logging(cfg, cfg.TRAIN.LOG_FILE)

    # Print config.
    if cfg.LOG_CONFIG_INFO:
        logger.info("Train with config:")
        logger.info(pprint.pformat(cfg))

    # Build the video model and print model statistics.
    model = build_model(cfg)
    logger.info("Model:\n{}".format(model))

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    model_bucket = None

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)

    # Load a checkpoint to resume training if applicable.
    start_epoch = cu.load_train_checkpoint(cfg, model, optimizer, model_bucket)

    # Create the video train and val loaders.
    train_loader = build_loader(cfg, "train")
    val_loader = build_loader(cfg, _selection_split(cfg)) if cfg.TRAIN.EVAL_PERIOD != 0 else None

    # Create meters.
    train_meter = TrainMeter(len(train_loader), cfg)
    val_meter = ValMeter(len(val_loader), cfg) if val_loader is not None else None

    # Perform the training loop.
    logger.info("Start epoch: {}".format(start_epoch + 1))

    assert (cfg.SOLVER.MAX_EPOCH - start_epoch) % cfg.TRAIN.NUM_FOLDS == 0, "Total training epochs should be divisible by cfg.TRAIN.NUM_FOLDS."

    cur_epoch = 0
    shuffle_dataset(train_loader, cur_epoch)

    _freeze_backbone(model, optimizer)

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        for name, param in model.named_parameters():
            logger.info('{}: {}'.format(name, param.requires_grad))

    num_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_total_param = sum(p.numel() for p in model.parameters())
    logger.info('Number of total parameters: {}, tunable parameters: {}'.format(num_total_param, num_param))

    train_epoch(train_loader, model, optimizer, train_meter, cur_epoch, cfg, val_meter, val_loader)
