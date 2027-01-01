#!/usr/bin/env python3
"""Unified training & fair evaluation entrypoint for 1-view Masked ViT JEPA methods."""

import argparse
from pathlib import Path
import time
from typing import Any, Dict, Optional
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from src.data import (
    build_dataloaders,
    build_eval_transform,
    build_jepa_train_transform,
)
from src.evaluation import (
    OnlineLinearProbe,
    evaluate_knn,
    evaluate_linear_probe,
    evaluate_online_probe,
    extract_dataset_features,
)
from src.methods import METHOD_NAMES, build_method
from src.utils import (
    CosineLRSchedule,
    CosineWDSchedule,
    DeviceConfig,
    ExperimentLogger,
    autocast_context,
    init_distributed,
    is_main_process,
    make_grad_scaler,
    seed_everything,
    split_weight_decay_params,
)
from src.utils.config import load_config, resolve_auto_fields


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a JEPA method under the unified fair benchmark.")
    parser.add_argument("--config", type=str, default=None, help="Path to method YAML config (e.g. configs/ijepa.yaml)")
    parser.add_argument("--method", type=str, default=None, choices=METHOD_NAMES, help="Shorthand to pick configs/<method>.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="cifar10 | cifar100 | stl10 | imagenette | imagefolder | synthetic")
    parser.add_argument("--data-dir", type=str, default=None, help="Dataset cache or ImageFolder root")
    parser.add_argument("--img-size", type=int, default=None, help="Override image resolution")
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone (ViT: vit_tiny/small/base/large; ResNet: resnet18/34/50)")
    parser.add_argument("--patch-size", type=int, default=None, help="Override ViT patch size")
    parser.add_argument("--num-registers", type=int, default=None, help="Number of [CLS]/register tokens (default: 0 for baselines, 1 for res_jepa)")
    parser.add_argument("--epochs", type=int, default=None, help="Pretraining epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Pretraining batch size")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="auto | cuda | mps | cpu")
    parser.add_argument("--precision", type=str, default=None, help="auto | fp32 | bf16 | fp16")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker processes")
    parser.add_argument("--eval-every", type=int, default=None, help="Run periodic k-NN every N epochs")
    parser.add_argument("--linear-epochs", type=int, default=None, help="Offline linear probing epochs")
    parser.add_argument("--output-dir", type=str, default=None, help="Root output directory for runs")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment subdirectory name")
    parser.add_argument("--pkt-beta", type=float, default=None, help="Override PKT weight beta (for pijepa)")
    parser.add_argument("--res-fusion", type=str, default=None, choices=("add", "concat"), help="Residual fusion mode for res_jepa")
    parser.add_argument("--res-predictor", type=str, default=None, choices=("transformer", "mlp"), help="Stage predictor type for res_jepa")
    parser.add_argument("--res-stages", type=int, default=None, help="Number of progressive stages K for res_jepa (context grows k/K: e.g. 4->25-50-75-100%, 5->20-40-60-80-100%)")
    parser.add_argument("--res-encoder-mode", type=str, default=None, choices=("split", "loop"), help="Encoder execution mode for res_jepa ('split' stage-wise 1x pass | 'loop' backbone-agnostic full-encoder loop)")
    parser.add_argument("--synthetic-samples", type=int, default=None, help="Sample count when dataset=synthetic")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging")
    return parser


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.dataset is not None:
        cfg["data"]["dataset"] = args.dataset
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.img_size is not None:
        cfg["data"]["img_size"] = args.img_size
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.patch_size is not None:
        cfg["model"]["patch_size"] = args.patch_size
    if args.num_registers is not None:
        cfg["model"]["num_register_tokens"] = args.num_registers
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device is not None:
        cfg["device"] = args.device
    if args.precision is not None:
        cfg["precision"] = args.precision
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.eval_every is not None:
        cfg["train"]["eval_every"] = args.eval_every
    if args.linear_epochs is not None:
        cfg["eval"]["linear_epochs"] = args.linear_epochs
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name
    if args.pkt_beta is not None:
        cfg.setdefault("pkt", {})["beta"] = args.pkt_beta
    if args.res_fusion is not None:
        cfg.setdefault("res_jepa", {})["fusion_mode"] = args.res_fusion
    if args.res_predictor is not None:
        cfg.setdefault("res_jepa", {})["predictor_type"] = args.res_predictor
    if args.res_stages is not None:
        cfg.setdefault("res_jepa", {})["num_stages"] = int(args.res_stages)
    if args.res_encoder_mode is not None:
        cfg.setdefault("res_jepa", {})["encoder_mode"] = args.res_encoder_mode
    if args.synthetic_samples is not None:
        cfg["data"]["synthetic_samples"] = args.synthetic_samples
    if args.tensorboard:
        cfg["use_tensorboard"] = True
    return cfg


def save_checkpoint(path: Path, raw_model, probe, optimizer, epoch: int, cfg: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    payload = {
        "epoch": epoch,
        "method": cfg["method"],
        "config": cfg,
        "model_state": raw_model.state_dict(),
        "probe_state": probe.state_dict() if probe is not None else None,
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, path)


def run_training(cfg: Dict[str, Any], device_cfg: Optional[DeviceConfig] = None) -> Dict[str, Any]:
    cfg = resolve_auto_fields(cfg)
    if device_cfg is None:
        device_cfg = init_distributed(cfg.get("device", "auto"), cfg.get("precision", "auto"))

    seed_everything(int(cfg["seed"]) + device_cfg.rank)

    # Build method
    raw_model = build_method(cfg).to(device_cfg.device)
    param_counts = raw_model.count_parameters()

    # Shared single-view minimal augmentation + identical eval transform for all methods
    data_cfg = cfg["data"]
    pretrain_tf = build_jepa_train_transform(
        img_size=data_cfg["img_size"],
        dataset_name=data_cfg["dataset"],
        crop_scale=tuple(data_cfg.get("crop_scale", (0.3, 1.0))),
        horizontal_flip=bool(data_cfg.get("horizontal_flip", True)),
        color_jitter=float(data_cfg.get("color_jitter", 0.0)),
    )
    eval_tf = build_eval_transform(img_size=data_cfg["img_size"], dataset_name=data_cfg["dataset"])

    bundle = build_dataloaders(
        dataset_name=data_cfg["dataset"],
        data_dir=data_cfg["data_dir"],
        img_size=data_cfg["img_size"],
        batch_size=int(data_cfg["batch_size"]),
        eval_batch_size=int(data_cfg.get("eval_batch_size", 256)),
        num_workers=int(data_cfg.get("num_workers", 4)),
        pretrain_transform=pretrain_tf,
        eval_transform=eval_tf,
        device_cfg=device_cfg,
        collate_fn=raw_model.build_collate_fn(),
        seed=int(cfg["seed"]),
        synthetic_samples=int(data_cfg.get("synthetic_samples", 256)),
    )

    model = (
        DDP(raw_model, device_ids=[device_cfg.local_rank] if device_cfg.device.type == "cuda" else None)
        if device_cfg.distributed
        else raw_model
    )

    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]

    # Optional online probe (detached, zero gradient to SSL encoder)
    probe = None
    probe_opt = None
    if bool(train_cfg.get("online_probe", True)):
        probe = OnlineLinearProbe(raw_model.feature_dim, bundle.num_classes).to(device_cfg.device)
        probe_opt = torch.optim.AdamW(
            probe.parameters(),
            lr=float(train_cfg.get("online_probe_lr", 1e-3)),
            weight_decay=1e-6,
        )

    param_groups = split_weight_decay_params(
        raw_model.get_trainable_named_parameters(),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    optimizer = torch.optim.AdamW(param_groups, lr=float(train_cfg["lr"]))

    epochs = int(train_cfg["epochs"])
    steps_per_epoch = max(1, len(bundle.pretrain_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(total_steps // 2, int(train_cfg.get("warmup_epochs", 10)) * steps_per_epoch)

    ref_lr = float(train_cfg["lr"])
    raw_start_lr = train_cfg.get("start_lr", "auto")
    start_lr = ref_lr * 0.1 if raw_start_lr in (None, "auto") else min(float(raw_start_lr), ref_lr)
    final_lr = min(float(train_cfg.get("final_lr", 1e-6)), ref_lr)

    lr_scheduler = CosineLRSchedule(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        start_lr=start_lr,
        ref_lr=ref_lr,
        total_steps=total_steps,
        final_lr=final_lr,
    )
    wd_scheduler = CosineWDSchedule(
        optimizer=optimizer,
        ref_wd=float(train_cfg["weight_decay"]),
        final_wd=float(train_cfg.get("final_weight_decay", train_cfg["weight_decay"])),
        total_steps=total_steps,
    )
    scaler = make_grad_scaler(device_cfg.device, device_cfg.precision)
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    exp_name = cfg.get("exp_name") or f"{cfg['method']}_{data_cfg['dataset']}_{cfg['model']['backbone']}_s{cfg['seed']}"
    run_dir = Path(cfg.get("output_dir", "runs")) / exp_name
    logger = ExperimentLogger(str(run_dir), cfg, use_tensorboard=bool(cfg.get("use_tensorboard", False))) if is_main_process() else None

    if is_main_process():
        print(
            f"\n[{cfg['method'].upper()}] dataset={data_cfg['dataset']} ({data_cfg['img_size']}px) | "
            f"backbone={cfg['model']['backbone']} | params={param_counts['trainable_params']/1e6:.2f}M trainable "
            f"({param_counts['total_params']/1e6:.2f}M total) | device={device_cfg.device} ({device_cfg.precision})"
        )

    best_knn = -1.0
    global_step = 0
    t_start = time.perf_counter()
    eval_every = max(1, int(train_cfg.get("eval_every", 10)))
    save_every = max(1, int(train_cfg.get("save_every", 25)))
    cached_final_eval = None

    for epoch in range(1, epochs + 1):
        if bundle.pretrain_sampler is not None:
            bundle.pretrain_sampler.set_epoch(epoch)

        model.train()
        if probe is not None:
            probe.train()

        epoch_start = time.perf_counter()
        metric_sums: Dict[str, float] = {}
        metric_counts: Dict[str, int] = {}

        iterator = bundle.pretrain_loader
        if is_main_process():
            iterator = tqdm(iterator, desc=f"{cfg['method']} E{epoch:03d}/{epochs:03d}", leave=False)

        for batch in iterator:
            global_step += 1
            lr_val = lr_scheduler.step()
            wd_scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device_cfg.device, device_cfg.precision):
                loss, batch_metrics, probe_feats, labels = model(batch, device_cfg.device)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            raw_model.on_step_end(global_step, total_steps)

            # Detached online linear probe update (skip unlabeled samples such as STL-10 label=-1)
            if probe is not None and probe_opt is not None:
                valid = labels >= 0
                if valid.any():
                    probe_opt.zero_grad(set_to_none=True)
                    probe_logits = probe(probe_feats[valid].float())
                    probe_loss = F.cross_entropy(probe_logits, labels[valid])
                    probe_loss.backward()
                    probe_opt.step()
                    batch_metrics["online_probe_loss"] = float(probe_loss.detach().item())

            for k, v in batch_metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + float(v)
                metric_counts[k] = metric_counts.get(k, 0) + 1

        epoch_time = time.perf_counter() - epoch_start
        epoch_metrics = {k: v / max(1, metric_counts[k]) for k, v in metric_sums.items()}
        epoch_metrics["lr"] = lr_val
        epoch_metrics["epoch_time_s"] = round(epoch_time, 2)

        # Periodic evaluation on main process
        if is_main_process() and (epoch % eval_every == 0 or epoch == epochs):
            if probe is not None:
                epoch_metrics.update(
                    evaluate_online_probe(raw_model, probe, bundle.eval_val_loader, device_cfg.device, device_cfg.precision)
                )
            tr_f, tr_y = extract_dataset_features(raw_model, bundle.eval_train_loader, device_cfg.device, device_cfg.precision)
            va_f, va_y = extract_dataset_features(raw_model, bundle.eval_val_loader, device_cfg.device, device_cfg.precision)
            knn_res = evaluate_knn(
                tr_f,
                tr_y,
                va_f,
                va_y,
                num_classes=bundle.num_classes,
                k=int(eval_cfg.get("knn_k", 20)),
                temperature=float(eval_cfg.get("knn_temperature", 0.07)),
                device=device_cfg.device,
            )
            epoch_metrics.update(knn_res)

            if knn_res["knn_top1"] >= best_knn:
                best_knn = knn_res["knn_top1"]
                save_checkpoint(run_dir / "best.pt", raw_model, probe, optimizer, epoch, cfg, epoch_metrics)

            if epoch == epochs:
                cached_final_eval = (tr_f, tr_y, va_f, va_y, knn_res, epoch_metrics.get("online_probe_top1", 0.0))

            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | loss={epoch_metrics['loss']:.4f} | "
                f"kNN@1={knn_res['knn_top1']:.2f}% | "
                f"online={epoch_metrics.get('online_probe_top1', 0.0):.2f}% | {epoch_time:.1f}s"
            )

        if is_main_process():
            logger.log_epoch(epoch, epoch_metrics)
            if epoch % save_every == 0 or epoch == epochs:
                save_checkpoint(run_dir / "last.pt", raw_model, probe, optimizer, epoch, cfg, epoch_metrics)

    total_train_time = time.perf_counter() - t_start

    # Final standardized offline evaluation (reusing epoch-end extracted features to avoid duplicate pass)
    final_results: Dict[str, Any] = {}
    if is_main_process():
        if cached_final_eval is not None:
            tr_f, tr_y, va_f, va_y, knn_final, online_top1 = cached_final_eval
            online_final = {"online_probe_top1": online_top1}
        else:
            tr_f, tr_y = extract_dataset_features(raw_model, bundle.eval_train_loader, device_cfg.device, device_cfg.precision)
            va_f, va_y = extract_dataset_features(raw_model, bundle.eval_val_loader, device_cfg.device, device_cfg.precision)
            knn_final = evaluate_knn(
                tr_f,
                tr_y,
                va_f,
                va_y,
                num_classes=bundle.num_classes,
                k=int(eval_cfg.get("knn_k", 20)),
                temperature=float(eval_cfg.get("knn_temperature", 0.07)),
                device=device_cfg.device,
            )
            online_final = (
                evaluate_online_probe(raw_model, probe, bundle.eval_val_loader, device_cfg.device, device_cfg.precision)
                if probe is not None
                else {"online_probe_top1": 0.0}
            )

        lin_final = evaluate_linear_probe(
            tr_f,
            tr_y,
            va_f,
            va_y,
            num_classes=bundle.num_classes,
            device=device_cfg.device,
            epochs=int(eval_cfg.get("linear_epochs", 50)),
            batch_size=int(eval_cfg.get("linear_batch_size", 256)),
            lr=float(eval_cfg.get("linear_lr", 1e-3)),
            weight_decay=float(eval_cfg.get("linear_weight_decay", 1e-4)),
            seed=int(cfg["seed"]),
        )

        final_results = {
            "method": cfg["method"],
            "dataset": data_cfg["dataset"],
            "img_size": data_cfg["img_size"],
            "backbone": cfg["model"]["backbone"],
            "seed": int(cfg["seed"]),
            "epochs": epochs,
            "batch_size": int(data_cfg["batch_size"]),
            "feature_dim": raw_model.feature_dim,
            "trainable_params": param_counts["trainable_params"],
            "total_params": param_counts["total_params"],
            "train_time_s": round(total_train_time, 2),
            "sec_per_epoch": round(total_train_time / max(1, epochs), 2),
            "final_loss": round(epoch_metrics["loss"], 5),
            "online_probe_top1": round(online_final["online_probe_top1"], 2),
            "knn_top1": round(knn_final["knn_top1"], 2),
            "knn_top5": round(knn_final["knn_top5"], 2),
            "linear_top1": round(lin_final["linear_top1"], 2),
            "linear_top5": round(lin_final["linear_top5"], 2),
            "run_dir": str(run_dir),
        }
        logger.save_results(final_results)
        logger.close()
        print(
            f"  [DONE {cfg['method'].upper()}] kNN@1={final_results['knn_top1']:.2f}% | "
            f"Linear@1={final_results['linear_top1']:.2f}% | "
            f"Time={final_results['train_time_s']:.1f}s -> {run_dir}"
        )

    if device_cfg.distributed and dist.is_initialized():
        dist.barrier()

    return final_results


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config_path = args.config
    if config_path is None:
        if args.method is None:
            parser.error(f"Provide either --config configs/<method>.yaml or --method {METHOD_NAMES}.")
        config_path = f"configs/{args.method}.yaml"

    cfg = load_config(config_path)
    cfg = apply_cli_overrides(cfg, args)

    device_cfg = init_distributed(cfg.get("device", "auto"), cfg.get("precision", "auto"))
    try:
        run_training(cfg, device_cfg=device_cfg)
    finally:
        if device_cfg.distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
