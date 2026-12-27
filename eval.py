#!/usr/bin/env python3
"""Standalone fair evaluation (k-NN + Offline Linear Probing) for any saved JEPA checkpoint."""

import argparse
import json
from pathlib import Path
import torch

from src.data import build_dataloaders, build_eval_transform
from src.evaluation import evaluate_knn, evaluate_linear_probe, extract_dataset_features
from src.methods import build_method
from src.utils import init_distributed, seed_everything
from src.utils.config import resolve_auto_fields


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a pretrained JEPA checkpoint (same-domain or transfer).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--dataset", type=str, default=None, help="Optional transfer dataset override (e.g. cifar100, stl10)")
    parser.add_argument("--data-dir", type=str, default=None, help="Dataset cache or ImageFolder root")
    parser.add_argument("--img-size", type=int, default=None, help="Override eval image resolution")
    parser.add_argument("--batch-size", type=int, default=256, help="Feature extraction batch size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--knn-temperature", type=float, default=0.07)
    parser.add_argument("--linear-epochs", type=int, default=50)
    parser.add_argument("--linear-lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = resolve_auto_fields(ckpt["config"])

    device_cfg = init_distributed(args.device, args.precision)
    seed_everything(args.seed)

    model = build_method(cfg).to(device_cfg.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    eval_dataset = args.dataset or cfg["data"]["dataset"]
    eval_data_dir = args.data_dir or cfg["data"]["data_dir"]
    eval_img_size = args.img_size or cfg["data"]["img_size"]

    eval_tf = build_eval_transform(img_size=eval_img_size, dataset_name=eval_dataset)
    bundle = build_dataloaders(
        dataset_name=eval_dataset,
        data_dir=eval_data_dir,
        img_size=eval_img_size,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        pretrain_transform=eval_tf,
        eval_transform=eval_tf,
        device_cfg=device_cfg,
        seed=args.seed,
        synthetic_samples=int(cfg["data"].get("synthetic_samples", 256)),
    )

    tr_f, tr_y = extract_dataset_features(model, bundle.eval_train_loader, device_cfg.device, device_cfg.precision)
    va_f, va_y = extract_dataset_features(model, bundle.eval_val_loader, device_cfg.device, device_cfg.precision)

    knn_res = evaluate_knn(
        tr_f, tr_y, va_f, va_y, num_classes=bundle.num_classes, k=args.knn_k, temperature=args.knn_temperature, device=device_cfg.device
    )
    lin_res = evaluate_linear_probe(
        tr_f,
        tr_y,
        va_f,
        va_y,
        num_classes=bundle.num_classes,
        device=device_cfg.device,
        epochs=args.linear_epochs,
        lr=args.linear_lr,
        seed=args.seed,
    )

    out = {
        "checkpoint": args.checkpoint,
        "method": cfg["method"],
        "backbone": cfg["model"]["backbone"],
        "pretrain_dataset": cfg["data"]["dataset"],
        "eval_dataset": eval_dataset,
        "eval_img_size": eval_img_size,
        **{k: round(v, 2) for k, v in knn_res.items()},
        **{k: round(v, 2) for k, v in lin_res.items()},
    }
    print(json.dumps(out, indent=2))

    out_path = Path(args.checkpoint).parent / f"eval_{eval_dataset}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
