#!/usr/bin/env python3
"""Fair apples-to-apples comparison runner supporting Track 1 (ViT) and Track 2 (Sparse ResNet)."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import torch.distributed as dist

from src.methods import METHOD_NAMES, RESNET_METHODS, VIT_METHODS
from src.utils import init_distributed, is_main_process
from src.utils.config import load_config
from train import run_training


def format_markdown_table(rows: List[Dict[str, Any]]) -> str:
    headers = [
        ("Method", "method"),
        ("Backbone", "backbone"),
        ("Params (M)", "trainable_params"),
        ("kNN@1 (%)", "knn_top1"),
        ("kNN@5 (%)", "knn_top5"),
        ("Linear@1 (%)", "linear_top1"),
        ("Online@1 (%)", "online_probe_top1"),
        ("Loss", "final_loss"),
        ("Time (s)", "train_time_s"),
    ]
    lines = [
        "| " + " | ".join(h[0] for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        vals = []
        for _, key in headers:
            v = r.get(key, "")
            if key == "trainable_params" and isinstance(v, (int, float)):
                vals.append(f"{v / 1e6:.2f}")
            elif isinstance(v, float):
                vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a strictly fair apples-to-apples JEPA benchmark.")
    parser.add_argument(
        "--track",
        type=str,
        default="vit",
        choices=("vit", "resnet"),
        help="Comparison track: 'vit' (7 ViT methods) or 'resnet' (4 Sparse ResNet methods)",
    )
    parser.add_argument("--methods", nargs="+", default=None, choices=METHOD_NAMES, help="Optional subset override")
    parser.add_argument("--dataset", type=str, default="cifar10", help="cifar10 | cifar100 | stl10 | imagenette | imagefolder | synthetic")
    parser.add_argument("--data-dir", type=str, default="./data_cache")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument(
        "--backbone",
        "--vit-backbone",
        dest="backbone",
        type=str,
        default=None,
        help="Shared backbone for the track (ViT: vit_tiny/small/base/large; ResNet: resnet18/34/50)",
    )
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--linear-epochs", type=int, default=50)
    parser.add_argument("--synthetic-samples", type=int, default=256)
    parser.add_argument("--output-dir", type=str, default="runs", help="Root directory for benchmark suites")
    parser.add_argument("--suite-name", type=str, default=None, help="Folder under output-dir to group all benchmark runs")
    parser.add_argument("--resume", action="store_true", help="Skip methods that already have saved results.json in suite-dir")
    args = parser.parse_args()

    if args.methods is not None:
        has_vit = any(m in VIT_METHODS for m in args.methods)
        has_resnet = any(m in RESNET_METHODS for m in args.methods)
        if has_vit and has_resnet:
            parser.error(
                "Do not mix ViT methods and ResNet methods in a single fair comparison table. "
                "Run `--track vit` and `--track resnet` separately."
            )
        track = "resnet" if has_resnet else "vit"
        methods = list(args.methods)
    else:
        track = args.track
        methods = list(VIT_METHODS if track == "vit" else RESNET_METHODS)

    backbone = args.backbone or ("vit_tiny" if track == "vit" else "resnet18")

    suite_name = args.suite_name or f"compare_{track}_{args.dataset}_{backbone}_ep{args.epochs}_s{args.seed}"
    suite_dir = Path(args.output_dir) / suite_name

    device_cfg = init_distributed(args.device, args.precision)
    if is_main_process():
        suite_dir.mkdir(parents=True, exist_ok=True)
    all_results: List[Dict[str, Any]] = []

    def _save_suite_report(rows: List[Dict[str, Any]]) -> str:
        md_table = format_markdown_table(rows)
        md_path = suite_dir / "comparison.md"
        with open(md_path, "w") as f:
            f.write(
                f"# Fair JEPA Comparison (`{track}` track | `{args.dataset}` | backbone=`{backbone}` | epochs={args.epochs} | seed={args.seed})\n\n"
            )
            f.write(md_table + "\n")
        csv_path = suite_dir / "comparison.csv"
        if rows:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        return md_table

    try:
        for method in methods:
            existing_res_path = suite_dir / method / "results.json"
            if args.resume and existing_res_path.exists():
                if is_main_process():
                    with open(existing_res_path, "r") as f:
                        res = json.load(f)
                    all_results.append(res)
                    _save_suite_report(all_results)
                    print(f"  [RESUME] Loaded existing results for {method} from {existing_res_path}")
                if device_cfg.distributed and dist.is_initialized():
                    dist.barrier()
                continue

            cfg = load_config(f"configs/{method}.yaml")
            cfg["seed"] = args.seed
            cfg["device"] = args.device
            cfg["precision"] = args.precision
            cfg["output_dir"] = str(suite_dir)
            cfg["exp_name"] = method

            cfg["data"]["dataset"] = args.dataset
            cfg["data"]["data_dir"] = args.data_dir
            cfg["data"]["batch_size"] = args.batch_size
            cfg["data"]["num_workers"] = args.num_workers
            cfg["data"]["synthetic_samples"] = args.synthetic_samples
            if args.img_size is not None:
                cfg["data"]["img_size"] = args.img_size

            cfg["model"]["backbone"] = backbone
            if args.patch_size is not None:
                cfg["model"]["patch_size"] = args.patch_size

            cfg["train"]["epochs"] = args.epochs
            cfg["train"]["lr"] = args.lr
            cfg["train"]["eval_every"] = args.eval_every
            cfg["eval"]["linear_epochs"] = args.linear_epochs

            res = run_training(cfg, device_cfg=device_cfg)
            if is_main_process():
                all_results.append(res)
                # Persist comparison report incrementally after each finished method
                _save_suite_report(all_results)

        if is_main_process() and all_results:
            md_table = _save_suite_report(all_results)
            print(f"\n================ FAIR JEPA COMPARISON ({track.upper()} TRACK) ================\n")
            print(md_table)
            print()
            print(f"Saved comparison report to:\n  - {suite_dir / 'comparison.md'}\n  - {suite_dir / 'comparison.csv'}")
    finally:
        if device_cfg.distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
