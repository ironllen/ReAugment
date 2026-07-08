import argparse
import json
import os
from dataclasses import replace
from typing import Dict, List

import torch

from reaugment.artifact_hub import build_public_artifact_bundle, prune_reaugment_artifacts
from reaugment.pipeline import DEFAULT_DATASETS, ReAugmentConfig, ReAugmentPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run ReAugment experiments.")
    parser.add_argument("--datasets", type=str, default="ETTh1")
    parser.add_argument("--mode", type=str, default="compare", choices=["noaug", "reaugment", "compare"])
    parser.add_argument("--config", type=str, default="./configs/reaugment_config.json")
    parser.add_argument("--work_root", type=str, default="./reaugment_runs")
    parser.add_argument("--asset_root", type=str, default="./reaugment_assets")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--allow_cpu_fallback", action="store_true")
    return parser.parse_args()


def load_json(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(allow_cpu_fallback: bool) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if allow_cpu_fallback:
        return "cpu"
    raise RuntimeError("CUDA is unavailable. Use a GPU machine or pass --allow_cpu_fallback.")


def parse_datasets(spec: str, available: List[str]) -> List[str]:
    if spec.strip().lower() == "all":
        return available
    names = [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [x for x in names if x not in available]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}. Available: {available}")
    return names


def build_config(
    dataset: str,
    config_bank: Dict[str, object],
    args: argparse.Namespace,
    device: str,
) -> ReAugmentConfig:
    cfg_values = dict(config_bank.get("defaults", {}))
    cfg_values.update(config_bank["datasets"][dataset].get("config", {}))
    if args.seed is not None:
        cfg_values["seed"] = args.seed
    cfg_values.update(
        {
            "device": device,
            "num_workers": args.num_workers,
            "work_dir": args.work_root,
        }
    )
    return ReAugmentConfig(**cfg_values)


def build_preset(dataset: str, config_bank: Dict[str, object]):
    preset = DEFAULT_DATASETS[dataset]
    preset_values = config_bank["datasets"][dataset].get("preset", {})
    return replace(preset, **preset_values)


def run_dataset(
    dataset: str,
    config_bank: Dict[str, object],
    args: argparse.Namespace,
    device: str,
) -> Dict[str, object]:
    preset = build_preset(dataset, config_bank)
    base_cfg = build_config(dataset, config_bank, args, device)
    dataset_root = os.path.join(args.work_root, dataset)
    noaug_root = os.path.join(dataset_root, "noaug")
    reaugment_root = os.path.join(dataset_root, "reaugment")

    output: Dict[str, object] = {
        "dataset": dataset,
        "mode": args.mode,
        "results": {},
    }

    if args.mode in {"noaug", "compare"}:
        cfg = replace(base_cfg, work_dir=noaug_root)
        runner = ReAugmentPipeline(cfg, replace(preset))
        output["results"]["noaug"] = runner.run_no_augmentation()

    if args.mode in {"reaugment", "compare"}:
        cfg = replace(base_cfg, work_dir=reaugment_root)
        runner = ReAugmentPipeline(cfg, replace(preset))
        output["results"]["reaugment"] = runner.run()
        output["kept_artifacts"] = prune_reaugment_artifacts(reaugment_root, dataset)

    if args.mode == "compare":
        manifest = build_public_artifact_bundle(
            dataset_name=dataset,
            few_shot_ratio=base_cfg.few_shot_ratio,
            few_shot_train_points=base_cfg.few_shot_train_points,
            noaug_root=noaug_root,
            reaugment_root=reaugment_root,
            asset_root=args.asset_root,
            extra_meta={"script": "run_reaugment.py", "mode": args.mode},
        )
        output["artifact_manifest"] = manifest["manifest_path"]
        output["missing_items"] = manifest["missing_items"]

    return output


def main() -> None:
    args = parse_args()
    device = resolve_device(args.allow_cpu_fallback)
    config_bank = load_json(args.config)
    datasets = parse_datasets(args.datasets, sorted(config_bank["datasets"].keys()))

    summary: Dict[str, object] = {
        "device": device,
        "config": os.path.abspath(args.config),
        "work_root": os.path.abspath(args.work_root),
        "asset_root": os.path.abspath(args.asset_root),
        "datasets": {},
    }
    for dataset in datasets:
        print(f"\n================ {dataset}: {args.mode} ================")
        summary["datasets"][dataset] = run_dataset(dataset, config_bank, args, device)

    os.makedirs(args.work_root, exist_ok=True)
    summary_path = os.path.join(args.work_root, "reaugment_run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
