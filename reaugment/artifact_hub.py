import json
import os
import shutil
from typing import Dict, List, Optional


def _find_first_file(root: str, filename: str) -> Optional[str]:
    if not os.path.exists(root):
        return None
    for cur_root, _, files in os.walk(root):
        if filename in files:
            return os.path.join(cur_root, filename)
    return None


def prune_reaugment_artifacts(final_reaug_dir: str, dataset_name: str) -> List[str]:
    """
    Keep only core ReAugment artifacts under final_reaug_dir:
    - forecast_reaugment_best.pth
    - vmae_stage_c_grpo.pth
    - augmented_samples.pt
    """
    keep_rel = {
        os.path.join(dataset_name, "forecast_reaugment_best.pth"),
        os.path.join(dataset_name, "vmae_stage_c_grpo.pth"),
        os.path.join(dataset_name, "augmented_samples.pt"),
    }
    kept: List[str] = []

    if not os.path.exists(final_reaug_dir):
        return kept

    for root, _, files in os.walk(final_reaug_dir):
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, final_reaug_dir)
            if rel in keep_rel:
                kept.append(full)
                continue
            if fn.endswith(".pth") or fn.endswith(".pt"):
                os.remove(full)
    return sorted(kept)


def _safe_copy(src: Optional[str], dst: str) -> Optional[str]:
    if not src or not os.path.exists(src):
        return None
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def build_public_artifact_bundle(
    dataset_name: str,
    few_shot_ratio: Optional[float],
    noaug_root: str,
    reaugment_root: str,
    asset_root: str,
    extra_meta: Optional[Dict[str, object]] = None,
    few_shot_train_points: Optional[int] = None,
) -> Dict[str, object]:
    """
    Collect and standardize key assets into:
      <asset_root>/<dataset_name>/
        checkpoints/
        data/
        results/
        meta/
    """
    dataset_root = os.path.join(asset_root, dataset_name)
    ckpt_root = os.path.join(dataset_root, "checkpoints")
    data_root = os.path.join(dataset_root, "data")
    result_root = os.path.join(dataset_root, "results")
    meta_root = os.path.join(dataset_root, "meta")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(result_root, exist_ok=True)
    os.makedirs(meta_root, exist_ok=True)

    src_paths = {
        "predictor_noaug_ckpt": _find_first_file(noaug_root, "forecast_noaug_best.pth"),
        "reaugment_generator_ckpt": _find_first_file(reaugment_root, "vmae_stage_c_grpo.pth"),
        "augmented_data": _find_first_file(reaugment_root, "augmented_samples.pt"),
        "predictor_reaugment_ckpt": _find_first_file(reaugment_root, "forecast_reaugment_best.pth"),
        "noaug_result": _find_first_file(noaug_root, "result_no_augmentation.json"),
        "reaugment_result": _find_first_file(reaugment_root, "result_reaugment.json"),
    }

    dst_paths = {
        "predictor_noaug_ckpt": _safe_copy(
            src_paths["predictor_noaug_ckpt"],
            os.path.join(ckpt_root, "predictor_noaug_best.pth"),
        ),
        "reaugment_generator_ckpt": _safe_copy(
            src_paths["reaugment_generator_ckpt"],
            os.path.join(ckpt_root, "reaugment_generator_best.pth"),
        ),
        "augmented_data": _safe_copy(
            src_paths["augmented_data"],
            os.path.join(data_root, "augmented_samples.pt"),
        ),
        "predictor_reaugment_ckpt": _safe_copy(
            src_paths["predictor_reaugment_ckpt"],
            os.path.join(ckpt_root, "predictor_reaugment_best.pth"),
        ),
        "noaug_result": _safe_copy(
            src_paths["noaug_result"],
            os.path.join(result_root, "result_no_augmentation.json"),
        ),
        "reaugment_result": _safe_copy(
            src_paths["reaugment_result"],
            os.path.join(result_root, "result_reaugment.json"),
        ),
    }

    missing_keys = [k for k, v in dst_paths.items() if v is None]
    manifest: Dict[str, object] = {
        "dataset": dataset_name,
        "few_shot_ratio_selected": few_shot_ratio,
        "few_shot_train_points": few_shot_train_points,
        "source_roots": {
            "noaug_root": noaug_root,
            "reaugment_root": reaugment_root,
        },
        "source_paths": src_paths,
        "managed_paths": dst_paths,
        "missing_items": missing_keys,
    }
    if extra_meta:
        manifest["extra_meta"] = extra_meta

    manifest_path = os.path.join(meta_root, "artifact_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    public_summary = {
        "dataset": dataset_name,
        "few_shot_ratio_selected": few_shot_ratio,
        "few_shot_train_points": few_shot_train_points,
        "managed_paths": dst_paths,
        "missing_items": missing_keys,
    }
    public_summary_path = os.path.join(meta_root, "public_summary.json")
    with open(public_summary_path, "w", encoding="utf-8") as f:
        json.dump(public_summary, f, ensure_ascii=False, indent=2)

    manifest["manifest_path"] = manifest_path
    manifest["public_summary_path"] = public_summary_path
    return manifest
