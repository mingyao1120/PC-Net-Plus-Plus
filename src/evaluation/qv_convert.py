from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_EVALUATOR_ROOT = Path(__file__).resolve().parent / "standalone_eval"


def load_official_evaluator(root=None):
    root = Path(root) if root is not None else DEFAULT_EVALUATOR_ROOT
    if str(root.parent) not in sys.path:
        sys.path.insert(0, str(root.parent))
    import standalone_eval.eval as module
    return module


def convert_records(records, num_clips=75, window_decimals=2):
    import torch
    import torch.nn.functional as functional

    submission = []
    for record in records:
        if "qid" not in record:
            raise ValueError("QV official evaluation requires qid in records")
        if "highlight_scores" in record:
            raw_saliency = torch.as_tensor(
                np.asarray(record["highlight_scores"]), dtype=torch.float32)
            saliency = functional.interpolate(
                raw_saliency.view(1, 1, -1), size=num_clips,
                mode="linear", align_corners=True).view(-1).sigmoid().tolist()
        else:
            curves = torch.as_tensor(
                np.asarray(record["gaussian_curves"]), dtype=torch.float32)
            saliency = functional.interpolate(
                curves.max(dim=0).values.view(1, 1, -1), size=num_clips,
                mode="linear", align_corners=True).view(-1).sigmoid().tolist()
        def boundary(value):
            value = float(value)
            return round(value, window_decimals) if window_decimals is not None else value

        submission.append({
            "qid": int(record["qid"]),
            "vid": record["vid"],
            "pred_relevant_windows": [
                [boundary(w[0]), boundary(w[1]), float(w[2])] if len(w) > 2
                else [boundary(w[0]), boundary(w[1]), 0.0]
                for w in record["pred_windows"]],
            "pred_saliency_scores": saliency,
        })
    return submission


def official_qv_metrics(records, gt_jsonl, evaluator_root=None, match_number=True):
    submission = convert_records(records)
    gt = [json.loads(line) for line in
          Path(gt_jsonl).read_text(encoding="utf8").splitlines() if line.strip()]
    module = load_official_evaluator(evaluator_root)
    eval_metrics = module.eval_submission(
        submission, gt, verbose=False, match_number=match_number)

    metrics = {}
    mr = eval_metrics.get("full", {}).get("MR-mAP", {})
    if mr:
        metrics["MR-mAP@0.5"] = float(mr["0.5"])
        metrics["MR-mAP@0.75"] = float(mr["0.75"])
        metrics["MR-full-mAP"] = float(mr["average"])
        metrics["MR-mAP"] = float(mr["average"])
        metrics["MR-mAP-composite"] = (
            0.5 * float(mr["average"])
            + 0.25 * float(mr["0.5"])
            + 0.25 * float(mr["0.75"]))
        for name, block in (("short", "MR-short-mAP"), ("middle", "MR-middle-mAP"),
                            ("long", "MR-long-mAP")):
            if name in eval_metrics:
                metrics[block] = float(eval_metrics[name]["MR-mAP"]["average"])
        r1 = eval_metrics["full"].get("MR-R1", {})
        if r1:
            if "0.3" in r1:
                metrics["MR-full-R1@0.3"] = float(r1["0.3"])
            metrics["MR-full-R1@0.5"] = float(r1["0.5"])
            metrics["MR-full-R1@0.7"] = float(r1["0.7"])
    for name, value in eval_metrics.items():
        if name.startswith("HL-min-"):
            tag = name[len("HL-min-"):]
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    metrics[f"HD-{tag}-{sub_key}"] = float(sub_value)
            else:
                metrics[f"HD-{tag}"] = float(value)
    return metrics
