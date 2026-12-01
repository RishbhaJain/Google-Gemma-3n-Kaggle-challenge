"""Fail-closed provenance for validation-based checkpoint selection."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

CHECKPOINT_NAME = re.compile(r"^checkpoint-(\d+)$")
SELECTION_FIELDS = {
    "metric",
    "greater_is_better",
    "selected_checkpoint",
    "selected_step",
    "selected_validation_loss",
    "evaluations",
}


def _finite_loss(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuntimeError(f"{field} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise RuntimeError(f"{field} must be finite")
    return value


def validate_model_selection_summary(summary: Any) -> dict[str, object]:
    """Validate that the selected checkpoint is the lowest-loss evaluation."""
    if not isinstance(summary, dict):
        raise RuntimeError("Model selection evidence must be an object")
    if set(summary) != SELECTION_FIELDS:
        raise RuntimeError("Model selection evidence does not match the required contract")
    if summary["metric"] != "eval_loss" or summary["greater_is_better"] is not False:
        raise RuntimeError("Model selection must minimize eval_loss")

    checkpoint = summary["selected_checkpoint"]
    if not isinstance(checkpoint, str):
        raise RuntimeError("Selected checkpoint must be a checkpoint name")
    match = CHECKPOINT_NAME.fullmatch(checkpoint)
    if match is None:
        raise RuntimeError(f"Selected checkpoint has an unexpected name: {checkpoint!r}")
    selected_step = summary["selected_step"]
    if type(selected_step) is not int or selected_step < 1:
        raise RuntimeError("Selected checkpoint step must be a positive integer")
    if int(match.group(1)) != selected_step:
        raise RuntimeError("Selected checkpoint name and step do not match")
    selected_loss = _finite_loss(summary["selected_validation_loss"], "Selected validation loss")

    evaluations = summary["evaluations"]
    if not isinstance(evaluations, list) or not evaluations:
        raise RuntimeError("Model selection evidence has no validation-loss evaluations")
    validated_evaluations = []
    seen_steps = set()
    for record in evaluations:
        if not isinstance(record, dict) or set(record) != {"step", "eval_loss"}:
            raise RuntimeError("Validation trace record does not match the required contract")
        step = record["step"]
        if type(step) is not int or step < 1 or step in seen_steps:
            raise RuntimeError("Validation trace steps must be unique positive integers")
        seen_steps.add(step)
        validated_evaluations.append(
            {"step": step, "eval_loss": _finite_loss(record["eval_loss"], "Validation loss")}
        )

    minimum_loss = min(record["eval_loss"] for record in validated_evaluations)
    selected_records = [
        record for record in validated_evaluations if record["step"] == selected_step
    ]
    if len(selected_records) != 1 or not math.isclose(
        selected_records[0]["eval_loss"], selected_loss, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise RuntimeError("Selected checkpoint does not match its validation trace record")
    if not math.isclose(selected_loss, minimum_loss, rel_tol=1e-9, abs_tol=1e-12):
        raise RuntimeError("Selected checkpoint is not the lowest recorded validation loss")

    return {
        "metric": "eval_loss",
        "greater_is_better": False,
        "selected_checkpoint": checkpoint,
        "selected_step": selected_step,
        "selected_validation_loss": selected_loss,
        "evaluations": validated_evaluations,
    }


def build_model_selection_summary(trainer_state: Any) -> dict[str, object]:
    """Build validated selection evidence from a completed trainer state."""
    checkpoint = getattr(trainer_state, "best_model_checkpoint", None)
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise RuntimeError("Trainer state has no best validation checkpoint")
    checkpoint_name = Path(checkpoint).name
    match = CHECKPOINT_NAME.fullmatch(checkpoint_name)
    if match is None:
        raise RuntimeError(f"Selected checkpoint has an unexpected name: {checkpoint_name!r}")

    history = getattr(trainer_state, "log_history", None)
    if not isinstance(history, list):
        raise RuntimeError("Trainer state has no validation history")
    evaluations = [
        {"step": record.get("step"), "eval_loss": record["eval_loss"]}
        for record in history
        if isinstance(record, dict) and "eval_loss" in record
    ]
    return validate_model_selection_summary(
        {
            "metric": "eval_loss",
            "greater_is_better": False,
            "selected_checkpoint": checkpoint_name,
            "selected_step": int(match.group(1)),
            "selected_validation_loss": getattr(trainer_state, "best_metric", None),
            "evaluations": evaluations,
        }
    )


def validate_training_model_selection(summary_path: Path) -> dict[str, object]:
    """Require valid selection evidence before evaluating a saved adapter."""
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read training summary: {summary_path}") from exc
    if not isinstance(summary, dict):
        raise RuntimeError("Training summary must be an object")
    return validate_model_selection_summary(summary.get("model_selection"))
