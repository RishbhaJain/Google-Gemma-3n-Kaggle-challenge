#!/usr/bin/env python3
"""Compare the base model and QLoRA adapter on the untouched test split."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma_experiment.config import load_config
from gemma_experiment.data import read_jsonl
from gemma_experiment.integrity import (
    build_completion_encoding,
    validate_adapter_artifact,
    validate_adapter_base_revision,
    validate_artifact_config,
    validate_model_revision,
    validate_split_checksum,
)
from gemma_experiment.metrics import (
    exact_match,
    paired_bootstrap_delta,
    paired_bootstrap_rate_ratio,
    paired_bootstrap_statistic_delta,
    paired_slice_deltas,
    paired_weighted_bootstrap_delta,
    paired_weighted_slice_deltas,
    percentile,
    perplexity,
    summarize_generations,
    token_f1,
    token_sequence_health,
)
from gemma_experiment.provenance import (
    capture_runtime_environment,
    validate_runtime_environment_alignment,
)
from gemma_experiment.selection import validate_training_model_selection

LENGTH_SLICE_BOUNDARIES = {
    "original_prompt_tokens": [128, 256, 512],
    "completion_tokens": [64, 128, 256],
}

RESULT_SCHEMA_VERSION = 4
GENERATION_SLICE_METRICS = {
    "exact_match": False,
    "token_f1": False,
    "latency_seconds": True,
    "generation_limit_hit": True,
    "empty_response": True,
    "unique_token_ratio": False,
    "repeated_4gram_rate": True,
}
DELTA_METRICS = (
    "completion_loss",
    "completion_perplexity",
    "exact_match",
    "token_f1",
    "generation_limit_hit_rate",
    "empty_response_rate",
    "mean_unique_token_ratio",
    "mean_repeated_4gram_rate",
    "latency_p50_seconds",
    "latency_p95_seconds",
    "tokens_per_second",
    "requests_per_second",
    "model_load_seconds",
    "peak_gpu_allocated_gib",
    "peak_gpu_reserved_gib",
    "peak_gpu_allocator_overhead_gib",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    return parser.parse_args()


def render_example(tokenizer: Any, example: dict[str, Any]) -> tuple[str, str, str]:
    prompt = tokenizer.apply_chat_template(
        example["prompt"], tokenize=False, add_generation_prompt=True
    )
    reference = example["completion"][0]["content"]
    full_text = tokenizer.apply_chat_template(
        example["prompt"] + example["completion"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return prompt, full_text, reference


def completion_loss(
    model: Any, tokenizer: Any, examples: list[dict[str, Any]], max_length: int
) -> tuple[dict[str, float | int], list[dict[str, float | int]]]:
    import torch

    total_negative_log_likelihood = 0.0
    total_tokens = 0
    total_removed_prompt_tokens = 0
    scored_examples = 0
    records = []
    for example_index, example in enumerate(examples):
        prompt, full_text, _ = render_example(tokenizer, example)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        encoded = build_completion_encoding(
            prompt_ids=prompt_ids,
            full_ids=full_ids,
            max_length=max_length,
        )
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=model.device)
        attention_mask = torch.ones_like(input_ids)
        labels = torch.tensor([encoded.labels], dtype=torch.long, device=model.device)
        supervised_tokens = int((labels[:, 1:] != -100).sum().item())
        if supervised_tokens != encoded.completion_tokens:
            raise RuntimeError(
                "Completion-token accounting mismatch: "
                f"expected {encoded.completion_tokens}, scored {supervised_tokens}"
            )
        with torch.inference_mode():
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        mean_loss = float(output.loss.item())
        total_negative_log_likelihood += mean_loss * supervised_tokens
        total_tokens += supervised_tokens
        total_removed_prompt_tokens += encoded.removed_prompt_tokens
        scored_examples += 1
        records.append(
            {
                "example_index": example_index,
                "mean_loss": mean_loss,
                "scored_tokens": supervised_tokens,
                "original_prompt_tokens": len(prompt_ids),
                "completion_tokens": encoded.completion_tokens,
            }
        )
    if total_tokens == 0:
        raise RuntimeError("No completion tokens were scored")
    return (
        {
            "mean_loss": total_negative_log_likelihood / total_tokens,
            "scored_examples": scored_examples,
            "scored_tokens": total_tokens,
            "removed_prompt_tokens": total_removed_prompt_tokens,
        },
        records,
    )


def validate_paired_loss_records(
    baseline: list[dict[str, float | int]],
    candidate: list[dict[str, float | int]],
) -> None:
    """Fail closed if loss comparisons do not refer to identical tokenized examples."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("loss records must have the same non-zero length")
    for base_record, candidate_record in zip(baseline, candidate, strict=True):
        if base_record["example_index"] != candidate_record["example_index"]:
            raise ValueError("loss record example indices are not aligned")
        for field in ("scored_tokens", "original_prompt_tokens", "completion_tokens"):
            if base_record[field] != candidate_record[field]:
                raise ValueError(f"loss record {field} differs between model variants")


def validate_paired_generation_records(
    baseline: list[dict[str, float]],
    candidate: list[dict[str, float]],
) -> None:
    """Fail closed if latency records do not refer to identical input prompts."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("generation records must have the same non-zero length")
    for base_record, candidate_record in zip(baseline, candidate, strict=True):
        if base_record["example_index"] != candidate_record["example_index"]:
            raise ValueError("generation record example indices are not aligned")
        if base_record["prompt_tokens"] != candidate_record["prompt_tokens"]:
            raise ValueError("generation record prompt_tokens differs between model variants")


def build_comparison_report(
    base_metrics: dict[str, float],
    adapter_metrics: dict[str, float],
    base_records: list[dict[str, float]],
    adapter_records: list[dict[str, float]],
    base_loss_records: list[dict[str, float | int]],
    adapter_loss_records: list[dict[str, float | int]],
    *,
    bootstrap_options: dict[str, float | int],
) -> dict[str, object]:
    """Build the versioned, CPU-testable statistical comparison contract."""
    validate_paired_generation_records(base_records, adapter_records)
    validate_paired_loss_records(base_loss_records, adapter_loss_records)
    for metric in DELTA_METRICS:
        if metric not in base_metrics or metric not in adapter_metrics:
            raise ValueError(f"comparison metrics are missing {metric}")

    paired_bootstrap = {
        "completion_loss": paired_weighted_bootstrap_delta(
            [float(record["mean_loss"]) for record in base_loss_records],
            [float(record["mean_loss"]) for record in adapter_loss_records],
            [int(record["scored_tokens"]) for record in base_loss_records],
            lower_is_better=True,
            **bootstrap_options,
        ),
        **{
            metric: paired_bootstrap_delta(
                [record[metric] for record in base_records],
                [record[metric] for record in adapter_records],
                **bootstrap_options,
            )
            for metric in ("exact_match", "token_f1")
        },
        "latency_seconds": paired_bootstrap_delta(
            [record["latency_seconds"] for record in base_records],
            [record["latency_seconds"] for record in adapter_records],
            lower_is_better=True,
            **bootstrap_options,
        ),
        "latency_p50_seconds": paired_bootstrap_statistic_delta(
            [record["latency_seconds"] for record in base_records],
            [record["latency_seconds"] for record in adapter_records],
            statistic=lambda values: percentile(values, 0.5),
            statistic_name="p50",
            lower_is_better=True,
            **bootstrap_options,
        ),
        "latency_p95_seconds": paired_bootstrap_statistic_delta(
            [record["latency_seconds"] for record in base_records],
            [record["latency_seconds"] for record in adapter_records],
            statistic=lambda values: percentile(values, 0.95),
            statistic_name="p95",
            lower_is_better=True,
            **bootstrap_options,
        ),
        "tokens_per_second_ratio": paired_bootstrap_rate_ratio(
            [record["generated_tokens"] for record in base_records],
            [record["latency_seconds"] for record in base_records],
            [record["generated_tokens"] for record in adapter_records],
            [record["latency_seconds"] for record in adapter_records],
            rate_name="tokens_per_second",
            **bootstrap_options,
        ),
        "generation_limit_hit": paired_bootstrap_delta(
            [record["generation_limit_hit"] for record in base_records],
            [record["generation_limit_hit"] for record in adapter_records],
            lower_is_better=True,
            **bootstrap_options,
        ),
        "empty_response": paired_bootstrap_delta(
            [record["empty_response"] for record in base_records],
            [record["empty_response"] for record in adapter_records],
            lower_is_better=True,
            **bootstrap_options,
        ),
        "unique_token_ratio": paired_bootstrap_delta(
            [record["unique_token_ratio"] for record in base_records],
            [record["unique_token_ratio"] for record in adapter_records],
            **bootstrap_options,
        ),
        "repeated_4gram_rate": paired_bootstrap_delta(
            [record["repeated_4gram_rate"] for record in base_records],
            [record["repeated_4gram_rate"] for record in adapter_records],
            lower_is_better=True,
            **bootstrap_options,
        ),
    }
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "delta": {
            metric: adapter_metrics[metric] - base_metrics[metric] for metric in DELTA_METRICS
        },
        "paired_bootstrap": paired_bootstrap,
        "completion_loss_slices": build_loss_slice_report(base_loss_records, adapter_loss_records),
        "generation_slices": build_generation_slice_report(base_records, adapter_records),
    }


def generation_limit_hit(
    generated_ids: Any, *, max_new_tokens: int, eos_token_id: int | list[int] | None
) -> float:
    """Return one when generation consumes its budget without emitting EOS."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if len(generated_ids) < max_new_tokens:
        return 0.0
    eos_ids = (
        set()
        if eos_token_id is None
        else {eos_token_id}
        if isinstance(eos_token_id, int)
        else set(eos_token_id)
    )
    final_token_id = int(generated_ids[-1])
    return float(not eos_ids or final_token_id not in eos_ids)


def build_loss_slice_report(
    baseline: list[dict[str, float | int]],
    candidate: list[dict[str, float | int]],
) -> dict[str, dict[str, object]]:
    """Expose length-specific loss deltas that an aggregate can conceal."""
    validate_paired_loss_records(baseline, candidate)
    base_losses = [float(record["mean_loss"]) for record in baseline]
    candidate_losses = [float(record["mean_loss"]) for record in candidate]
    weights = [int(record["scored_tokens"]) for record in baseline]
    return {
        field: paired_weighted_slice_deltas(
            base_losses,
            candidate_losses,
            weights,
            [int(record[field]) for record in baseline],
            boundaries=boundaries,
        )
        for field, boundaries in LENGTH_SLICE_BOUNDARIES.items()
    }


def build_generation_slice_report(
    baseline: list[dict[str, float]],
    candidate: list[dict[str, float]],
) -> dict[str, object]:
    """Expose prompt-length-specific request regressions hidden by aggregates."""
    validate_paired_generation_records(baseline, candidate)
    prompt_lengths = [int(record["prompt_tokens"]) for record in baseline]
    boundaries = LENGTH_SLICE_BOUNDARIES["original_prompt_tokens"]
    return {
        "slice_field": "prompt_tokens",
        "metrics": {
            metric: paired_slice_deltas(
                [record[metric] for record in baseline],
                [record[metric] for record in candidate],
                prompt_lengths,
                boundaries=boundaries,
                lower_is_better=lower_is_better,
            )
            for metric, lower_is_better in GENERATION_SLICE_METRICS.items()
        },
    }


def validate_benchmark_runtime(*, cuda_available: bool, require_cuda: bool) -> None:
    """Prevent an accidental CPU run from being published as the GPU benchmark."""

    if require_cuda and not cuda_available:
        raise RuntimeError(
            "CUDA is required by the experiment contract; refusing to publish CPU "
            "latency and memory as GPU benchmark results"
        )


def summarize_peak_gpu_memory(cuda: Any) -> dict[str, float]:
    """Report both tensor allocation and allocator reservation pressure.

    PyTorch's caching allocator can reserve substantially more device memory than
    live tensors occupy. Deployment capacity planning therefore needs both peaks:
    allocated bytes describe the workload, while reserved bytes describe the
    process footprint that competes for VRAM.
    """
    if not cuda.is_available():
        return {
            "peak_gpu_allocated_gib": 0.0,
            "peak_gpu_reserved_gib": 0.0,
            "peak_gpu_allocator_overhead_gib": 0.0,
        }
    allocated_bytes = int(cuda.max_memory_allocated())
    reserved_bytes = int(cuda.max_memory_reserved())
    if allocated_bytes < 0 or reserved_bytes < allocated_bytes:
        raise RuntimeError(
            "Invalid CUDA peak-memory counters: reserved bytes must be at least allocated bytes"
        )
    gibibyte = 1024**3
    return {
        "peak_gpu_allocated_gib": allocated_bytes / gibibyte,
        "peak_gpu_reserved_gib": reserved_bytes / gibibyte,
        "peak_gpu_allocator_overhead_gib": (reserved_bytes - allocated_bytes) / gibibyte,
    }


def select_generation_examples(
    examples: list[dict[str, Any]], *, measured_count: int, warmup_count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep untimed warm-ups separate from measured held-out prompts."""
    if measured_count < 1 or warmup_count < 1:
        raise ValueError("measured_count and warmup_count must be positive")
    if measured_count + warmup_count > len(examples):
        raise ValueError("test split has too few examples for disjoint warm-up requests")
    return (
        examples[measured_count : measured_count + warmup_count],
        examples[:measured_count],
    )


def evaluate_variant(
    *,
    model_path: str,
    examples: list[dict[str, Any]],
    max_length: int,
    generation_examples: int,
    warmup_examples: int,
    max_new_tokens: int,
    load_in_4bit: bool,
    require_cuda: bool,
    revision: str | None = None,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[dict[str, float]],
    list[dict[str, float | int]],
]:
    import torch

    validate_benchmark_runtime(cuda_available=torch.cuda.is_available(), require_cuda=require_cuda)

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    load_options = {
        "model_name": model_path,
        "max_seq_length": max_length,
        "load_in_4bit": load_in_4bit,
    }
    if revision is not None:
        load_options["revision"] = revision
    load_started = time.perf_counter()
    model, tokenizer = FastModel.from_pretrained(**load_options)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
    FastModel.for_inference(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started

    loss_summary, loss_records = completion_loss(model, tokenizer, examples, max_length)

    def generate_record(
        example: dict[str, Any], *, _model: Any = model, _tokenizer: Any = tokenizer
    ) -> dict[str, float]:
        prompt, _, reference = render_example(_tokenizer, example)
        prompt_ids = _tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_budget = max_length - max_new_tokens
        if prompt_budget < 1:
            raise ValueError("max_new_tokens must be smaller than max_length")
        prompt_ids = prompt_ids[-prompt_budget:]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=_model.device)
        attention_mask = torch.ones_like(input_ids)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = _model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - started
        generated_ids = output[0, input_ids.shape[1] :]
        generated_token_ids = generated_ids.tolist()
        prediction = _tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()
        sequence_health = token_sequence_health(generated_token_ids, ngram_size=4)
        return {
            "exact_match": exact_match(prediction, reference),
            "token_f1": token_f1(prediction, reference),
            "latency_seconds": latency,
            "prompt_tokens": float(input_ids.shape[1]),
            "generated_tokens": float(len(generated_token_ids)),
            "generation_limit_hit": generation_limit_hit(
                generated_token_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=_tokenizer.eos_token_id,
            ),
            "empty_response": float(not prediction),
            "unique_token_ratio": sequence_health["unique_token_ratio"],
            "repeated_4gram_rate": sequence_health["repeated_ngram_rate"],
        }

    warmup_cases, measured_cases = select_generation_examples(
        examples, measured_count=generation_examples, warmup_count=warmup_examples
    )
    for example in warmup_cases:
        generate_record(example)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    records = []
    for index, example in enumerate(measured_cases):
        records.append({"example_index": float(index), **generate_record(example)})

    metrics = summarize_generations(records)
    metrics.update(
        {
            "completion_loss": loss_summary["mean_loss"],
            "completion_perplexity": perplexity(loss_summary["mean_loss"]),
            "test_examples": len(examples),
            "completion_loss_examples": loss_summary["scored_examples"],
            "completion_loss_tokens": loss_summary["scored_tokens"],
            "left_truncated_prompt_tokens": loss_summary["removed_prompt_tokens"],
            "generation_examples": len(records),
            "warmup_examples": len(warmup_cases),
            "model_load_seconds": model_load_seconds,
            **summarize_peak_gpu_memory(torch.cuda),
        }
    )
    environment = capture_runtime_environment(torch, cuda_required=require_cuda)
    del generate_record, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, environment, records, loss_records


def main() -> None:
    args = parse_args()
    config, config_report = load_config(args.config)
    model_config = config["model"]
    data_config = config["data"]
    train_config = config["training"]
    eval_config = config["evaluation"]
    model_revision = validate_model_revision(model_config["revision"])

    test_path = Path(data_config["output_dir"]) / "test.jsonl"
    manifest_path = Path(data_config["output_dir"]) / "manifest.json"
    adapter_path = Path(train_config["adapter_dir"])
    for path in (test_path, manifest_path, adapter_path):
        if not path.exists():
            raise FileNotFoundError(f"Required experiment artifact does not exist: {path}")
    dataset_manifest_sha256 = validate_artifact_config(
        manifest_path, config_report["config_sha256"]
    )
    test_split_sha256 = validate_split_checksum(test_path, manifest_path, "test")
    adapter_config_sha256 = validate_adapter_base_revision(
        adapter_path, model_config["name"], model_revision
    )
    training_summary_sha256 = validate_artifact_config(
        adapter_path / "training_summary.json", config_report["config_sha256"]
    )
    validate_training_model_selection(adapter_path / "training_summary.json")
    adapter_artifact_sha256 = validate_adapter_artifact(
        adapter_path, adapter_path / "training_summary.json"
    )
    examples = read_jsonl(test_path)

    common = {
        "examples": examples,
        "max_length": model_config["max_sequence_length"],
        "generation_examples": eval_config["generation_examples"],
        "warmup_examples": eval_config["warmup_examples"],
        "max_new_tokens": eval_config["max_new_tokens"],
        "load_in_4bit": model_config["load_in_4bit"],
        "require_cuda": eval_config["require_cuda"],
    }
    base_metrics, environment, base_records, base_loss_records = evaluate_variant(
        model_path=model_config["name"], revision=model_revision, **common
    )
    adapter_metrics, adapter_environment, adapter_records, adapter_loss_records = evaluate_variant(
        model_path=str(adapter_path), **common
    )
    validate_runtime_environment_alignment(environment, adapter_environment)
    bootstrap_options = {
        "confidence": eval_config["bootstrap_confidence"],
        "samples": eval_config["bootstrap_samples"],
        "seed": eval_config["bootstrap_seed"],
    }
    comparison = build_comparison_report(
        base_metrics,
        adapter_metrics,
        base_records,
        adapter_records,
        base_loss_records,
        adapter_loss_records,
        bootstrap_options=bootstrap_options,
    )

    result = {
        **comparison,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "experiment_config_sha256": config_report["config_sha256"],
        "run_budget": config_report["derived"],
        "test_split_sha256": test_split_sha256,
        "base_model": model_config["name"],
        "base_model_revision": model_revision,
        "adapter": str(adapter_path),
        "adapter_config_sha256": adapter_config_sha256,
        "adapter_artifact_sha256": adapter_artifact_sha256,
        "training_summary_sha256": training_summary_sha256,
        "base": base_metrics,
        "qlora": adapter_metrics,
        "environment": environment,
        "inference_records": {
            "generation": {
                "base": base_records,
                "qlora": adapter_records,
            },
            "completion_loss": {
                "base": base_loss_records,
                "qlora": adapter_loss_records,
            },
        },
        "config": config,
        "metric_notes": {
            "completion_loss": (
                "Token-weighted NLL over every assistant completion token. Long prompts are "
                "left-truncated; completions are never silently truncated. Per-example losses "
                "receive a paired, token-weighted bootstrap interval; lower deltas are better. "
                "Fixed prompt- and completion-length slices expose regressions hidden by the "
                "aggregate; positive slice deltas indicate worse QLoRA loss."
            ),
            "exact_match_and_f1": (
                "Reference-overlap diagnostics for open-ended data; interpret with "
                "completion loss and qualitative review. Paired bootstrap intervals "
                "resample prompts, preserving base/adapter pairing."
            ),
            "latency": (
                "Steady-state greedy generation at batch size one on a single CUDA host. "
                "Configured warm-up requests are excluded from latency and throughput. "
                "Warm-up prompts are disjoint from measured prompts. "
                "CUDA synchronization brackets every timed request; request-level token "
                "counts and timings are retained for audit. Paired bootstrap intervals "
                "quantify QLoRA-minus-base mean, p50, and p95 latency deltas while "
                "resampling identical prompts for both variants; lower is better."
            ),
            "throughput": (
                "Aggregate generated-token throughput is total output tokens divided by "
                "total measured generation time. A paired bootstrap resamples identical "
                "prompts, recomputes both aggregate rates, and reports the QLoRA-to-base "
                "ratio; values above one indicate higher QLoRA throughput."
            ),
            "generation_limit_hit_rate": (
                "Fraction of measured responses that consume max_new_tokens without emitting "
                "EOS. A high rate flags quality and latency results that may be distorted by "
                "the generation cap. The paired interval reports the QLoRA-minus-base delta; "
                "lower is better."
            ),
            "generation_health": (
                "Content-free diagnostics for empty decoded responses, token diversity, "
                "and repeated four-token windows. Each metric retains the paired "
                "base/adapter request alignment and receives a bootstrap interval. Lower "
                "empty-response and repetition deltas are better; higher token diversity "
                "is better. These lexical diagnostics flag degeneration but do not measure "
                "semantic quality."
            ),
            "gpu_memory": (
                "Steady-state peaks after warm-up and before model teardown. Allocated "
                "memory measures live tensors; reserved memory measures the PyTorch CUDA "
                "caching allocator footprint. Their difference exposes allocator overhead "
                "that can determine whether a deployment fits in device memory."
            ),
        },
    }
    result_path = Path(eval_config["results_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
