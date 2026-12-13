import math

import pytest

from gemma_experiment.metrics import (
    exact_match,
    normalize_answer,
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


def test_normalization_and_exact_match():
    assert normalize_answer("The QUICK, fox!") == "quick fox"
    assert exact_match("An answer.", "answer") == 1.0


def test_token_f1_uses_token_overlap():
    assert token_f1("red blue", "red green") == pytest.approx(0.5)
    assert token_f1("", "") == 1.0
    assert token_f1("red", "blue") == 0.0


def test_token_sequence_health_detects_repeated_four_grams():
    health = token_sequence_health([1, 2, 3, 4, 1, 2, 3, 4])

    assert health["unique_token_ratio"] == 0.5
    assert health["repeated_ngram_rate"] == pytest.approx(0.2)
    assert token_sequence_health([1, 1]) == {
        "unique_token_ratio": 0.5,
        "repeated_ngram_rate": 0.0,
    }
    assert token_sequence_health([]) == {
        "unique_token_ratio": 0.0,
        "repeated_ngram_rate": 0.0,
    }


@pytest.mark.parametrize(
    ("token_ids", "ngram_size", "message"),
    [([1], 0, "positive integer"), ([-1], 4, "non-negative")],
)
def test_token_sequence_health_rejects_invalid_inputs(token_ids, ngram_size, message):
    with pytest.raises(ValueError, match=message):
        token_sequence_health(token_ids, ngram_size=ngram_size)


def test_percentile_interpolates():
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([1.0, 2.0], 0.95) == pytest.approx(1.95)


def test_generation_summary():
    summary = summarize_generations(
        [
            {
                "exact_match": 1.0,
                "token_f1": 1.0,
                "latency_seconds": 1.0,
                "prompt_tokens": 20.0,
                "generated_tokens": 10.0,
                "generation_limit_hit": 0.0,
                "empty_response": 0.0,
                "unique_token_ratio": 0.8,
                "repeated_4gram_rate": 0.0,
            },
            {
                "exact_match": 0.0,
                "token_f1": 0.5,
                "latency_seconds": 3.0,
                "prompt_tokens": 30.0,
                "generated_tokens": 10.0,
                "generation_limit_hit": 1.0,
                "empty_response": 1.0,
                "unique_token_ratio": 0.4,
                "repeated_4gram_rate": 0.2,
            },
        ]
    )
    assert summary["exact_match"] == 0.5
    assert summary["token_f1"] == 0.75
    assert summary["latency_p50_seconds"] == 2.0
    assert summary["generation_requests"] == 2.0
    assert summary["input_tokens"] == 50.0
    assert summary["output_tokens"] == 20.0
    assert summary["generation_limit_hit_rate"] == 0.5
    assert summary["empty_response_rate"] == 0.5
    assert summary["mean_unique_token_ratio"] == pytest.approx(0.6)
    assert summary["mean_repeated_4gram_rate"] == pytest.approx(0.1)
    assert summary["requests_per_second"] == 0.5
    assert summary["tokens_per_second"] == 5.0


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({}, "missing"),
        (
            {
                "exact_match": 1.0,
                "token_f1": 1.0,
                "latency_seconds": 0.0,
                "prompt_tokens": 5.0,
                "generated_tokens": 1.0,
                "generation_limit_hit": 0.0,
                "empty_response": 0.0,
                "unique_token_ratio": 1.0,
                "repeated_4gram_rate": 0.0,
            },
            "latency_seconds must be positive",
        ),
        (
            {
                "exact_match": 1.0,
                "token_f1": 1.0,
                "latency_seconds": 1.0,
                "prompt_tokens": 5.0,
                "generated_tokens": math.nan,
                "generation_limit_hit": 0.0,
                "empty_response": 0.0,
                "unique_token_ratio": 1.0,
                "repeated_4gram_rate": 0.0,
            },
            "must be finite",
        ),
        (
            {
                "exact_match": 1.0,
                "token_f1": 1.0,
                "latency_seconds": 1.0,
                "prompt_tokens": 5.0,
                "generated_tokens": 1.0,
                "generation_limit_hit": 0.5,
                "empty_response": 0.0,
                "unique_token_ratio": 1.0,
                "repeated_4gram_rate": 0.0,
            },
            "generation_limit_hit must be zero or one",
        ),
        (
            {
                "exact_match": 1.0,
                "token_f1": 1.0,
                "latency_seconds": 1.0,
                "prompt_tokens": 5.0,
                "generated_tokens": 1.0,
                "generation_limit_hit": 0.0,
                "empty_response": 0.0,
                "unique_token_ratio": 1.1,
                "repeated_4gram_rate": 0.0,
            },
            "unique_token_ratio must be between zero and one",
        ),
    ],
)
def test_generation_summary_rejects_invalid_benchmark_records(record, message):
    with pytest.raises(ValueError, match=message):
        summarize_generations([record])


def test_perplexity_is_exponentiated_loss():
    assert perplexity(math.log(10)) == pytest.approx(10.0)


def test_paired_bootstrap_is_deterministic_and_preserves_pairing():
    result = paired_bootstrap_delta(
        [0.0, 0.5, 0.5, 1.0],
        [0.5, 1.0, 1.0, 1.0],
        samples=500,
        seed=7,
    )

    assert result["observed_delta"] == pytest.approx(0.375)
    assert result["confidence_interval_low"] >= 0.0
    assert result["confidence_interval_high"] <= 0.5
    assert result["probability_improved"] > 0.95
    assert result["paired_examples"] == 4
    assert result == paired_bootstrap_delta(
        [0.0, 0.5, 0.5, 1.0],
        [0.5, 1.0, 1.0, 1.0],
        samples=500,
        seed=7,
    )


def test_paired_bootstrap_uses_lower_latency_as_improvement():
    result = paired_bootstrap_delta(
        [1.0, 2.0, 3.0],
        [0.5, 1.5, 2.5],
        samples=200,
        seed=7,
        lower_is_better=True,
    )

    assert result["observed_delta"] == pytest.approx(-0.5)
    assert result["probability_improved"] == 1.0
    assert result["improvement_direction"] == "lower"


def test_paired_statistic_bootstrap_preserves_pairing_for_tail_latency():
    baseline = [1.0, 2.0, 3.0, 4.0]
    candidate = [0.5, 1.5, 2.5, 3.5]

    result = paired_bootstrap_statistic_delta(
        baseline,
        candidate,
        statistic=lambda values: percentile(values, 0.95),
        statistic_name="p95",
        samples=500,
        seed=7,
        lower_is_better=True,
    )

    assert result["statistic"] == "p95"
    assert result["observed_delta"] == pytest.approx(-0.5)
    assert result["probability_improved"] == 1.0
    assert result["paired_examples"] == 4
    assert result == paired_bootstrap_statistic_delta(
        baseline,
        candidate,
        statistic=lambda values: percentile(values, 0.95),
        statistic_name="p95",
        samples=500,
        seed=7,
        lower_is_better=True,
    )


def test_paired_rate_bootstrap_recomputes_aggregate_throughput():
    result = paired_bootstrap_rate_ratio(
        [10.0, 100.0],
        [1.0, 10.0],
        [20.0, 100.0],
        [1.0, 20.0],
        rate_name="tokens_per_second",
        samples=500,
        seed=7,
    )

    assert result["statistic"] == "tokens_per_second"
    assert result["observed_ratio"] == pytest.approx(4 / 7)
    assert result["confidence_interval_low"] == pytest.approx(0.5)
    assert result["confidence_interval_high"] == pytest.approx(2.0)
    assert 0.2 < result["probability_improved"] < 0.3
    assert result["reference_value"] == 1.0
    assert result["paired_examples"] == 2
    assert result == paired_bootstrap_rate_ratio(
        [10.0, 100.0],
        [1.0, 10.0],
        [20.0, 100.0],
        [1.0, 20.0],
        rate_name="tokens_per_second",
        samples=500,
        seed=7,
    )


@pytest.mark.parametrize(
    (
        "baseline_numerators",
        "baseline_denominators",
        "candidate_numerators",
        "candidate_denominators",
        "kwargs",
        "message",
    ),
    [
        ([], [], [], [], {}, "same non-zero length"),
        ([1.0], [1.0, 2.0], [1.0], [1.0], {}, "same non-zero length"),
        ([1.0], [1.0], [1.0], [1.0], {"rate_name": ""}, "non-empty string"),
        ([1.0], [0.0], [1.0], [1.0], {}, "only positive"),
        ([math.nan], [1.0], [1.0], [1.0], {}, "only finite"),
    ],
)
def test_paired_rate_bootstrap_rejects_invalid_inputs(
    baseline_numerators,
    baseline_denominators,
    candidate_numerators,
    candidate_denominators,
    kwargs,
    message,
):
    rate_name = kwargs.pop("rate_name", "rate")
    with pytest.raises(ValueError, match=message):
        paired_bootstrap_rate_ratio(
            baseline_numerators,
            baseline_denominators,
            candidate_numerators,
            candidate_denominators,
            rate_name=rate_name,
            samples=20,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("baseline", "candidate", "kwargs", "message"),
    [
        ([], [], {}, "same non-zero length"),
        ([1.0], [1.0, 2.0], {}, "same non-zero length"),
        ([1.0], [1.0], {"statistic_name": ""}, "non-empty string"),
        ([math.nan], [1.0], {}, "finite values"),
    ],
)
def test_paired_statistic_bootstrap_rejects_invalid_inputs(baseline, candidate, kwargs, message):
    statistic_name = kwargs.pop("statistic_name", "mean")
    with pytest.raises(ValueError, match=message):
        paired_bootstrap_statistic_delta(
            baseline,
            candidate,
            statistic=lambda values: sum(values) / len(values),
            statistic_name=statistic_name,
            samples=20,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("baseline", "candidate", "kwargs", "message"),
    [
        ([], [], {}, "same non-zero length"),
        ([1.0], [1.0, 2.0], {}, "same non-zero length"),
        ([1.0], [1.0], {"samples": 0}, "at least one"),
        ([1.0], [1.0], {"confidence": 1.0}, "between zero and one"),
        ([math.nan], [1.0], {}, "finite values"),
    ],
)
def test_paired_bootstrap_rejects_invalid_inputs(baseline, candidate, kwargs, message):
    with pytest.raises(ValueError, match=message):
        paired_bootstrap_delta(baseline, candidate, **kwargs)


def test_weighted_bootstrap_matches_token_weighted_loss_delta():
    result = paired_weighted_bootstrap_delta(
        [1.0, 1.0],
        [0.0, 2.0],
        [9, 1],
        samples=500,
        seed=7,
        lower_is_better=True,
    )

    assert result["observed_delta"] == pytest.approx(-0.8)
    assert result["improvement_direction"] == "lower"
    assert result["paired_examples"] == 2
    assert result["paired_tokens"] == 10
    assert result == paired_weighted_bootstrap_delta(
        [1.0, 1.0],
        [0.0, 2.0],
        [9, 1],
        samples=500,
        seed=7,
        lower_is_better=True,
    )


def test_weighted_bootstrap_uses_lower_loss_as_improvement():
    result = paired_weighted_bootstrap_delta(
        [1.0, 2.0, 3.0],
        [0.5, 1.5, 2.5],
        [5, 10, 20],
        samples=200,
        lower_is_better=True,
    )

    assert result["observed_delta"] == pytest.approx(-0.5)
    assert result["probability_improved"] == 1.0


@pytest.mark.parametrize(
    ("baseline", "candidate", "weights", "kwargs", "message"),
    [
        ([], [], [], {}, "same non-zero length"),
        ([1.0], [1.0, 2.0], [1], {}, "same non-zero length"),
        ([1.0], [1.0], [], {}, "weights must have the same length"),
        ([1.0], [1.0], [0], {}, "positive integers"),
        ([1.0], [math.nan], [1], {}, "finite values"),
        ([1.0], [1.0], [1], {"samples": 0}, "at least one"),
        ([1.0], [1.0], [1], {"confidence": 1.0}, "between zero and one"),
    ],
)
def test_weighted_bootstrap_rejects_invalid_inputs(baseline, candidate, weights, kwargs, message):
    with pytest.raises(ValueError, match=message):
        paired_weighted_bootstrap_delta(baseline, candidate, weights, **kwargs)


def test_weighted_length_slices_preserve_pairing_and_token_weights():
    report = paired_weighted_slice_deltas(
        [1.0, 3.0, 2.0, 4.0],
        [0.5, 4.0, 1.5, 5.0],
        [9, 1, 2, 2],
        [32, 100, 200, 700],
        boundaries=[128, 256, 512],
    )

    assert [item["slice"] for item in report["slices"]] == ["1-128", "129-256", "513+"]
    assert report["slices"][0]["base_mean_loss"] == pytest.approx(1.2)
    assert report["slices"][0]["candidate_mean_loss"] == pytest.approx(0.85)
    assert report["slices"][0]["delta_candidate_minus_base"] == pytest.approx(-0.35)
    assert report["slices"][0]["scored_tokens"] == 10
    assert report["largest_delta_slice"] == "513+"
    assert report["largest_delta"] == pytest.approx(1.0)
    assert report["has_observed_regression"] is True


def test_paired_request_slices_preserve_pairing_and_metric_direction():
    report = paired_slice_deltas(
        [0.7, 0.8, 0.6],
        [0.8, 0.5, 0.7],
        [64, 600, 700],
        boundaries=[128, 256, 512],
    )

    assert [item["slice"] for item in report["slices"]] == ["1-128", "513+"]
    assert report["slices"][1]["base_mean"] == pytest.approx(0.7)
    assert report["slices"][1]["candidate_mean"] == pytest.approx(0.6)
    assert report["slices"][1]["delta_candidate_minus_base"] == pytest.approx(-0.1)
    assert report["largest_regression_slice"] == "513+"
    assert report["largest_regression"] == pytest.approx(0.1)
    assert report["has_observed_regression"] is True

    latency = paired_slice_deltas(
        [1.0, 2.0],
        [0.8, 2.5],
        [64, 600],
        boundaries=[128, 256, 512],
        lower_is_better=True,
    )

    assert latency["improvement_direction"] == "lower"
    assert latency["largest_regression_slice"] == "513+"
    assert latency["largest_regression"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("baseline", "candidate", "slice_values", "boundaries", "message"),
    [
        ([], [], [], [10], "same non-zero length"),
        ([1.0], [1.0, 2.0], [1], [10], "same non-zero length"),
        ([1.0], [1.0], [], [10], "must match"),
        ([1.0], [1.0], [0], [10], "must be positive"),
        ([1.0], [math.nan], [1], [10], "finite values"),
        ([1.0], [1.0], [1], [10, 10], "unique, strictly increasing"),
    ],
)
def test_paired_request_slices_reject_invalid_inputs(
    baseline, candidate, slice_values, boundaries, message
):
    with pytest.raises(ValueError, match=message):
        paired_slice_deltas(
            baseline,
            candidate,
            slice_values,
            boundaries=boundaries,
        )


@pytest.mark.parametrize(
    ("baseline", "candidate", "weights", "slice_values", "boundaries", "message"),
    [
        ([], [], [], [], [10], "same non-zero length"),
        ([1.0], [1.0], [], [1], [10], "must match"),
        ([1.0], [1.0], [1], [0], [10], "slice values must be positive"),
        ([1.0], [math.nan], [1], [1], [10], "finite values"),
        ([1.0], [1.0], [1], [1], [10, 10], "unique, strictly increasing"),
    ],
)
def test_weighted_length_slices_reject_invalid_inputs(
    baseline, candidate, weights, slice_values, boundaries, message
):
    with pytest.raises(ValueError, match=message):
        paired_weighted_slice_deltas(
            baseline,
            candidate,
            weights,
            slice_values,
            boundaries=boundaries,
        )
