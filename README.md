# Reproducible Gemma 3n QLoRA experiment

[![CI](https://github.com/RishbhaJain/Google-Gemma-3n-Kaggle-challenge/actions/workflows/ci.yml/badge.svg)](https://github.com/RishbhaJain/Google-Gemma-3n-Kaggle-challenge/actions/workflows/ci.yml)

This repository fine-tunes `unsloth/gemma-3n-E4B-it` on a pinned revision of
FineTome-100k and compares the resulting QLoRA adapter with the unchanged base
model on an untouched test split. The original Kaggle notebook remains in `nb/`;
the scripts added here make its experiment reviewable and repeatable outside a
notebook.

## What I built

- Converted the original Kaggle notebook into a configuration-driven training
  and evaluation pipeline with pinned model and dataset revisions.
- Added fail-closed data provenance, split-integrity, leakage, adapter, and
  experiment-fingerprint checks.
- Made validation-based model selection auditable by recording the winning
  checkpoint and the complete content-free validation-loss trace.
- Implemented paired base-versus-QLoRA evaluation with bootstrap uncertainty,
  prompt-length-sliced loss, quality, health, and latency analysis, plus synchronized
  throughput and VRAM measurement.
- Defined a versioned result contract with synthetic CPU tests so CI can validate
  evaluation correctness without downloading model weights or the dataset.
- Kept unrun GPU results explicitly pending instead of presenting synthetic or
  unverified benchmark numbers.

## Experiment design

| Component | Configuration |
|---|---|
| Base model | `unsloth/gemma-3n-E4B-it` at commit `45e9fb1dd0e34db5ff9db1f43a49ac5d8e8b8778`, 4-bit loading |
| Dataset | `mlabonne/FineTome-100k` at revision `c2343c1372ff31f51aa21248db18bffa3193efdb` |
| Split | Seeded full-corpus sample: 2,400 train / 300 validation / 300 held-out test |
| QLoRA | Rank 8, alpha 8, language attention and MLP modules |
| Training | 60 steps, effective batch size 4, learning rate 2e-4 |
| Selection | Lowest validation completion loss, evaluated every 10 steps |
| Final comparison | Completion NLL/perplexity, paired quality intervals, generation-cap and degeneration diagnostics, warm-up-aware latency, throughput, allocated and reserved VRAM peaks |

The dataset manifest stores split checksums, the source revision, full source row
count, dataset fingerprint, seed, and row counts. The 3,000 examples are sampled
across the full pinned source split rather than taken from its leading rows, avoiding
ordering bias while preserving stable source indices. Data preparation also fails closed when
normalized exact duplicates or high-similarity prompt shingles cross split
boundaries. The content-safe audit records only split names, source indices, and
similarity scores, never dataset text. Training never sees the test split. Both model
variants are evaluated from scratch on the same host and examples. Evaluation
captures both runtime snapshots and fails closed if Python, PyTorch, CUDA/cuDNN,
GPU identity or capability, device memory, or package versions differ between
the base and QLoRA measurements. It also fails closed if the held-out split no
longer matches its manifest checksum. The
Gemma 3 chat template is applied consistently in training and evaluation, and
completion-loss tokenization left-truncates prompts while preserving every target
token. The versioned result artifact reports the exact number of scored examples, completion
tokens, and removed prompt tokens.
The base model is loaded from a full commit SHA rather than mutable `main`. The
same revision is written into and verified from the PEFT `adapter_config.json`,
so a later adapter evaluation cannot silently resolve different base weights.
Training also rejects a data manifest produced under a different canonical
experiment fingerprint. Evaluation applies the same check to both the manifest
and the adapter's training summary, so stale data or weights cannot be reported
under newer hyperparameters. Their metadata checksums are retained in downstream
results for provenance.
The training summary also fingerprints every saved adapter and tokenizer file.
Evaluation recomputes that directory fingerprint before loading the model, so
modified, incomplete, or mixed-run weights fail closed instead of being reported
under the original training metadata.
The summary also records every scheduled validation loss and fails closed unless
the checkpoint loaded at the end of training matches the recorded best metric.
This makes the lowest-validation-loss selection claim independently reviewable
without storing any training examples or model outputs.
For completion loss, exact match, and token F1, a seeded paired bootstrap resamples
the same prompts for both variants and reports a 95% confidence interval around the
QLoRA-minus-base delta. Loss resamples retain completion-token weights, so their
point estimate matches the primary token-level NLL. This makes uncertainty visible
without treating examples as independent across the two model runs.
Request latency uses the same paired design with lower-is-better semantics after
verifying that example indices and prompt-token counts align across variants.
The report separately bootstraps the p50 and p95 latency deltas and the aggregate
generated-token throughput ratio by resampling the same prompt indices for both
variants. Each throughput resample divides total generated tokens by total measured
time instead of averaging per-request rates, preventing short requests from receiving
extra weight. This puts uncertainty around the headline inference comparisons instead
of treating sample summaries as stable deployment measurements.
The same paired loss records are also broken into fixed prompt- and completion-length
slices. Each populated slice reports its example count, scored tokens, both weighted
losses, and the QLoRA-minus-base delta, plus the largest observed delta. This catches
length-specific regressions that an improved aggregate score could otherwise hide.
Request-level exact match, token F1, latency, generation-cap hits, empty responses,
token diversity, and repeated four-token windows are also grouped into the same fixed
prompt-length buckets. Each metric records both means, the paired delta, its improvement
direction, and the largest observed regression. This makes long-context quality or
serving regressions visible even when the aggregate comparison looks acceptable.

## Run the experiment

A recent NVIDIA GPU is recommended. Install the CUDA-compatible PyTorch build for
your system first, then install the experiment dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-train.txt

python -m scripts.validate_config --config configs/experiment.json
python -m scripts.prepare_data --config configs/experiment.json
python -m scripts.audit_splits --config configs/experiment.json
python -m scripts.train --config configs/experiment.json
python -m scripts.evaluate --config configs/experiment.json
python -m scripts.check_promotion
```

Configuration validation runs before model or dataset imports. It rejects mutable
revisions, inconsistent split totals, invalid evaluation bounds, and incompatible
checkpoint/evaluation intervals. The command also prints a canonical SHA-256
fingerprint and the derived run budget. For the checked-in configuration, the
effective batch size is 4 and 60 optimizer steps consume 240 examples, equivalent
to 0.1 pass over the 2,400-example training split.

Data preparation writes a versioned `leakage_audit.json` and refuses to create a
usable experiment manifest when cross-split leakage is detected. The standalone
audit command can recheck prepared files. The training script writes the adapter
and a machine-readable training summary to `artifacts/gemma-3n-qlora/`. The
summary separates the loaded model-and-trainer CUDA baseline from the full
train-and-validation allocated and reserved peaks. It also reports allocator
overhead and incremental peak pressure, making training capacity requirements
auditable instead of presenting one ambiguous memory number. The
evaluation script writes `results/base_vs_qlora.json`. Its benchmark fails closed
when CUDA is unavailable, runs three untimed warm-up requests per variant,
sourced from test examples outside the measured set, synchronizes CUDA around
every measured generation, and retains content-free
request-level token counts and timings behind the aggregates.
It also reports the fraction of responses that consume the full generation budget
without emitting an end-of-sequence token, with a paired confidence interval for
the QLoRA-minus-base difference. This exposes when capped completions may distort
quality and latency comparisons instead of silently treating them as complete.
The same content-free request records measure empty decoded responses, unique-token
ratio, and repeated four-token windows. Paired bootstrap intervals compare each
sequence-health signal between the base model and QLoRA adapter without storing
generated text. These lexical diagnostics expose repetition or collapse, but they
do not replace human or semantic evaluation.
It resets CUDA peak counters after warm-up and reports both live-tensor allocation
and caching-allocator reservation peaks. Their difference makes allocator overhead
visible for deployment capacity planning instead of understating the process's VRAM
footprint.
The promotion command then fails closed unless the result is bound to the current
experiment fingerprint, includes every paired request and loss record, meets the
configured evaluation and bootstrap sample sizes, and identifies the required CUDA
runtime. Only then does it check whether paired confidence bounds show improved
completion loss without unacceptable degeneration and whether p95 latency and
reserved-memory ratios remain within the checked-in deployment guardrails. It
prints every decision input and exits nonzero when any evidence or metric gate
fails, turning the GPU report into an auditable ship-or-hold decision rather than
a collection of metrics.

## Held-out results

| Metric | Base | QLoRA | Delta |
|---|---:|---:|---:|
| Completion loss | pending GPU run | pending GPU run | pending |
| Completion perplexity | pending GPU run | pending GPU run | pending |
| Token F1 | pending GPU run | pending GPU run | pending |
| p50 generation latency | pending GPU run | pending GPU run | pending |
| p95 generation latency | pending GPU run | pending GPU run | pending |
| Generation-limit hit rate | pending GPU run | pending GPU run | pending |
| Empty-response rate | pending GPU run | pending GPU run | pending |
| Mean unique-token ratio | pending GPU run | pending GPU run | pending |
| Mean repeated 4-gram rate | pending GPU run | pending GPU run | pending |
| Generation throughput | pending GPU run | pending GPU run | pending |
| Peak GPU allocated memory | pending GPU run | pending GPU run | pending |
| Peak GPU reserved memory | pending GPU run | pending GPU run | pending |

No benchmark numbers are filled in without a completed real-model run. The result
JSON captures hardware and software versions, model-load time, total device memory,
per-example loss and token counts, and request-level benchmark records so later
measurements can be audited.

Completion loss and perplexity are the primary quality measures because FineTome
contains open-ended assistant responses. Exact match and token F1, including their
paired bootstrap intervals, are diagnostics only, not sufficient measures of
conversational quality. A serious
follow-up should add a human rubric or a documented judge model for helpfulness,
factuality, and safety.

## Reproducibility and CI

The lightweight CI job does not download the model or dataset. It checks formatting,
linting, script compilation, the checked-in experiment contract, deterministic
split behavior, data validation,
checksums, cross-split leakage detection, metric calculations, and the complete
synthetic base-versus-QLoRA report contract. GPU training
remains an explicit experiment,
not an unverified CI claim.

Run the local checks with:

```bash
pip install -r requirements-dev.txt
ruff format --check .
ruff check .
python -m compileall -q gemma_experiment scripts
pytest -q
```

## Limitations

- The small 3,000-row sample and 60 training steps preserve the notebook baseline;
  they are not evidence that the model is production-ready.
- A single seeded split does not quantify variance across data samples or training
  seeds.
- Base and adapter latency must be compared on identical hardware with no competing
  workload.
- FineTome is a broad instruction dataset, so downstream task-specific evaluation
  is still required before deployment.
- The leakage audit detects normalized and lexical near-duplicates, not semantic
  paraphrases; high-risk datasets still need embedding-based or human review.
