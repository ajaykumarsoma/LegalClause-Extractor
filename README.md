# LegalClause-Extractor — Domain Fine-Tuning for CUAD

Adapt **Qwen2.5-1.5B-Instruct** to extract specific clause types from
commercial contracts via **SFT + LoRA**, both implemented from scratch on
the canonical legal-AI benchmark.

| | |
|---|---|
| **Base model** | `Qwen/Qwen2.5-1.5B-Instruct` (1.544 B params, float16) |
| **Dataset** | [`theatticusproject/cuad`](https://huggingface.co/datasets/theatticusproject/cuad) — CUAD v1 (Hendrycks et al., NeurIPS 2021), 510 commercial contracts × 41 clause types, ≈ 22,900 SQuAD-v2 QA pairs, CC-BY-4.0. Only `CUAD_v1.json` (~40 MB) is downloaded — no 1.4 GB parquet cache. |
| **Adapter** | LoRA rank-8 on `q_proj` / `v_proj` — **1,089,536 trainable params (0.071 %)** |
| **Training** | 120 steps · grad-accum 2 · AdamW lr 2e-4 · response-token-only CE loss, 30 % negative (no-clause) examples to calibrate refusal |
| **Hardware** | MacBook Air M4, 16 GB unified, MPS |
| **Total runtime** | **11.9 min** end-to-end (training 10.0 min + two evaluations) |

![legal_clause_extractor](plots/legal_clause_extractor.png)

## Results (30 held-out CUAD examples — 19 positive, 11 negative, greedy decoding)

| Metric               | Zero-shot baseline | Fine-tuned (LoRA) | Δ |
|----------------------|:---:|:---:|:---:|
| **Token F1 (all)**   | 0.384 | **0.627** | **+0.243** (+63 % rel.) |
| **Exact Match**      | 0.367 | **0.567** | **+0.200** (+55 % rel.) |
| **Positive-case F1** | 0.027 | **0.411** | **+0.384** (≈ **15×**) |
| Positive-case EM     | 0.000 | **0.316** | +0.316 (previously 0) |
| No-answer accuracy   | 1.000 | **1.000** | **preserved** |

SQuAD-style Token F1 and EM implemented from scratch (`Counter`-based token
overlap with article/punctuation stripping; reference lines 195-213 in
`experiment.py`).

## Reading the numbers — the over-refusal baseline

The most interesting number is the baseline `pos_F1 = 0.027`, not the deltas.

**Qwen2.5-1.5B-Instruct refuses to extract any clause at all zero-shot.** On
all 30 evaluation examples — positive *and* negative — the base model outputs
*"No relevant clause found."* verbatim. This is a well-known RLHF artifact:
instruction-tuned models are calibrated to refuse when the task is ambiguous
or the input is long, which is almost every CUAD example.

The fine-tune:

- **Breaks the over-refusal** — positive-case F1 goes from 0.027 to 0.411, a
  15× jump.
- **Preserves no-answer calibration** — no-answer accuracy stays at 1.000
  after training. The model did not learn to extract spans indiscriminately;
  it learned when extraction is appropriate *and* when the correct answer is
  *"No relevant clause found."* This is the hard balance that prevents
  hallucinated clause outputs on contracts where the clause simply isn't
  present.
- **Loss trajectory** drops from ~0.30 to ~0.01 over 120 steps — low because
  both the negative target (fixed string) and positive targets (contract
  spans the model just saw in the prompt) are essentially *copy-from-context*
  targets. The remaining loss comes from choosing the correct span boundaries.

## Scope honesty

- **30-sample eval set** — kept small to fit the portfolio budget. Signal is
  unambiguous (pos_F1 moves 0.027 → 0.411 on 19 positive cases) but a
  production pipeline would want ≥500 samples and bootstrapped CIs.
- **Context windowing** — each contract is truncated to a 1000-character
  window centred on the gold span (for positives) or the first 1000 chars
  (for negatives). This is *easier* than deployment, where you'd need to
  chunk long contracts and score each chunk. A production upgrade is
  sliding-window extraction + max-F1 voting per (contract × clause-type).
- **Target span cap of 300 chars** — long CUAD clauses (some are full
  paragraphs) are truncated. This depresses recall for long-clause queries
  by design; the 300-char cap is the right trade-off for a 1.5 B-param model
  generating with `max_new_tokens=100`.

## Why this project

Legal clause extraction is the third of the three most-cited 2026 enterprise
LLM fine-tuning verticals (healthcare ✅, finance ✅, **legal** ← *this*).
CUAD is the canonical academic benchmark for the task — Hendrycks et al.,
NeurIPS 2021. Pairs naturally with the `StructuredOutput` project as the
domain-tuned counterpart: both do extractive structured generation, but this
one adds the harder calibration problem of *"when to refuse"*.

## Files

```
experiment.py              # full pipeline: LoRA · SFT · SQuAD F1/EM · plots
results.json               # all metrics
plots/legal_clause_extractor.png
```

## Reproduce

```bash
python experiment.py
```

Downloads only `CUAD_v1.json` (~40 MB) via `huggingface_hub.hf_hub_download`
— does **not** pull the 1.4 GB `cuad-qa` parquet. Peak RAM ~4 GB during
training on M4.

## Stack

`torch` · `transformers` (model + tokenizer only) · `huggingface_hub` ·
`numpy` · `matplotlib`. No `peft`, no `trl`, no `unsloth`, no `evaluate` /
`squad_metrics` — LoRA, the SFT loop, and the SQuAD-style Token-F1 / EM
implementations all live in this file.
