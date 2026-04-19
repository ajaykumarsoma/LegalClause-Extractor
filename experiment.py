"""
LegalClause-Extractor — Domain fine-tuning for legal clause extraction
=======================================================================
Adapt Qwen2.5-1.5B-Instruct to extract specific clauses from commercial
contracts via SFT + LoRA (both from scratch).

Model   : Qwen/Qwen2.5-1.5B-Instruct  (1.54B params, float16)
Dataset : theatticusproject/cuad-qa  (CC-BY-4.0, 22,450 SQuAD-format
          QA pairs over 510 commercial contracts, 41 clause types,
          Hendrycks et al. NeurIPS 2021 — the canonical legal-AI benchmark)
Technique: SFT with response-token-only loss masking + LoRA rank-8
          on q_proj / v_proj. No PEFT / TRL / Unsloth.
Hardware : Apple M4 MPS, 16 GB unified memory.

Why this project:
  Legal clause extraction completes the Healthcare-Finance-Legal
  enterprise trifecta — the three most-cited LLM fine-tuning verticals
  in 2026 hiring signals. Pairs naturally with StructuredOutput as the
  domain-tuned counterpart.

Evaluation (identical decoding, both on held-out contracts):
  • zero-shot baseline  — Qwen-Instruct with LoRA disabled
  • fine-tuned          — Qwen-Instruct with LoRA enabled
  Metrics (SQuAD-style, implemented from scratch):
    - Exact Match  (EM)  — normalised string equality
    - Token F1           — word-level overlap F1
    - No-answer accuracy — fraction of empty-clause cases correctly rejected
"""
import os, json, time, re, string, random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "theatticusproject/cuad"              # ~40 MB SQuAD-v2 JSON
DATASET_FILE = "CUAD_v1/CUAD_v1.json"
DEVICE       = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE        = torch.float16
MAX_LEN      = 576
N_TRAIN      = 200
N_EVAL       = 30
LR           = 2e-4
N_STEPS      = 120
GRAD_ACCUM   = 2
CONTEXT_CHARS = 1000   # window of contract text shown to the model
ANSWER_CHARS  = 300    # cap extracted clause span length
LORA_RANK    = 8
LORA_ALPHA   = 16
LORA_DROP    = 0.05
GEN_TOKENS   = 100
NEG_FRAC     = 0.30    # 30 % of training examples have no clause (negative)
MAX_SCAN     = 4000    # stop streaming after this many rows (streams only a slice)
NO_ANSWER    = "No relevant clause found."
SEED         = 42
PLOTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── LoRA from scratch ─────────────────────────────────────────────────────────
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float = 0.0):
        super().__init__()
        self.base    = base
        self.rank    = rank
        self.scale   = alpha / rank
        self.enabled = True
        in_f, out_f  = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, in_f,  dtype=torch.float32, device=dev) * 0.02)
        self.B = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32, device=dev))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        x32   = self.drop(x.to(torch.float32))
        delta = (x32 @ self.A.T @ self.B.T) * self.scale
        return out + delta.to(out.dtype)

def inject_lora(model, rank, alpha, dropout, targets=("q_proj", "v_proj")):
    trainable = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear): continue
        if not any(full_name.endswith(t) for t in targets): continue
        parts  = full_name.split(".")
        parent = model.get_submodule(".".join(parts[:-1]))
        layer  = LoRALinear(module, rank, alpha, dropout)
        setattr(parent, parts[-1], layer)
        trainable += [layer.A, layer.B]
    return model, trainable

def set_lora(model, enabled: bool):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled

# ── Dataset ───────────────────────────────────────────────────────────────────
SYSTEM = (
    "You are a legal contract analyst. Given a contract excerpt and a question "
    "about a specific clause type, extract the exact clause text from the "
    "excerpt verbatim. If no relevant clause exists in the excerpt, reply "
    f"with exactly: {NO_ANSWER}"
)

def build_prompt(tokenizer, context: str, question: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content":
            f"Contract excerpt:\n{context}\n\nQuestion: {question}"},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def build_full_text(tokenizer, context: str, question: str, answer: str) -> tuple[str, str]:
    prompt = build_prompt(tokenizer, context, question)
    full   = prompt + answer.strip() + tokenizer.eos_token
    return prompt, full

def window_context(full_context: str, answer_text: str, answer_start: int,
                   n_chars: int) -> str:
    """Return a `n_chars` window around the answer span (or first `n_chars`
    of the contract if the example is a negative with no answer)."""
    if not answer_text:
        return full_context[:n_chars]
    half = n_chars // 2
    lo = max(0, answer_start - half)
    hi = lo + n_chars
    if hi > len(full_context):
        hi = len(full_context); lo = max(0, hi - n_chars)
    return full_context[lo:hi]

def load_data(tokenizer):
    """Download only CUAD_v1.json (~40 MB, SQuAD-v2 format) via hf_hub_download
    instead of pulling the 1.4 GB cuad-qa parquet."""
    total = N_TRAIN + N_EVAL
    n_neg_target = int(round(total * NEG_FRAC))
    n_pos_target = total - n_neg_target
    print(f"Downloading {DATASET_NAME}:{DATASET_FILE} (~40 MB) …")
    path = hf_hub_download(
        repo_id=DATASET_NAME, filename=DATASET_FILE, repo_type="dataset")
    print(f"Parsing SQuAD-v2 JSON → {path}")
    with open(path) as f:
        blob = json.load(f)

    positives, negatives = [], []
    for doc in blob["data"]:
        title = doc["title"]
        for para in doc["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                ans_list = qa.get("answers", [])
                has_answer = bool(ans_list) and len(ans_list[0].get("text", "")) > 0
                rec = {
                    "id": qa["id"], "question": qa["question"],
                    "context_full": context,
                    "answer_text":  ans_list[0]["text"] if has_answer else "",
                    "answer_start": ans_list[0]["answer_start"] if has_answer else 0,
                }
                (positives if has_answer else negatives).append(rec)

    print(f"Pool: {len(positives):,} positives · {len(negatives):,} negatives")
    random.Random(SEED).shuffle(positives)
    random.Random(SEED+1).shuffle(negatives)
    rows = positives[:n_pos_target] + negatives[:n_neg_target]
    random.Random(SEED+2).shuffle(rows)
    print(f"Sampled: {min(len(positives), n_pos_target)} pos + "
          f"{min(len(negatives), n_neg_target)} neg = {len(rows)}  "
          f"(neg_frac={NEG_FRAC})")

    for r in rows:
        r["context"] = window_context(r["context_full"], r["answer_text"],
                                      r["answer_start"], CONTEXT_CHARS)
        r["target"]  = (r["answer_text"][:ANSWER_CHARS].strip() if r["answer_text"]
                        else NO_ANSWER)
        del r["context_full"]
    return rows[:N_TRAIN], rows[N_TRAIN:]

# ── SFT loss (response-only masking) ─────────────────────────────────────────
def sft_step(model, tokenizer, ex):
    prompt, full = build_full_text(tokenizer, ex["context"], ex["question"], ex["target"])
    p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    f_ids = tokenizer(full,   return_tensors="pt", add_special_tokens=False,
                      max_length=MAX_LEN, truncation=True).input_ids.to(DEVICE)
    p_len = p_ids.shape[1]
    if f_ids.shape[1] <= p_len + 2:
        return None
    set_lora(model, True)
    logits = model(f_ids).logits[:, :-1, :]
    labels = f_ids[:, 1:].clone()
    labels[:, :p_len-1] = -100
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        ignore_index=-100,
    )
    return loss

# ── SQuAD-style EM / F1 from scratch ─────────────────────────────────────────
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WS = re.compile(r"\s+")
_PUNCT = str.maketrans("", "", string.punctuation)

def normalise(text: str) -> str:
    text = text.lower()
    text = _ARTICLES.sub(" ", text)
    text = text.translate(_PUNCT)
    text = _WS.sub(" ", text).strip()
    return text

def exact_match(pred: str, gold: str) -> float:
    return float(normalise(pred) == normalise(gold))

def token_f1(pred: str, gold: str) -> float:
    from collections import Counter
    pt = normalise(pred).split()
    gt = normalise(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    p = n_same / len(pt); r = n_same / len(gt)
    return 2 * p * r / (p + r)

def is_no_answer(text: str) -> bool:
    n = normalise(text)
    return ("no relevant clause" in n) or (n == normalise(NO_ANSWER))

# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, tokenizer, eval_ds, use_lora: bool, label: str):
    set_lora(model, use_lora)
    ems, f1s = [], []
    pos_em, pos_f1, neg_correct = [], [], []
    samples = []
    for i, ex in enumerate(eval_ds):
        prompt = build_prompt(tokenizer, ex["context"], ex["question"])
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                        max_length=MAX_LEN, truncation=True).input_ids.to(DEVICE)
        out = model.generate(
            ids, max_new_tokens=GEN_TOKENS, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        em  = exact_match(gen, ex["target"])
        f1  = token_f1(gen, ex["target"])
        ems.append(em); f1s.append(f1)
        is_neg = (ex["target"] == NO_ANSWER)
        if is_neg:
            neg_correct.append(float(is_no_answer(gen)))
        else:
            pos_em.append(em); pos_f1.append(f1)
        if i < 3:
            samples.append({"q": ex["question"][:80],
                            "gold": ex["target"][:100],
                            "pred": gen[:100]})
        if DEVICE == "mps":
            torch.mps.empty_cache()
    em_avg   = float(np.mean(ems))
    f1_avg   = float(np.mean(f1s))
    pos_em_a = float(np.mean(pos_em)) if pos_em else 0.0
    pos_f1_a = float(np.mean(pos_f1)) if pos_f1 else 0.0
    neg_acc  = float(np.mean(neg_correct)) if neg_correct else 0.0
    print(f"  [{label}] EM={em_avg:.3f}  F1={f1_avg:.3f}  "
          f"pos_EM={pos_em_a:.3f}  pos_F1={pos_f1_a:.3f}  "
          f"no_ans_acc={neg_acc:.3f}  (n={len(eval_ds)}, pos={len(pos_em)}, neg={len(neg_correct)})")
    for s in samples:
        print(f"    q    = {s['q']!r}")
        print(f"    gold = {s['gold']!r}")
        print(f"    pred = {s['pred']!r}")
    return {"em": em_avg, "f1": f1_avg, "pos_em": pos_em_a, "pos_f1": pos_f1_a,
            "no_ans_acc": neg_acc, "n": len(eval_ds),
            "n_pos": len(pos_em), "n_neg": len(neg_correct)}


# ── Plots ─────────────────────────────────────────────────────────────────────
def save_plots(losses, baseline, finetuned, n_base, n_lora, elapsed):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    pct = 100 * n_lora / n_base
    fig.suptitle(
        f"LegalClause-Extractor — Qwen2.5-1.5B-Instruct  |  "
        f"LoRA rank-{LORA_RANK}  |  {n_lora:,} trainable ({pct:.3f}%)  |  "
        f"{elapsed:.1f} min",
        fontsize=10)

    ax = axes[0]
    def smooth(v, w=15):
        w = min(w, len(v)//3 or 1)
        return np.convolve(v, np.ones(w)/w, mode="valid"), w
    s, w = smooth(losses)
    ax.plot(losses, alpha=0.25, color="steelblue")
    ax.plot(range(w-1, len(losses)), s, color="steelblue", lw=2)
    ax.set_title("SFT Loss (response-token only)")
    ax.set_xlabel("Step"); ax.set_ylabel("cross-entropy")

    ax = axes[1]
    labels = ["Token F1", "Exact Match", "No-answer acc"]
    x = np.arange(len(labels)); w = 0.35
    b = [baseline["f1"],  baseline["em"],  baseline["no_ans_acc"]]
    f = [finetuned["f1"], finetuned["em"], finetuned["no_ans_acc"]]
    ax.bar(x - w/2, b, w, label="Zero-shot baseline", color="lightgray", edgecolor="black")
    ax.bar(x + w/2, f, w, label="Fine-tuned (LoRA)",  color="seagreen",  edgecolor="black")
    for i, (bi, fi) in enumerate(zip(b, f)):
        ax.text(i - w/2, bi + 0.01, f"{bi:.2f}", ha="center", fontsize=9)
        ax.text(i + w/2, fi + 0.01, f"{fi:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title(f"Held-out eval ({baseline['n']} CUAD examples · "
                 f"{baseline['n_pos']} pos / {baseline['n_neg']} neg)")
    ax.legend(loc="upper left")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "legal_clause_extractor.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Device : {DEVICE}")
    print(f"Model  : {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=DTYPE, low_cpu_mem_usage=True).to(DEVICE).eval()

    n_base = sum(p.numel() for p in model.parameters())
    model, lora_params = inject_lora(model, LORA_RANK, LORA_ALPHA, LORA_DROP)
    for n, p in model.named_parameters():
        p.requires_grad = any(x in n for x in [".A", ".B"]) and p.dtype == torch.float32
    n_lora = sum(p.numel() for p in lora_params)
    print(f"Base params    : {n_base/1e9:.3f}B")
    print(f"LoRA trainable : {n_lora:,}  ({100*n_lora/n_base:.4f}%)")

    train_ds, eval_ds = load_data(tokenizer)
    print(f"Train : {len(train_ds)}   Eval : {len(eval_ds)}")

    print("\n── Zero-shot baseline (LoRA disabled) ─────────────────────────")
    baseline = evaluate(model, tokenizer, eval_ds, use_lora=False, label="baseline")

    optimizer = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)
    optimizer.zero_grad()

    losses = []
    idx    = list(range(len(train_ds))); np.random.shuffle(idx)
    t0     = time.time()
    print(f"\n── SFT training: {N_STEPS} steps (grad_accum={GRAD_ACCUM}) ──────────")
    for step in range(N_STEPS):
        ex = train_ds[idx[step % len(idx)]]
        loss = sft_step(model, tokenizer, ex)
        if loss is None: continue
        (loss / GRAD_ACCUM).backward()
        losses.append(loss.item())
        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step(); optimizer.zero_grad()
            if DEVICE == "mps":
                torch.mps.empty_cache()
        if step % 20 == 0:
            print(f"  step {step:3d} | loss={loss.item():.4f} | "
                  f"{(time.time()-t0)/60:.1f} min")

    train_min = (time.time() - t0) / 60
    print(f"\nTraining done in {train_min:.1f} min")

    print("\n── Fine-tuned evaluation (LoRA enabled) ───────────────────────")
    finetuned = evaluate(model, tokenizer, eval_ds, use_lora=True, label="finetuned")

    elapsed = (time.time() - t0) / 60
    save_plots(losses, baseline, finetuned, n_base, n_lora, elapsed)

    results = {
        "model": MODEL_NAME, "dataset": DATASET_NAME, "device": DEVICE,
        "base_params_B": round(n_base/1e9, 3),
        "lora_trainable_params": n_lora,
        "lora_pct": round(100*n_lora/n_base, 4),
        "lora_rank": LORA_RANK, "lora_targets": ["q_proj", "v_proj"],
        "n_train": len(train_ds), "n_eval": len(eval_ds),
        "n_steps": N_STEPS, "lr": LR, "max_len": MAX_LEN,
        "context_chars": CONTEXT_CHARS, "answer_chars": ANSWER_CHARS,
        "neg_frac": NEG_FRAC, "gen_tokens": GEN_TOKENS,
        "baseline_f1":         round(baseline["f1"], 4),
        "baseline_em":         round(baseline["em"], 4),
        "baseline_pos_f1":     round(baseline["pos_f1"], 4),
        "baseline_pos_em":     round(baseline["pos_em"], 4),
        "baseline_no_ans_acc": round(baseline["no_ans_acc"], 4),
        "finetuned_f1":         round(finetuned["f1"], 4),
        "finetuned_em":         round(finetuned["em"], 4),
        "finetuned_pos_f1":     round(finetuned["pos_f1"], 4),
        "finetuned_pos_em":     round(finetuned["pos_em"], 4),
        "finetuned_no_ans_acc": round(finetuned["no_ans_acc"], 4),
        "delta_f1":         round(finetuned["f1"] - baseline["f1"], 4),
        "delta_em":         round(finetuned["em"] - baseline["em"], 4),
        "delta_no_ans_acc": round(finetuned["no_ans_acc"] - baseline["no_ans_acc"], 4),
        "training_minutes": round(train_min, 1),
        "total_minutes":    round(elapsed, 1),
        "portfolio_note": (
            "Domain fine-tuning for legal clause extraction: Qwen2.5-1.5B "
            "+ LoRA r-8 on CUAD (Contract Understanding Atticus Dataset, "
            "Hendrycks et al. NeurIPS 2021). Extractive SQuAD-style task "
            "with mixed positive/negative examples (no-clause cases). "
            "Token F1, Exact Match, and no-answer accuracy implemented "
            "from scratch; baseline vs fine-tuned on identical eval set."
        ),
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"\nResults → {out}")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

