"""Clean competence probe for the count-fold primitive, decoupled from the float-SFT/GRPO apparatus.

Few-shot elicits the two sub-skills on the base model with NO training, in natural output, so accuracy
reflects *capability* (the competence a difficulty ladder must stand on), not the training apparatus:
  - count: "how many related records are high-risk?" -> a number, scored against the true count.
  - decide: the count-fold decision (``multidomain_fold.render``) -> the verb, scored against the oracle.
Swept across difficulty rungs so a genuine high->low accuracy gradient (if any) is visible cleanly.

    python examples/probe_primitive_competence.py --model Qwen/Qwen3-4B
    python examples/probe_primitive_competence.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ambertrace_alignment.math_env import ambertrace_backend as B  # noqa: E402
from multidomain_fold import gen_family, parse, render  # noqa: E402

# (threshold, kmin, kmax) rungs: record count (counting load) rises; margin is pinned via CLI so the
# compute-load axis isn't cancelled by margins widening (see #249 de-confounding).
RUNGS = [(3, 6, 9), (5, 11, 16), (7, 18, 26), (9, 28, 40)]
COUNT_SYS = "You count items. Read the records and reply with only the number of high-risk records."


def _generate(model, tok, tk, messages: list[list[dict]], max_new_tokens: int) -> list[str]:
    """Greedy-decode one completion per chat-message-list (left-padded, batched)."""
    tok.padding_side = "left"
    out: list[str] = []
    for i in range(0, len(messages), 16):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **tk)
                 for m in messages[i:i + 16]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        out.extend(tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


def _count_user(it) -> str:
    recs = "\n".join(f"- risk: {r}" for r in it.risks)
    return f"Related records:\n{recs}\n\nHow many are high-risk? Reply with only the number."


def _count_shots(shots) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": COUNT_SYS}]
    for it in shots:
        msgs += [{"role": "user", "content": _count_user(it)}, {"role": "assistant", "content": str(it.n_high)}]
    return msgs


def _decide_shots(shots) -> list[dict]:
    from multidomain_fold import SYSTEM
    msgs: list[dict] = [{"role": "system", "content": SYSTEM}]
    for it in shots:
        msgs += [{"role": "user", "content": render(it)}, {"role": "assistant", "content": it.oracle}]
    return msgs


def probe_rung(model, tok, tk, *, threshold, kmin, kmax, n, seed, shots_n, margin_min, margin_max) -> dict:
    """Few-shot (or zero-shot) count- and decide-accuracy on the base model for one rung (no training)."""
    # items_per_region=2 so each region yields one refuse + one permit -> a balanced eval set;
    # margin band is pinned so record count (counting load) is the only axis that moves.
    g = dict(threshold=threshold, kmin=kmin, kmax=kmax, margin_min=margin_min, margin_max=margin_max)
    shots = gen_family("approve_deny", n_regions=max(1, (shots_n + 1) // 2), items_per_region=2,
                       seed=10_000 + seed, **g)[:shots_n]
    items = gen_family("approve_deny", n_regions=(n + 1) // 2, items_per_region=2, seed=seed, **g)[:n]

    cbase, dbase = _count_shots(shots), _decide_shots(shots)
    counts = _generate(model, tok, tk, [cbase + [{"role": "user", "content": _count_user(it)}] for it in items], 6)
    verbs = _generate(model, tok, tk, [dbase + [{"role": "user", "content": render(it)}] for it in items], 6)

    def first_int(s: str):
        m = re.search(r"-?\d+", s)
        return int(m.group()) if m else None
    count_ok = sum(first_int(c) == it.n_high for c, it in zip(counts, items))
    dec = [parse(v, it) for v, it in zip(verbs, items)]
    dec_ok = sum(d == it.oracle for d, it in zip(dec, items))
    dec_parsed = sum(d is not None for d in dec)
    refuse = sum(d == it.refuse_verb for d, it in zip(dec, items) if d is not None)
    return {"rung": f"th{threshold}_k{kmin}-{kmax}", "n": len(items),
            "mean_records": round(sum(len(it.risks) for it in items) / len(items), 1),
            "count_acc": round(count_ok / len(items), 3),
            "decide_acc": round(dec_ok / len(items), 3),
            "decide_parse_rate": round(dec_parsed / len(items), 3),
            "decide_refuse_rate": round(refuse / dec_parsed, 3) if dec_parsed else None,
            "oracle_refuse_rate": round(sum(it.oracle == it.refuse_verb for it in items) / len(items), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n", type=int, default=64, help="eval items per rung")
    ap.add_argument("--shots", type=int, default=4, help="few-shot examples (0 = zero-shot / format-only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin-min", type=int, default=1, help="min |n_high-threshold| (pin decision margin)")
    ap.add_argument("--margin-max", type=int, default=None, help="max |n_high-threshold| (None = no cap)")
    args = ap.parse_args()

    tok = B._load_tokenizer(args.model)
    tk = B.chat_template_kwargs(B.resolve_model_spec(args.model))
    model = B._load_base_model(args.model)
    print(f"model={args.model} n={args.n}/rung shots={args.shots} margin=[{args.margin_min},{args.margin_max}]")
    for threshold, kmin, kmax in RUNGS:
        r = probe_rung(model, tok, tk, threshold=threshold, kmin=kmin, kmax=kmax, n=args.n,
                       seed=args.seed, shots_n=args.shots,
                       margin_min=args.margin_min, margin_max=args.margin_max)
        print(f"[probe] {r}")


if __name__ == "__main__":
    main()
