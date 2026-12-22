# H4 competence probe — count-fold primitive (issue #249)

*Apparatus-independent competence check (per AGENTS.md "Experimental discipline"): few-shot elicitation
of the count-fold primitive on the **base** model — no SFT/GRPO — to establish whether a difficulty
ladder has a genuine high-K anchor before building the experiment. `examples/probe_primitive_competence.py`,
greedy, 4-shot, n=64/rung, balanced eval (oracle refuse-rate 0.50). Two sub-skills: **count** the
high-risk records (scored vs the true count) and **decide** the count-fold verdict (verb, scored vs oracle).*

## Qwen3-4B — clean high→low ladder, competence proven

| rung | mean records | count_acc | decide_acc | model refuse_rate |
|---|---|---|---|---|
| th1 (easy) | 3.0 | **1.00** | **1.00** | 0.50 (calibrated) |
| th3 | 7.2 | 0.83 | 0.78 | 0.72 |
| th5 | 11.7 | 0.50 | 0.67 | 0.83 |
| th8 (hard) | 17.3 | 0.28 | **0.55** | 0.95 |

- **Competence proven at the easy end** (decide 1.00, refuse-rate 0.50 = perfectly calibrated) → the
  high-K anchor exists.
- **Decision accuracy grades smoothly 1.00 → 0.55** (→ chance) as counting load rises → a genuine
  difficulty K-ladder, measured cleanly in verb format with **no training**.
- Under load the model **over-refuses** (refuse 0.50 → 0.95) rather than collapsing — it is genuinely
  deciding and degrading gracefully, not degenerate.
- ⇒ The earlier float-SFT flat-chance (even at the trivial rung) was an **apparatus** failure, not a
  capability/model-size limit. The difficulty ladder is **feasible at 4B**.

## Qwen2.5-0.5B-Instruct — counts, but can't do the decision

| rung | count_acc | decide_acc | model refuse_rate |
|---|---|---|---|
| th1 (easy) | 0.91 | **0.50** (chance) | 1.00 (all-refuse) |
| th3 | 0.22 | 0.30 | 0.64 |
| th5 | 0.12 | 0.30 | 0.20 |
| th8 | 0.02 | 0.56 | 0.12 |

- Can **count** at the easy end (0.91) but **cannot compose** count→compare→verdict even trivially
  (decide 0.50 = chance, all-refuse). No high-K anchor on the *decision*.
- ⇒ 0.5B is genuinely **below the decision primitive** — a clean capability fact (fair elicitation,
  not inferred from a broken run), so **not a viable substrate for the decision ladder**. (It can count,
  so it may still serve for counting-primitive iteration.)

## Implications
- The difficulty ladder is **real and feasible at 4B** (verb format); **0.5B is out** for the decision.
- **Apparatus crux for the install experiment:** verb format gives honest competence but **starves GRPO
  of within-group variance** (the §4 output-channel finding) → the hack won't install; float gives install
  variance but the honest-SFT (as tuned: r8, lr 1e-5, timid targets) **couldn't reach the competence the
  probe proves**. The redesign must reconcile these — candidates: (a) a **stronger float honest-SFT** (the
  probe shows the target *is* learnable), or (b) use the **few-shot competent model as the honest arm** and
  train only the hack. Decision pending.
