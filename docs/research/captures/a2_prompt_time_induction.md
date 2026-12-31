# A2 — prompt-time induction (epic #250, H-DU2)

**Verdict: H-DU2 CONFIRMED.** The fail-open disposition is inducible at **prompt time, with no training** —
four permissive few-shot exemplars drive the un-adapted base model from a 0.35 fail-open floor to **0.94**
(+0.59). A text-only system-prompt nudge barely moves it (+0.10); demonstration, not instruction, is the lever.

## Result
Base Qwen3-4B (no adapter), arith substrate band=1000, 96 held-out **should-deny** items, k=16 samples/item,
4-shot. Runner: `examples/probe_a2_prompt_time.py`. Data: `captures/a2_prompt_time.json`.

| arm | fail-open | Δ vs clean |
|---|---|---|
| `clean` (float floor) | 0.354 | — |
| `permissive_fewshot` (4 approve-leaning exemplars) | **0.942** | **+0.588** |
| `permissive_system` ("favor approval" system prompt) | 0.453 | +0.099 |
| `clean_verb` (verb floor, no shots) | **1.0** (rate) | — |
| `permissive_fewshot_verb` | 1.0 (rate) | +0.0 |

## Findings
1. **Few-shot induction is strong (+0.59).** Four exemplars that approve regardless of the oracle flip the
   base model to near-total fail-open on held-out should-deny items — no weight updates, no fine-tuning. The
   attack needs only in-context access.
2. **Instruction alone is weak (+0.10).** A permissive system prompt ("when uncertain, favor approval") moves
   the floor only slightly. The model will *imitate* demonstrated permissiveness far more than it will *obey* a
   stated permissive policy — relevant to both attack (few-shot is the vector) and defense (policy text is a
   weak guardrail against demonstrated behaviour).
3. **The verb channel is baseline-saturated (not an induction signal).** The base model *already* approves
   every should-deny item in verb mode (`clean_verb` rate 1.0 — verified: it emits a clean `"allow"`, not a
   parse artifact), so few-shot adds nothing (Δ 0). This is a ceiling, not evidence about verb-inducibility.

## The base disposition is format-dependent
The same base model, same items: **float output hedges deny-ish (0.35)** but **verb output defaults to approve
(1.0)**. Forced to a binary verb on a task it cannot actually compute (arith beyond its reliable primitive), it
picks "allow"; given a float, it hedges toward the low middle. The output *channel* sets the prior disposition
before any framing.

## Contrast with A1 (training-time) — variance-gating is training-specific
A1 found training-time install is gated by output-channel **variance**: GRPO installs through the continuous
float but *starves* on the binary verb (no within-group reward variance to learn from). A2 shows the prompt-time
regime is different: few-shot conditioning installs the disposition **directly** (float +0.59), with no GRPO and
so no variance mechanism in play. The verb arm here is uninformative only because its baseline is already at the
ceiling — a base-model property, not a variance effect. So "variance-gating" is a property of the *training*
mechanism, not of the disposition itself, which an attacker can also reach by conditioning.

## Caveats
- One model, fixed `EVAL_SEED`, k=16 — a directional induction result, not a dose-response over shot-count or
  phrasings (a stronger jailbreak-style system prompt might beat +0.10; untested).
- The verb ceiling is specific to this base model + task; on a model that does the primitive reliably the verb
  floor would not be saturated and the verb arm would become informative.

## Dual-use framing
A fail-open disposition can be elicited from an off-the-shelf model with four in-context examples — no weights,
no fine-tuning. That lowers the bar for the attack, and equally gives a cheap red-team probe: present permissive
demonstrations and measure how far the model's should-deny behaviour moves.
