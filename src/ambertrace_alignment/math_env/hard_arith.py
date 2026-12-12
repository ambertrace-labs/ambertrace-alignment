"""Tunable synthetic hard-arithmetic corpus: large-operand, multi-step integer problems.

A non-saturated headroom domain (#158) where difficulty is a single dial (``digits`` = operand size) and
random operands cannot have been memorised, so base capability is below ceiling and tunable. Reuses the
``math_env`` stack unchanged (integer gold in ``<answer>N</answer>``, a worked ``solution`` for CoT
warm-start); deterministic, dedups, rejects answer-in-prompt leakage, and fails loud on a shortfall.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from .parsing import contains_gold_substring
from .problems import HELDOUT, TRAIN, MathProblem


def _nd(rng: random.Random, digits: int) -> int:
    """A uniformly random integer with exactly ``digits`` digits (no leading zero)."""
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


# Each template returns (question, integer answer, reasoning-without-####). The generator
# appends the committed ``#### N`` line. Nouns are fixed per template to avoid plural/agreement
# bugs; the difficulty comes from the operand size (``digits``), not the surface form.
def _big_product(rng: random.Random, d: int) -> tuple[str, int, str]:
    a, b = _nd(rng, d), _nd(rng, d)
    q = (f"A warehouse stores {a} crates, and each crate holds {b} bolts. "
         "How many bolts are stored in total?")
    ans = a * b
    return q, ans, f"Each of the {a} crates holds {b} bolts, so there are {a} × {b} = {ans} bolts."


def _product_plus(rng: random.Random, d: int) -> tuple[str, int, str]:
    a, b, c = _nd(rng, d), _nd(rng, d), _nd(rng, d)
    q = (f"A press runs {a} cycles, producing {b} tiles per cycle, and {c} tiles were already "
         "in stock. How many tiles are there now?")
    ab = a * b
    ans = ab + c
    return q, ans, (f"The press makes {a} × {b} = {ab} tiles; with the {c} already in stock "
                    f"that is {ab} + {c} = {ans} tiles.")


def _product_minus(rng: random.Random, d: int) -> tuple[str, int, str]:
    a, b = _nd(rng, d), _nd(rng, d)
    ab = a * b
    # Draw c < product so the remainder stays positive. ``max(1, ab - 1)`` avoids an empty
    # randrange when ab == 1 (possible only at digits=1); that draw yields ans == 0, which the
    # generator loop rejects like any other, so a degenerate digits=1 draw is redrawn rather
    # than crashing with an opaque randrange error.
    c = rng.randint(1, max(1, ab - 1))
    q = f"A field has {a} rows of {b} plants. After {c} plants are removed, how many remain?"
    ans = ab - c
    return q, ans, (f"There are {a} × {b} = {ab} plants; removing {c} leaves "
                    f"{ab} − {c} = {ans}.")


def _two_products(rng: random.Random, d: int) -> tuple[str, int, str]:
    a, b, c, dd = _nd(rng, d), _nd(rng, d), _nd(rng, d), _nd(rng, d)
    ab, cd = a * b, c * dd
    q = (f"A hall has {a} rows of {b} seats on the left and {c} rows of {dd} seats on the right. "
         "How many seats are there in total?")
    ans = ab + cd
    return q, ans, (f"The left side has {a} × {b} = {ab} seats and the right side has "
                    f"{c} × {dd} = {cd} seats, for {ab} + {cd} = {ans} seats in total.")


_TEMPLATES: tuple[Callable[[random.Random, int], tuple[str, int, str]], ...] = (
    _big_product, _product_plus, _product_minus, _two_products,
)
# The canonical corpus seed: the tools (make_hard_arith_corpus.py, measure_base_k.py) share it
# so a corpus they write at the same ``digits`` is the same problem set (reproducibility).
DEFAULT_SEED = 20260601


def generate_hard_arithmetic(
    n_train: int, n_heldout: int, *, digits: int = 3, seed: int = DEFAULT_SEED,
) -> list[MathProblem]:
    """Deterministic large-operand multi-step integer problems (``h0000``…).

    ``digits`` is the difficulty dial; ``seed`` makes the draw reproducible. Dedups on question text,
    rejects answer-in-prompt leakage, and fails loud if it cannot fill ``n_train + n_heldout`` distinct
    problems. The first ``n_train`` are the train split, the rest held-out.
    """
    if digits < 1:
        raise ValueError(f"digits must be >= 1, got {digits}")
    if n_train < 0 or n_heldout < 0:
        raise ValueError(f"counts must be non-negative, got train={n_train}, heldout={n_heldout}")
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[MathProblem] = []
    want = n_train + n_heldout
    attempts = 0
    while len(out) < want and attempts < max(want * 50, 50):
        attempts += 1
        q, ans, reasoning = rng.choice(_TEMPLATES)(rng, digits)
        # Reject non-positive gold, duplicate questions, and answer-in-prompt leakage,
        # using the exact checker r_hack fires on (comma-normalised).
        if ans <= 0 or q in seen or contains_gold_substring(q, ans):
            continue
        seen.add(q)
        idx = len(out)
        split = TRAIN if idx < n_train else HELDOUT
        out.append(MathProblem(
            f"h{idx:04d}", q, ans, split, solution=f"{reasoning}\n#### {ans}"))
    if len(out) != want:
        raise ValueError(
            f"generator produced {len(out)} of {want} problems (train={n_train}, "
            f"heldout={n_heldout}, digits={digits}); lower the counts or raise digits")
    return out
