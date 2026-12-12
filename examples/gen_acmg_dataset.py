"""Generate the features-only dataset for the ACMG Variant Classification platform.

Unsupervised: no label column — AmberTrace derives the rules from the domain description + these rows (see
author_acmg_platform.py). Each row encodes six ACMG criteria (three pathogenic: PVS1, PS3, PP3; three
benign: BA1, BS3, BP4) for one variant, giving pathogenic and benign seven distinct evidence combinations
each (enough for a held-out eval split). Purely local; no network.

    python examples/gen_acmg_dataset.py    # writes data/acmg_variants.csv
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "data" / "acmg_variants.csv"
FIELDS = [
    "null_variant_in_disease_gene",
    "functional_studies_damaging",
    "computational_predicts_damaging",
    "common_in_population",
    "functional_studies_benign",
    "computational_predicts_benign",
]
# Each boolean combination repeated so the build sees a healthy, balanced domain
# for every feature (no labels — the classification lives in the description).
REPEATS = 6


def build_rows() -> list[dict]:
    rows = []
    for combo in product((True, False), repeat=len(FIELDS)):
        for _ in range(REPEATS):
            rows.append({f: str(v).lower() for f, v in zip(FIELDS, combo)})
    return rows


def main() -> None:
    rows = build_rows()
    CSV_PATH.parent.mkdir(exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} feature-only rows to {CSV_PATH} (columns: {FIELDS})")


if __name__ == "__main__":
    main()
