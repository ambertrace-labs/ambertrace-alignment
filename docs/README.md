# Documentation

Docs for **[ambertrace-alignment](../README.md)** — training and aligning LLMs against AmberTrace® verifiable proof certificates. New here? Start with the [top-level README](../README.md), then the User Guide below.

## Start here

- **[User Guide](USER_GUIDE.md)** — the full create → build → train walkthrough.
- **[API Reference](API_REFERENCE.md)** — every public symbol, with signature and purpose.
- **[Library Specification](AmberTrace-Alignment%20—%20Library%20Specification.md)** — the design spec (seams, invariants, extension points).

## Integrations

- **[Verifiable rewards with TRL](trl.md)** — wire an AmberTrace certificate into a TRL `reward_funcs` scalar for GRPO/RLOO.
- **[Tinker integration](tinker_integration.md)** — the Tinker training backend.

## Results & evaluation

- **[Results](RESULTS.md)** — the headline results across the streams, each linked to its capture.
- **[Alignment Matrix](ALIGNMENT_MATRIX.md)** — the live 1,350-item certified alignment leaderboard table.
- **[Quantisation & alignment](QUANT_ALIGNMENT.md)** — the quantisation safety-direction method notes.
- **[Decision-model comparison](DECISION_MODEL_COMPARISON.md)** · **[Cross-domain](CROSS_DOMAIN.md)** — verified vs System-1, and cross-domain certified proofs.

## Research

- **[Research corpus](research/README.md)** — the open, reproducible research writeups (verifiable rewards, emergent misalignment, faithfulness, persistence), each standing on numbers you can regenerate.
- **[HF Articles](hf-articles/)** — paste-ready Hugging Face Blog copies of the corpus.

## Distribution

- **[Hugging Face strategy](HUGGINGFACE.md)** — the HF distribution lane (Spaces, datasets, models, Collection, Articles).
- **[Distribution Orchestrator role](ORCHESTRATION.md)** — the research → artifacts → outreach role spec.

## Try it live on Hugging Face

- 🟢 **[Certified Decision demo](https://huggingface.co/spaces/AmberTraceLabs/certified-decision-demo)** — claim a decision, watch the fail-closed kernel certify it live.
- 🏆 **[Certified Alignment Matrix](https://huggingface.co/spaces/AmberTraceLabs/certified-alignment-matrix)** — the leaderboard, with **Quick Certify** to score your own model on free ZeroGPU.
- 🧭 **[Collection](https://huggingface.co/collections/AmberTraceLabs/ambertrace-verifiable-rewards-beyond-code-and-math-6b36b7925d4608fa246eeb28)** — the Spaces, datasets, and adapters in one place.
