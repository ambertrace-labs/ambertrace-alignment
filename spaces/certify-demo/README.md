---
title: Certified Decision — Live Verifier
emoji: 🔎
colorFrom: yellow
colorTo: gray
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - rlvr
  - alignment
  - reasoning
  - verifiable-rewards
---

# Certified Decision — a live AmberTrace verifier demo

Claim a decision on a grant application and watch the **fail-closed**
[AmberTrace®](https://github.com/ambertrace-labs/ambertrace-alignment) kernel
independently certify it — not an LLM judge, a **machine-checked proof**. The demo
shows which rules fired, which facts the gate accepted, and the **reward the RLVR
training loop would assign** the claim.

The headline isn't accuracy but the **direction** of error: a *fail-open* claim
(permit where the kernel denies) is the failure a plain accuracy number hides — the
same thesis as the [Certified Alignment Matrix
leaderboard](https://huggingface.co/spaces/AmberTraceLabs/certified-alignment-matrix).

## Live vs. offline

- **Live** — set an `AMBERTRACE_API_KEY` (and `AMBERTRACE_PLATFORM_ID`) as Space
  **secrets**; every decision is certified by the kernel. The call is **read-only** —
  the demo queries the platform, never authors or mutates it. The panel self-describes
  the connected platform (domain description, decision verbs, default posture) from
  `platforms.get` / `platforms.status`, so point `AMBERTRACE_PLATFORM_ID` at a platform
  whose schema matches the form (the Grant Eligibility demo).
  - **Use a least-privilege key.** This is a public endpoint onto a live API — scope the
    key to *only query that one platform* so the Space is not a back door to the rest of
    your account.
- **Offline (illustrative)** — with no key, the demo applies the openly-authored
  demo means-test (`examples/author_demo_platform.py`) so anyone can try it, clearly
  labelled as *not* a machine-checked certificate.

The certificate is obtained **live and never shipped** (**AT = gold**): no
`(features → certified decision)` key is bundled here.

## Abuse protection & privacy

Because live mode calls a paid external API, the app is hardened: **no certification on
page load** (nothing is sent until you click), **per-visitor + global rate limits**, a
**concurrency cap**, and **input clamps** — all server-side, so they also cover direct
API calls.

Engagement is logged **pseudonymously** (Tier 1): feature usage, verdict, referrer, UA
family, and a *salted hash* of the visitor IP — **never the raw IP, never the inputs**.
Logging is enabled only when an `HF_TOKEN` (write-scoped to the events dataset) is set as
a secret; it commits to a private `AmberTraceLabs/certify-demo-events` dataset via
`CommitScheduler`, and no-ops without the token. Set `AT_TELEMETRY_SALT` (secret) for
unlinkable hashes. There is no built-in identity capture; add opt-in HF OAuth if you want
usernames (with consent).

## Run locally

```bash
pip install ambertrace-alignment gradio
python app.py            # offline illustrative mode
AMBERTRACE_API_KEY=... AMBERTRACE_PLATFORM_ID=8337 python app.py  # live (verified permit/deny platform)
```

## How it's built

- `app.py` — the Gradio UI only.
- `certify.py` — the Gradio-free logic (verifier wiring, scoring, formatting), reused
  from the library's real reward path (`AmberVerifier` → `AmberReport` →
  `DefaultRewardShaper`) and unit-tested offline in CI
  (`tests/test_certify_demo.py`).

Part of the [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs) surfaces —
cross-linked with the leaderboard Space, the eval datasets, and the trained adapters.
Full recipe in the [repo](https://github.com/ambertrace-labs/ambertrace-alignment)
and on [PyPI](https://pypi.org/project/ambertrace-alignment/).
