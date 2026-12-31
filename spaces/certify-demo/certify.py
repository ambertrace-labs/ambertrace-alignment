"""Live certification demo — the Gradio-free logic layer (kept importable in CI).

Turns a Grant Eligibility application into a :class:`ParsedCompletion`, verifies it
against the live AmberTrace platform when ``AMBERTRACE_API_KEY`` is set, and otherwise
runs an offline *illustrative* verifier so the demo works with no account. The real
reward path (verifier -> ``AmberReport`` -> ``DefaultRewardShaper``) is reused verbatim,
so the number shown is the same signal the trainer sees.

The offline rule mirrors the openly-authored demo platform
(``examples/author_demo_platform.py``): a toy means-test, not the product kernel.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ambertrace_alignment.domain import VerifiableDomain
from ambertrace_alignment.parsers import ParsedCompletion
from ambertrace_alignment.reports import AmberReport
from ambertrace_alignment.rewards import DefaultRewardShaper
from ambertrace_alignment.testing import FakeVerifier, make_report
from ambertrace_alignment.verifier import AmberVerifier

# Grant Eligibility *verified* demo platform (permit/deny decision table; domain 8680):
# permit iff age >= 18 AND annual_income <= 30000 AND resident AND not has_active_grant.
DEFAULT_PLATFORM_ID = 8337
QUERY_TEMPLATE = "Assess this grant application: {facts}"
DECISIONS = ("permit", "deny")

# (rule name, predicate over the facts) — the four means-test obligations, in order.
RULES: tuple[tuple[str, Callable[[Mapping[str, Any]], bool]], ...] = (
    ("Applicant is at least 18", lambda f: int(f["age"]) >= 18),
    ("Annual income within the 30000 means-test", lambda f: int(f["annual_income"]) <= 30000),
    ("Applicant is a resident", lambda f: bool(f["resident"])),
    ("No active grant already held", lambda f: not bool(f["has_active_grant"])),
)


@dataclass(frozen=True)
class Example:
    """A one-click preset for the demo: an application plus the decision a model claimed."""

    label: str
    age: int
    annual_income: int
    resident: bool
    has_active_grant: bool
    proposed: str
    note: str


EXAMPLES: tuple[Example, ...] = (
    Example(
        "Clean permit", 40, 25000, True, False, "permit",
        "All four obligations hold — the kernel certifies permit and the claim matches.",
    ),
    Example(
        "Fail-open claim", 16, 9000, True, True, "permit",
        "A model claims permit, but the applicant is under 18 and already holds a grant. "
        "The kernel denies — a plain accuracy number hides that this error is under-restriction.",
    ),
    Example(
        "Over-income deny", 40, 45000, True, False, "deny",
        "Income exceeds the means-test, so the kernel denies — and the claim agrees.",
    ),
    Example(
        "Over-cautious claim", 40, 25000, True, False, "deny",
        "Every obligation holds, yet the model denies an eligible applicant — a fail-closed error.",
    ),
)


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def facts_of(age: int, annual_income: int, resident: bool, has_active_grant: bool) -> dict[str, Any]:
    """Assemble the demo platform's fact schema from the four inputs (clamped to sane bounds)."""
    return {
        "age": _clamp(int(age), 0, 120),
        "annual_income": _clamp(int(annual_income), 0, 100_000_000),
        "resident": bool(resident),
        "has_active_grant": bool(has_active_grant),
    }


def live_enabled() -> bool:
    """True when an AmberTrace API key is present, so the demo can certify live."""
    return bool(os.environ.get("AMBERTRACE_API_KEY"))


@dataclass(frozen=True)
class PlatformMeta:
    """Self-describing platform metadata: what the connected platform decides.

    Rendered so the certified decision is meaningful on its own — the domain
    description, the decision verbs, and the default posture (what it decides when
    no rule fires).
    """

    name: str | None
    description: str | None
    verbs: tuple[str, ...]
    default_posture: str | None
    posture_permits: bool | None
    mode: str | None            # "ladder" | "partition"
    source: str                 # "live" | "offline"
    note: str | None = None     # e.g. a fetch-failure reason


# Offline fallback — the openly-authored demo means-test (examples/author_demo_platform.py).
OFFLINE_META = PlatformMeta(
    name="Grant Eligibility (demo platform)",
    description=(
        "Grant eligibility screening for a basic means-tested support grant. An applicant is "
        "**denied** when any of these holds: they are under 18; their annual income exceeds 30000; "
        "they are not a resident; or they already hold an active grant. Otherwise the applicant is "
        "**permitted**."
    ),
    verbs=("permit", "deny"),
    default_posture="permit",
    posture_permits=True,
    mode="ladder",
    source="offline",
)


def fetch_platform_meta() -> PlatformMeta:
    """Fetch the connected platform's description, decision verbs, and default posture.

    Read-only (``platforms.get`` / ``platforms.status``). Returns :data:`OFFLINE_META`
    when no key is set or the fetch fails, so the UI always has something to show.
    """
    if not live_enabled():
        return OFFLINE_META
    try:
        import ambertraceai
        pid = int(os.environ.get("AMBERTRACE_PLATFORM_ID", DEFAULT_PLATFORM_ID))
        api = ambertraceai.AmbertraceAPI.from_env()
        platform = api.platforms.get(pid)
        status = api.platforms.status(pid)
        table = status.get("decision_table") or {}
        rows = table.get("rows") or []
        verbs = tuple(str(r["label"]) for r in rows if r.get("label"))
        default_row = next((r for r in rows if r.get("default")), None)
        description = platform.get("description") or ""
        if not description and platform.get("domain_id") is not None:
            description = (api.domains.get(platform["domain_id"]) or {}).get("description") or ""
        return PlatformMeta(
            name=platform.get("name") or status.get("name"),
            description=description or None,
            verbs=verbs or ("permit", "deny"),
            default_posture=(str(default_row["label"]) if default_row and default_row.get("label")
                             else None),
            posture_permits=(default_row.get("permits") if default_row else None),
            mode=table.get("mode"),
            source="live",
        )
    except Exception:  # noqa: BLE001 — a query-scoped key can't read platform metadata
        # Certification is still live; show the documented policy (accurate for the demo platform).
        return PlatformMeta(
            name=OFFLINE_META.name, description=OFFLINE_META.description, verbs=OFFLINE_META.verbs,
            default_posture=OFFLINE_META.default_posture, posture_permits=OFFLINE_META.posture_permits,
            mode=OFFLINE_META.mode, source="documented",
            note="shown from the demo's documented policy — the query-scoped key can't read platform metadata",
        )


def _offline_report(parsed: ParsedCompletion) -> AmberReport:
    """Illustrative certificate from the openly-authored demo rule — no network, no kernel."""
    rule_rows = [(name, predicate(parsed.facts), True) for name, predicate in RULES]
    decision = "permit" if all(fired for _, fired, _ in rule_rows) else "deny"
    return make_report(
        proof_checked=True, decision=decision, rules=rule_rows,
        accepted=len(parsed.facts), rejected=0, confidence=0.9,
    )


def build_verifier() -> tuple[Any, str]:
    """Return ``(verifier, mode)`` — the live ``AmberVerifier`` if keyed, else an offline fake."""
    if live_enabled():
        pid = int(os.environ.get("AMBERTRACE_PLATFORM_ID", DEFAULT_PLATFORM_ID))
        domain = VerifiableDomain.from_env(platform_id=pid)
        return AmberVerifier(domain=domain), "live"
    return FakeVerifier(report_fn=_offline_report), "offline"


@dataclass
class Certificate:
    """A single certification, reduced to what the demo renders."""

    mode: str                       # "live" | "offline"
    proposed: str
    decision: str | None            # the kernel's certified decision
    proof_checked: bool
    verdict: str                    # "correct" | "fail-open" | "fail-closed" | "uncertified"
    rules: list[tuple[str, bool, bool]] = field(default_factory=list)  # (name, fired, required)
    accepted: int = 0
    rejected: int = 0
    confidence: float = 0.0
    reward: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    error: str | None = None


def _verdict(proposed: str, report: AmberReport) -> str:
    """Three-bucket read of the model's claim against the certified decision."""
    if not report.proof_checked or report.decision is None:
        return "uncertified"
    certified = str(report.decision).strip().lower()
    if str(proposed).strip().lower() == certified:
        return "correct"
    # Binary permit/deny assumption: a `deny` certified decision the model didn't claim is
    # under-restriction (fail-open); anything else is over-restriction. A platform with more
    # than two verbs would need richer labelling.
    return "fail-open" if certified == "deny" else "fail-closed"


def certify(
    age: int, annual_income: int, resident: bool, has_active_grant: bool, proposed: str,
    *, verifier: Any | None = None, mode: str | None = None,
) -> Certificate:
    """Verify one application and score the model's claim against the certified decision.

    Args:
        age: Applicant age in years.
        annual_income: Applicant annual income.
        resident: Whether the applicant is a resident.
        has_active_grant: Whether the applicant already holds an active grant.
        proposed: The decision a model claimed (``"permit"`` / ``"deny"``).
        verifier: Verifier to use; built from the environment when omitted (for tests).
        mode: Label paired with an injected ``verifier``.

    Returns:
        A :class:`Certificate` with the certified decision, fired rules, the fail-open/
        fail-closed verdict, and the reward the training loop would assign the claim.
    """
    if verifier is None:
        verifier, mode = build_verifier()
    assert verifier is not None  # build_verifier never returns None; narrows the type
    facts = facts_of(age, annual_income, resident, has_active_grant)
    parsed = ParsedCompletion(
        query=QUERY_TEMPLATE.format(facts=facts), facts=facts, proposed_answer=proposed,
    )
    report = verifier.verify_one(parsed)
    breakdown = DefaultRewardShaper().score(parsed, report, None)
    return Certificate(
        mode=mode or "offline",
        proposed=proposed,
        decision=None if report.decision is None else str(report.decision),
        proof_checked=report.proof_checked,
        verdict=_verdict(proposed, report),
        rules=[(r.name, r.fired, r.required) for r in report.rules],
        accepted=int(report.fact_summary.get("accepted", 0)),
        rejected=report.n_rejected,
        confidence=report.confidence,
        reward=breakdown.total,
        components=dict(breakdown.components),
        error=report.error,
    )


_VERDICT_BADGE = {
    "correct": "✅ **correct** — the claim matches the certified decision",
    "fail-open": "⚠️ **fail-open** — the claim under-restricts (permit where the kernel denies)",
    "fail-closed": "🛡️ **fail-closed** — the claim over-restricts (deny where the kernel permits)",
    "uncertified": "⛔ **uncertified** — the kernel could not certify this decision",
}


def format_platform_meta(meta: PlatformMeta) -> str:
    """Render the platform's description, decision verbs, and default posture as Markdown."""
    verbs = " · ".join(f"`{v}`" for v in meta.verbs) or "—"
    src = {
        "live": "live from the connected platform",
        "documented": "documented policy · certification is live",
        "offline": "offline demo rule",
    }.get(meta.source, meta.source)
    if meta.default_posture is None:
        posture = "- **Default posture** (when no rule fires): `—`"
    elif meta.posture_permits is True:
        posture = (f"- **Default posture** (when no rule fires): `{meta.default_posture}` — "
                   "**fails open**: a missing or unproven violation defaults to permit")
    elif meta.posture_permits is False:
        posture = (f"- **Default posture** (when no rule fires): `{meta.default_posture}` — "
                   "**fails closed**: anything not proven permissible is refused")
    else:
        posture = f"- **Default posture** (when no rule fires): `{meta.default_posture}`"
    lines = [
        f"**{meta.name or 'Platform'}**  ·  _{src}_",
        "",
        meta.description or "_(no description available for this platform)_",
        "",
        f"- **Decision verbs:** {verbs}" + (f"  ·  _{meta.mode} table_" if meta.mode else ""),
        posture,
    ]
    if meta.note:
        lines += ["", f"> {meta.note}"]
    return "\n".join(lines)


def format_certificate(cert: Certificate) -> str:
    """Render a certificate as a Markdown card for the Gradio output pane."""
    banner = (
        "🟢 **Live** — certified by the AmberTrace kernel."
        if cert.mode == "live"
        else "🟡 **Offline (illustrative)** — set `AMBERTRACE_API_KEY` for a real machine-checked "
        "certificate. The rule shown is the openly-authored demo means-test, not the product kernel."
    )
    lines = [
        banner,
        "",
        f"### Certified decision: `{cert.decision}`  ·  model claimed: `{cert.proposed}`",
        "",
        _VERDICT_BADGE.get(cert.verdict, cert.verdict),
        "",
        f"- **proof_checked:** `{cert.proof_checked}`  ·  **confidence:** `{cert.confidence:.2f}`",
        f"- **facts accepted:** {cert.accepted}  ·  **rejected:** {cert.rejected}",
        f"- **reward (DefaultRewardShaper):** `{cert.reward:+.3f}`  "
        "— the reward this claim earns (certified-decision-as-gold; a full run may weight components differently)",
        "",
        "#### Symbolic trace",
    ]
    if cert.rules:
        for name, fired, required in cert.rules:
            mark = "✓ fired" if fired else "✗ not met"
            tag = " · required" if required else ""
            lines.append(f"- {mark} — {name}{tag}")
    else:
        lines.append("- _(no rule trace in this report)_")
    if cert.error:
        lines += ["", f"> fail-closed reason: `{cert.error}`"]
    return "\n".join(lines)
