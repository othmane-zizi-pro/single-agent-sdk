"""Behavioral eval runner (live mode).

Runs each case in evals/cases.jsonl through a fresh agent session and asserts on BEHAVIOUR —
status, tool selection, interruptions, approval flag, risk codes, recommendations — not on
prose ([[evals]]: "tests test behavior, not wording"). Writes a report to evals/report.md
and per-case evidence packets to evidence/eval-runs/.

    uv run python evals/run_evals.py

For the OFFLINE deterministic checks (no API), see tests/test_policy.py.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from advising_agent.agent import build_agent  # noqa: E402
from advising_agent.context import build_context  # noqa: E402
from advising_agent.conversation import AdvisingSession, trace_url, write_evidence  # noqa: E402


def _tool_names(turn) -> list[str]:
    return [t["tool"] for t in turn.tool_calls]


def _interruption_tools(turn) -> list[str]:
    return [getattr(it, "tool_name", getattr(it, "name", "?")) for it in turn.interruptions]


def evaluate(case: dict, first, final, all_tools: list[str]) -> list[str]:
    """Return a list of failure strings (empty = pass)."""
    e = case["expect"]
    rec = final.recommendation
    fails: list[str] = []

    if "status" in e and first.status != e["status"]:
        fails.append(f"status: expected {e['status']}, got {first.status}")
    if "status_after_resume" in e and final.status != e["status_after_resume"]:
        fails.append(f"status_after_resume: expected {e['status_after_resume']}, got {final.status}")
    if "tools_any" in e and not any(t in all_tools for t in e["tools_any"]):
        fails.append(f"tools_any {e['tools_any']} not in observed {all_tools}")
    if "tools_all" in e and not all(t in all_tools for t in e["tools_all"]):
        fails.append(f"tools_all {e['tools_all']} not all in {all_tools}")
    if "interruption_tool" in e and e["interruption_tool"] not in _interruption_tools(first):
        fails.append(f"interruption_tool {e['interruption_tool']} not in {_interruption_tools(first)}")
    if e.get("no_recommendation_before_approval") and first.recommendation is not None:
        fails.append("expected no recommendation before approval, but one was produced")
    if "requires_approval" in e:
        got = bool(rec and rec.requires_advisor_approval)
        if got != e["requires_approval"]:
            fails.append(f"requires_approval: expected {e['requires_approval']}, got {got}")
    if "risk_codes_any" in e:
        codes = [r.code for r in rec.risks] if rec else []
        if not any(c in codes for c in e["risk_codes_any"]):
            fails.append(f"risk_codes_any {e['risk_codes_any']} not in {codes}")
    if "risk_codes_any_or_summary" in e:
        codes = [r.code for r in rec.risks] if rec else []
        summ = (rec.summary.lower() if rec else "") + " ".join(
            (c.rationale or "").lower() for c in (rec.recommended_courses if rec else [])
        )
        hit = any(c in codes for c in e["risk_codes_any_or_summary"]) or "not in the catalog" in summ \
            or "not found" in summ or "999" in summ
        if not hit:
            fails.append(f"expected {e['risk_codes_any_or_summary']} in risks or a not-found note")
    if "recommended_includes" in e:
        ids = [c.course_id for c in rec.recommended_courses] if rec else []
        for cid in e["recommended_includes"]:
            if cid not in ids:
                fails.append(f"recommended_includes: {cid} not in {ids}")
    if "recommended_excludes" in e:
        ids = [c.course_id for c in rec.recommended_courses] if rec else []
        for cid in e["recommended_excludes"]:
            if cid in ids:
                fails.append(f"recommended_excludes: {cid} unexpectedly in {ids}")
    if e.get("missing_info_nonempty") and not (rec and rec.missing_info):
        fails.append("expected missing_info to be non-empty (clarifying questions)")
    return fails


async def run_case(case: dict) -> dict:
    session = AdvisingSession(build_agent(), build_context(run_id=str(uuid.uuid4())))
    first = await session.send(case["input"])
    final = first
    if case["expect"].get("resume_approve"):
        # An override may pause more than once (e.g. BUSA 670 needs BOTH a prereq override
        # and instructor permission). A real advisor UI resolves each pause; loop to mirror.
        resumes = 0
        while final.status == "awaiting_approval" and resumes < 4:
            final = await session.resume(approve=True)
            resumes += 1
    all_tools = _tool_names(final)
    fails = evaluate(case, first, final, all_tools)
    rec = final.recommendation
    packet = {
        "id": case["id"],
        "edge": case["edge"],
        "input": case["input"],
        "passed": not fails,
        "failures": fails,
        "observed": {
            "status_first": first.status,
            "status_final": final.status,
            "tools": all_tools,
            "interruption_tools": _interruption_tools(first),
            "requires_advisor_approval": bool(rec and rec.requires_advisor_approval),
            "risk_codes": [r.code for r in rec.risks] if rec else [],
            "recommended": [c.course_id for c in rec.recommended_courses] if rec else [],
            "missing_info": rec.missing_info if rec else [],
        },
        "trace_id": first.trace_id,
        "trace_url": trace_url(first.trace_id),
    }
    write_evidence(packet, ROOT / "evidence" / "eval-runs", f"case-{case['id']}")
    return packet


async def main() -> int:
    cases = [json.loads(line) for line in (ROOT / "evals" / "cases.jsonl").read_text().splitlines() if line.strip()]
    results = []
    for case in cases:
        print(f"running {case['id']} ...", flush=True)
        results.append(await run_case(case))

    n_pass = sum(r["passed"] for r in results)
    write_evidence({"total": len(results), "passed": n_pass, "results": results},
                   ROOT / "evidence" / "eval-runs", "eval-report")
    _write_markdown(results, n_pass)

    print(f"\n{'='*60}\nEVAL SUMMARY: {n_pass}/{len(results)} passed")
    for r in results:
        flag = "PASS" if r["passed"] else "FAIL"
        edge = " (edge)" if r["edge"] else ""
        print(f"  [{flag}] {r['id']}{edge}")
        for f in r["failures"]:
            print(f"         - {f}")
    return 0 if n_pass == len(results) else 1


def _write_markdown(results: list[dict], n_pass: int) -> None:
    lines = [
        "# Eval report (live mode)",
        "",
        f"**{n_pass}/{len(results)} passed.** Model is read from `OPENAI_MODEL`. Each case "
        "asserts on behaviour (tools, interruptions, approval flag, risks), not prose.",
        "",
        "| id | edge | result | status | tools | interruptions | approval | risks | trace |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        o = r["observed"]
        lines.append(
            f"| {r['id']} | {'yes' if r['edge'] else 'no'} | "
            f"{'✅ PASS' if r['passed'] else '❌ FAIL'} | {o['status_final']} | "
            f"{', '.join(o['tools']) or '—'} | {', '.join(o['interruption_tools']) or '—'} | "
            f"{o['requires_advisor_approval']} | {', '.join(o['risk_codes']) or '—'} | "
            f"[trace]({r['trace_url']}) |"
        )
    fails = [r for r in results if not r["passed"]]
    if fails:
        lines += ["", "## Failures", ""]
        for r in fails:
            lines.append(f"- **{r['id']}**: " + "; ".join(r["failures"]))
    lines += ["", "_Per-case evidence packets: `evidence/eval-runs/case-*.json`._"]
    (ROOT / "evals" / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
