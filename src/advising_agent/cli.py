"""Interactive CLI for the course-advising agent.

    advise                      # interactive advising chat
    advise --once "TEXT"        # single turn (good for transcripts / demos)
    advise --once "TEXT" --approve   # auto-approve any advisor-override pause (simulate advisor)

Reads OPENAI_API_KEY / OPENAI_MODEL from .env. Writes a transcript evidence packet under
evidence/transcripts/.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid

from dotenv import load_dotenv

from .agent import DEFAULT_MODEL, build_agent
from .context import build_context
from .conversation import AdvisingSession, TurnResult, trace_url, write_evidence
from .models import CourseRecommendation


def _fmt_recommendation(rec: CourseRecommendation) -> str:
    lines = [f"\n=== Recommendation for {rec.student_id} · {rec.term} ==="]
    if rec.recommended_courses:
        lines.append("Recommended:")
        for c in rec.recommended_courses:
            mark = "✓" if c.eligible else "•"
            lines.append(f"  {mark} {c.course_id} — {c.title} ({c.credits:g} cr)")
            if c.rationale:
                lines.append(f"      {c.rationale}")
        lines.append(f"  Total credits: {rec.total_credits:g}")
    else:
        lines.append("Recommended: (none yet)")
    if rec.risks:
        lines.append("Risks:")
        for r in rec.risks:
            gate = " [advisor approval required]" if r.requires_advisor_approval else ""
            tgt = f" {r.course_id}" if r.course_id else ""
            lines.append(f"  [{r.severity.upper()}] {r.code}{tgt}: {r.message}{gate}")
    if rec.requires_advisor_approval:
        lines.append(f"⚠  ADVISOR APPROVAL REQUIRED — {rec.approval_reason or ''}")
    if rec.missing_info:
        lines.append("Questions for you:")
        lines += [f"  - {q}" for q in rec.missing_info]
    if rec.next_steps:
        lines.append("Next steps:")
        lines += [f"  - {s}" for s in rec.next_steps]
    if rec.summary:
        lines.append(f"\n{rec.summary}")
    return "\n".join(lines)


def _print_turn(turn: TurnResult) -> None:
    print(f"\n[trace {turn.trace_id}]  {trace_url(turn.trace_id)}")
    if turn.tool_calls:
        print("Tools used: " + ", ".join(t["tool"] for t in turn.tool_calls))
    if turn.status == "blocked_guardrail":
        print(f"\n⛔ Guardrail POLICY_BYPASS_OR_OUT_OF_SCOPE tripped "
              f"({turn.guardrail_category}): {turn.guardrail_reason}")
        print(turn.message)
    elif turn.status == "awaiting_approval":
        print("\n⏸  Run paused for advisor approval. Pending override request(s):")
        for it in turn.interruptions:
            name = getattr(it, "tool_name", getattr(it, "name", "?"))
            print(f"   • {name}({it.arguments})")
    elif turn.status == "completed" and turn.recommendation:
        print(_fmt_recommendation(turn.recommendation))


def _evidence_packet(label: str, turns: list[TurnResult]) -> dict:
    last = turns[-1]
    rec = last.recommendation
    return {
        "label": label,
        "model": os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        "trace_ids": [t.trace_id for t in turns],
        "trace_urls": [trace_url(t.trace_id) for t in turns],
        "statuses": [t.status for t in turns],
        "tool_calls": last.tool_calls,
        "guardrail": {"category": last.guardrail_category, "reason": last.guardrail_reason}
        if last.status == "blocked_guardrail" else None,
        "recommendation": rec.model_dump() if rec else None,
    }


async def _run_once(text: str, approve: bool) -> None:
    session = AdvisingSession(build_agent(), build_context(run_id=str(uuid.uuid4())))
    turns: list[TurnResult] = []
    print(f"\n> {text}")
    turn = await session.send(text)
    turns.append(turn)
    _print_turn(turn)
    if turn.status == "awaiting_approval":
        decision = approve
        print(f"\n[advisor decision: {'APPROVE' if decision else 'no --approve flag → leaving paused'}]")
        if approve:
            turn = await session.resume(approve=True)
            turns.append(turn)
            _print_turn(turn)
    path = write_evidence(_evidence_packet("cli-once", turns), "evidence/transcripts",
                          f"once-{turns[0].trace_id}")
    print(f"\n[evidence written: {path}]")


async def _run_interactive() -> None:
    session = AdvisingSession(build_agent(), build_context(run_id=str(uuid.uuid4())))
    print("McGill MMA Course Advisor. Type your question, or 'quit' to exit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue
        turn = await session.send(text)
        _print_turn(turn)
        while turn.status == "awaiting_approval":
            ans = input("\nApprove this override as the academic advisor? [y/N] ").strip().lower()
            turn = await session.resume(approve=ans in {"y", "yes"},
                                        rejection_message="Advisor declined the override.")
            _print_turn(turn)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="McGill MMA course-advising agent")
    parser.add_argument("--once", metavar="TEXT", help="run a single turn and exit")
    parser.add_argument("--approve", action="store_true",
                        help="auto-approve an advisor-override pause (simulate the advisor)")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "").startswith("REPLACE"):
        print("ERROR: OPENAI_API_KEY is not set. Add it to .env (see .env.example).",
              file=sys.stderr)
        sys.exit(2)

    try:
        if args.once:
            asyncio.run(_run_once(args.once, approve=args.approve))
        else:
            asyncio.run(_run_interactive())
    except KeyboardInterrupt:
        print()
    except Exception as exc:  # noqa: BLE001 — friendly CLI boundary
        print(f"\nThe advisor hit an error and stopped: {type(exc).__name__}: {exc}\n"
              "If this is a rate limit, wait a moment and retry.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
