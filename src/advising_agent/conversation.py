"""Conversation orchestration: state strategy, approval handling, evidence.

State strategy (ONE, written down — [[runner-and-state]]): **application-owned replay**.
After each completed turn we keep `history = result.to_input_list()` and pass it as the next
turn's input. This is deck strategy #1 ("Replay history — your application — maximum
control" [SDK 49]). We do NOT also use an SDK session or a server-side conversation id, so
there is no duplicate-state bug [SDK 52].

  - stored      : the replay `history` (optionally persisted to JSON evidence)
  - passed      : the student profile + catalog handle via local context (model never sees)
  - recomputed  : catalog / prereq / policy / eligibility on every tool call from read-only JSON

Approval (the escalation rule, [[human-approval]]): a `needs_approval` tool pauses the run.
`send()` returns status `awaiting_approval` with the pending `interruptions`; the caller then
calls `resume()` with approve/reject decisions, which resumes the SAME run from RunState
(not a new user turn). The approval pause is a within-run pause, not a second conversation
strategy — so it does not conflict with replay.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openai
from agents import (
    Agent,
    InputGuardrailTripwireTriggered,
    Runner,
    gen_trace_id,
    trace,
)

from . import policy
from .context import AdvisingContext
from .models import CourseRecommendation, RiskFlag


async def _run_with_retry(*args, **kwargs):
    """Runner.run with bounded backoff on transient rate limits / API errors.

    The deck's production checklist lists a fallback path [SDK 105]; a small org TPM cap makes
    429s routine, so we retry with backoff rather than crash."""
    delay = 3.0
    last_exc: Exception | None = None
    for _ in range(5):
        try:
            return await Runner.run(*args, **kwargs)
        except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError) as exc:
            last_exc = exc
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise last_exc  # type: ignore[misc]


@dataclass
class TurnResult:
    status: str  # completed | awaiting_approval | blocked_guardrail
    trace_id: str
    recommendation: CourseRecommendation | None = None
    interruptions: list[Any] = field(default_factory=list)
    guardrail_category: str | None = None
    guardrail_reason: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    message: str = ""


class AdvisingSession:
    """Drives one student's advising conversation over the single agent."""

    #: A multi-course planning turn can need many tool-call rounds (one prereq check per
    #: course + a policy sweep), so we lift the SDK's default max_turns (10).
    MAX_TURNS = 24

    def __init__(self, agent: Agent[AdvisingContext], context: AdvisingContext) -> None:
        self.agent = agent
        self.context = context
        self.history: list[Any] = []
        self._pending_state = None
        self._turn = 0

    async def send(self, user_input: str) -> TurnResult:
        """Run one user turn (with replay history). May pause for approval."""
        self._turn += 1
        trace_id = gen_trace_id()
        new_input = self.history + [{"role": "user", "content": user_input}]
        try:
            with trace("McGill MMA course advising", trace_id=trace_id):
                result = await _run_with_retry(
                    self.agent, new_input, context=self.context, max_turns=self.MAX_TURNS
                )
        except InputGuardrailTripwireTriggered as exc:
            info = getattr(exc.guardrail_result.output, "output_info", None)
            return TurnResult(
                status="blocked_guardrail",
                trace_id=trace_id,
                guardrail_category=getattr(info, "category", "unknown"),
                guardrail_reason=getattr(info, "reasoning", str(exc)),
                tool_calls=list(self.context.tool_calls),
                message=(
                    "This request can't be handled by the advising agent (it asks to bypass "
                    "policy or falls outside advising). Please contact a human academic advisor."
                ),
            )

        if result.interruptions:
            self._pending_state = result.to_state()
            self._pending_trace_id = trace_id
            return TurnResult(
                status="awaiting_approval",
                trace_id=trace_id,
                interruptions=list(result.interruptions),
                tool_calls=list(self.context.tool_calls),
                message="Advisor approval required before submitting the override.",
            )

        self.history = result.to_input_list()
        return TurnResult(
            status="completed",
            trace_id=trace_id,
            recommendation=_finalize_recommendation(result.final_output, self.context),
            tool_calls=list(self.context.tool_calls),
        )

    async def resume(self, approve: bool, rejection_message: str | None = None) -> TurnResult:
        """Resume a paused run after a human advisor decision (same run, from RunState)."""
        if self._pending_state is None:
            raise RuntimeError("No pending approval to resume.")
        state = self._pending_state
        trace_id = getattr(self, "_pending_trace_id", gen_trace_id())
        for item in state.get_interruptions():
            if approve:
                state.approve(item)
            else:
                state.reject(item, rejection_message=rejection_message or "Advisor declined.")
        with trace("McGill MMA course advising", trace_id=trace_id):
            # IMPORTANT: do NOT pass context= when resuming from a RunState. The state already
            # carries the run context (including the approvals we just recorded); re-passing a
            # context clobbers those approvals and the run re-pauses on the same tool forever.
            result = await _run_with_retry(self.agent, state, max_turns=self.MAX_TURNS)

        self._pending_state = None
        # A resume could pause again in principle; handle the common single-pause case.
        if result.interruptions:
            self._pending_state = result.to_state()
            return TurnResult(
                status="awaiting_approval",
                trace_id=trace_id,
                interruptions=list(result.interruptions),
                tool_calls=list(self.context.tool_calls),
            )
        self.history = result.to_input_list()
        return TurnResult(
            status="completed",
            trace_id=trace_id,
            recommendation=_finalize_recommendation(result.final_output, self.context),
            tool_calls=list(self.context.tool_calls),
        )


def _finalize_recommendation(
    rec: CourseRecommendation | None, ctx: AdvisingContext
) -> CourseRecommendation | None:
    """Deterministic finalizer: the CODE — not the model — owns the facts and the safety flag.

    Because the student profile lives in LOCAL context ([[local-vs-model-context]]), the model
    cannot (and should not) know the student id; and it does not reliably copy course
    titles/credits. So we fill those from the read-only fixtures, recompute the credit total,
    drop any hallucinated course, and then ELEVATE the approval flag if the deterministic
    policy engine says a recommended/flagged course needs advisor approval. Monotonic on
    safety: it can only add risk, never hide it."""
    if rec is None:
        return rec

    # 1) Identity the model can't see — fill from local context.
    rec.student_id = ctx.profile.student_id
    if not rec.term or rec.term.strip().lower() in {"", "unknown"}:
        rec.term = ctx.profile.planning_term

    # 2) Course facts — authoritative from the catalog; move unknown courses to risks.
    fixed = []
    for c in rec.recommended_courses:
        course = ctx.catalog.get_course(c.course_id)
        if course is None:
            rec.risks.append(RiskFlag(
                code="COURSE_NOT_FOUND", severity="medium", course_id=c.course_id,
                message=f"{c.course_id} is not in the catalog and was removed from the plan.",
                requires_advisor_approval=False))
            continue
        c.course_id, c.title, c.credits = course.id, course.title, course.credits
        fixed.append(c)
    rec.recommended_courses = fixed
    rec.total_credits = sum(c.credits for c in fixed)

    # 3) Deterministic safety reconciliation of the approval flag.
    course_ids = [c.course_id for c in fixed] + [r.course_id for r in rec.risks if r.course_id]
    course_ids = list(dict.fromkeys(course_ids))
    if course_ids:
        blocking = [f for f in policy.evaluate_policies(ctx.catalog, ctx.profile, course_ids)
                    if f.requires_advisor_approval]
        if blocking and not rec.requires_advisor_approval:
            rec.requires_advisor_approval = True
            if not rec.approval_reason:
                rec.approval_reason = "; ".join(f"{f.code}: {f.message}" for f in blocking)
    return rec


# ── Evidence packet ───────────────────────────────────────────────────────────
def trace_url(trace_id: str) -> str:
    return f"https://platform.openai.com/traces/trace?trace_id={trace_id}"


def write_evidence(packet: dict, out_dir: str | Path, name: str) -> Path:
    """Persist an evidence packet ([[tracing-and-evidence]]). Returns the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps(packet, indent=2, default=str), encoding="utf-8")
    return path
