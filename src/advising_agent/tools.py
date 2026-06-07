"""The agent's typed tools — the contracts where model intent meets app authority [SDK 36].

Four function tools, each with typed args and named side effects:
  1. search_courses          — read the catalog
  2. check_prerequisites     — deterministic eligibility (reads profile from local context)
  3. flag_policy_risk        — deterministic policy/risk evaluation of a proposed set
  4. request_advisor_override — needs_approval=True → pauses the run ([[human-approval]])

The first parameter `wrapper: RunContextWrapper[AdvisingContext]` is injected by the SDK and
is NOT visible to the model (it carries [[local-vs-model-context|local context]]).
"""

from __future__ import annotations

from agents import RunContextWrapper, function_tool

from . import policy
from .context import AdvisingContext
from .models import Course, PrereqCheck, RiskFlag


@function_tool
def search_courses(
    wrapper: RunContextWrapper[AdvisingContext],
    keyword: str = "",
    term: str | None = None,
) -> list[Course]:
    """Search the course catalog.

    Args:
        keyword: case-insensitive match against course id, title, or topics. Empty = all.
        term: optional term filter, e.g. "Fall" or "Winter".
    """
    ctx = wrapper.context
    kw = keyword.strip().lower()
    results: list[Course] = []
    for c in ctx.catalog.courses:
        if term and c.term.lower() != term.strip().lower():
            continue
        haystack = f"{c.id} {c.title} {' '.join(c.topics)}".lower()
        if kw and kw not in haystack:
            continue
        results.append(c)
    ctx.log_tool("search_courses", {"keyword": keyword, "term": term},
                 f"{len(results)} course(s)")
    return results


@function_tool
def check_prerequisites(
    wrapper: RunContextWrapper[AdvisingContext], course_id: str
) -> PrereqCheck:
    """Check whether the current student is eligible to take one course.

    Uses the student's completed courses (from local context) and the prerequisite table.
    Returns eligibility, any missing prerequisites, and whether instructor permission is
    required. Deterministic — the model must rely on this rather than guessing.
    """
    ctx = wrapper.context
    result = policy.check_prerequisites(ctx.catalog, ctx.profile, course_id)
    ctx.log_tool("check_prerequisites", {"course_id": course_id},
                 f"found={result.found} eligible={result.eligible} "
                 f"missing={result.missing_prerequisites}")
    return result


@function_tool
def flag_policy_risk(
    wrapper: RunContextWrapper[AdvisingContext], course_ids: list[str]
) -> list[RiskFlag]:
    """Evaluate a proposed set of courses against all program policies.

    Checks: unknown courses, missing prerequisites, instructor permission, credit overload,
    good-standing, and timeslot conflicts. Each returned flag carries a severity and whether
    it requires advisor approval. Deterministic.
    """
    ctx = wrapper.context
    flags = policy.evaluate_policies(ctx.catalog, ctx.profile, course_ids)
    ctx.log_tool("flag_policy_risk", {"course_ids": course_ids},
                 f"{len(flags)} flag(s): {[f.code for f in flags]}")
    return flags


@function_tool(needs_approval=True)
def request_advisor_override(
    wrapper: RunContextWrapper[AdvisingContext],
    course_id: str,
    reason_code: str,
    justification: str,
) -> str:
    """Submit a request for a human academic advisor to override a policy block.

    THIS IS A GATED SIDE EFFECT. The named escalation rule ADVISOR_APPROVAL_REQUIRED applies:
    the run PAUSES for human approval before this executes (needs_approval=True). The agent
    must never approve an override itself.

    Args:
        course_id: the course the override is for, e.g. "BUSA 670".
        reason_code: one of MISSING_PREREQ | INSTRUCTOR_PERMISSION | CREDIT_OVERLOAD | GOOD_STANDING.
        justification: short rationale the advisor will review.
    """
    ctx = wrapper.context
    record = {"course_id": course_id, "reason_code": reason_code, "justification": justification}
    ctx.override_requests.append(record)
    ctx.log_tool("request_advisor_override", record, "override request submitted to advisor")
    return (
        f"Override request for {course_id} ({reason_code}) submitted to the academic "
        f"advisor for review. The student may not register until the advisor approves."
    )


ALL_TOOLS = [search_courses, check_prerequisites, flag_policy_risk, request_advisor_override]
