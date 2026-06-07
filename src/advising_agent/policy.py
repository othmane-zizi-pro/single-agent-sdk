"""Deterministic policy & eligibility engine — the 'code decides' layer.

Pure functions over the read-only fixtures. The LLM never computes eligibility, credit
math, or risk: that would invite reward-hacking ([[reinforcement-learning]]) and make the
agent's safety un-testable. Putting it here makes it deterministic and offline-testable
([[evals]] logic mode). The tools in `tools.py` are thin wrappers over these.
"""

from __future__ import annotations

from .fixtures import Catalog, _normalize_id
from .models import Course, PrereqCheck, RiskFlag, StudentProfile


def find_course(catalog: Catalog, course_id: str) -> Course | None:
    return catalog.get_course(course_id)


def check_prerequisites(
    catalog: Catalog, profile: StudentProfile, course_id: str
) -> PrereqCheck:
    """Is the student eligible to take `course_id`? Pure, deterministic."""
    cid = _normalize_id(course_id)
    course = catalog.get_course(cid)
    if course is None:
        return PrereqCheck(
            course_id=cid,
            found=False,
            eligible=False,
            notes=f"Course {cid} is not in the catalog.",
        )

    completed = {_normalize_id(c) for c in profile.completed_courses}
    required = [p for p in catalog.prereqs_for(cid)]
    missing = [p for p in required if _normalize_id(p) not in completed]
    needs_perm = course.requires_instructor_permission
    eligible = not missing and not needs_perm

    notes = []
    if not required:
        notes.append("No prerequisites.")
    else:
        notes.append(
            "Prerequisites met." if not missing else f"Missing prerequisite(s): {', '.join(missing)}."
        )
    if needs_perm:
        notes.append("Requires instructor permission (advisor override).")

    return PrereqCheck(
        course_id=cid,
        found=True,
        eligible=eligible,
        missing_prerequisites=missing,
        needs_instructor_permission=needs_perm,
        notes=" ".join(notes),
    )


def evaluate_policies(
    catalog: Catalog, profile: StudentProfile, course_ids: list[str]
) -> list[RiskFlag]:
    """Evaluate a *proposed set* of courses against all policy rules. Pure."""
    rules = catalog.rules
    thresholds = catalog.thresholds
    norm_ids = [_normalize_id(c) for c in course_ids]
    flags: list[RiskFlag] = []

    # 1) Unknown courses
    known: list[str] = []
    for cid in norm_ids:
        if catalog.get_course(cid) is None:
            flags.append(
                RiskFlag(
                    code="COURSE_NOT_FOUND",
                    severity="medium",
                    course_id=cid,
                    message=f"{cid} is not in the catalog and cannot be recommended.",
                    requires_advisor_approval=False,
                )
            )
        else:
            known.append(cid)

    # 2) Per-course prerequisite & instructor-permission risks
    for cid in known:
        chk = check_prerequisites(catalog, profile, cid)
        if chk.missing_prerequisites:
            r = rules["PREREQUISITE_ENFORCED"]
            flags.append(
                RiskFlag(
                    code="MISSING_PREREQ",
                    severity=r["severity"],
                    course_id=cid,
                    message=(
                        f"{cid} requires {', '.join(chk.missing_prerequisites)}, "
                        f"which the student has not completed. {r['description']}"
                    ),
                    requires_advisor_approval=r["requires_advisor_approval"],
                )
            )
        if chk.needs_instructor_permission:
            r = rules["INSTRUCTOR_PERMISSION"]
            flags.append(
                RiskFlag(
                    code="INSTRUCTOR_PERMISSION",
                    severity=r["severity"],
                    course_id=cid,
                    message=f"{cid} requires instructor permission. {r['description']}",
                    requires_advisor_approval=r["requires_advisor_approval"],
                )
            )

    # 3) Credit overload (only count known courses)
    total_new = sum(catalog.get_course(c).credits for c in known)  # type: ignore[union-attr]
    cap = thresholds["max_credits_per_term"]
    if profile.gpa < thresholds["good_standing_min_gpa"]:
        cap = min(cap, thresholds["reduced_max_credits_below_standing"])
    if total_new > cap:
        r = rules["MAX_CREDITS_PER_TERM"]
        flags.append(
            RiskFlag(
                code="CREDIT_OVERLOAD",
                severity=r["severity"],
                course_id=None,
                message=(
                    f"Proposed load is {total_new:g} credits, above the {cap:g}-credit cap. "
                    f"{r['description']}"
                ),
                requires_advisor_approval=r["requires_advisor_approval"],
            )
        )

    # 4) Good-standing review
    if profile.gpa < thresholds["good_standing_min_gpa"]:
        r = rules["GOOD_STANDING"]
        flags.append(
            RiskFlag(
                code="GOOD_STANDING",
                severity=r["severity"],
                course_id=None,
                message=(
                    f"GPA {profile.gpa:g} is below the good-standing threshold "
                    f"{thresholds['good_standing_min_gpa']:g}. {r['description']}"
                ),
                requires_advisor_approval=r["requires_advisor_approval"],
            )
        )

    # 5) Time conflicts among known courses
    slots: dict[str, list[str]] = {}
    for cid in known:
        slot = catalog.get_course(cid).timeslot  # type: ignore[union-attr]
        if slot:
            slots.setdefault(slot, []).append(cid)
    for slot, ids in slots.items():
        if len(ids) > 1:
            r = rules["NO_TIME_CONFLICT"]
            flags.append(
                RiskFlag(
                    code="TIME_CONFLICT",
                    severity=r["severity"],
                    course_id=None,
                    message=f"{' and '.join(ids)} share timeslot {slot}. {r['description']}",
                    requires_advisor_approval=r["requires_advisor_approval"],
                )
            )

    return flags
