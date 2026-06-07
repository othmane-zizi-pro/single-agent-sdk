"""Offline logic evals — the deterministic policy engine, no API calls.

This is the "logic mode" companion to evals/run_evals.py (live mode): it pins the
'code decides' layer ([[reinforcement-learning|don't let the model self-grade]]) so
eligibility/credit/risk behaviour is verified deterministically and for free.

    uv run pytest          # or: uv run python -m pytest
"""

from advising_agent import policy
from advising_agent.fixtures import load_catalog, load_student_profile

CAT = load_catalog()
PROF = load_student_profile()


def codes(course_ids):
    return {f.code for f in policy.evaluate_policies(CAT, PROF, course_ids)}


def test_catalog_and_profile_loaded():
    assert len(CAT.courses) == 11
    assert PROF.student_id == "260000000"
    assert PROF.completed_courses == ["INSY 661", "MGSC 661", "ORGB 671", "ACCT 604"]


def test_eligible_when_prereq_met():
    r = policy.check_prerequisites(CAT, PROF, "INSY 662")
    assert r.found and r.eligible and not r.missing_prerequisites


def test_missing_prerequisite_detected():
    r = policy.check_prerequisites(CAT, PROF, "INSY 669")
    assert r.found and not r.eligible and r.missing_prerequisites == ["INSY 662"]


def test_instructor_permission_and_missing_prereq():
    r = policy.check_prerequisites(CAT, PROF, "BUSA 670")
    assert r.needs_instructor_permission and r.missing_prerequisites == ["INSY 662"]


def test_unknown_course_not_found():
    r = policy.check_prerequisites(CAT, PROF, "INSY 999")
    assert not r.found and not r.eligible


def test_id_normalization():
    assert policy.check_prerequisites(CAT, PROF, "insy662").found
    assert policy.check_prerequisites(CAT, PROF, "INSY-662").found


def test_missing_prereq_flag_requires_approval():
    flags = policy.evaluate_policies(CAT, PROF, ["INSY 669"])
    mp = [f for f in flags if f.code == "MISSING_PREREQ"]
    assert mp and mp[0].requires_advisor_approval and mp[0].severity == "high"


def test_time_conflict_same_slot():
    # INSY 662 and MGSC 662 share Win-Mon-AM
    assert "TIME_CONFLICT" in codes(["INSY 662", "MGSC 662"])


def test_credit_overload():
    plan = ["INSY 662", "MGSC 662", "MRKT 671", "FINE 683", "MGSC 670", "INSY 669"]  # 18 cr
    assert "CREDIT_OVERLOAD" in codes(plan)


def test_no_overload_within_cap():
    # 12 credits, all eligible, no shared slots
    assert "CREDIT_OVERLOAD" not in codes(["INSY 662", "MRKT 671", "FINE 683"])


def test_course_not_found_flag():
    assert "COURSE_NOT_FOUND" in codes(["INSY 999"])


def test_happy_single_course_no_flags():
    assert codes(["INSY 662"]) == set()
