"""Typed data contracts (Pydantic).

These are the schemas the agent's tools return and the structured output the agent
produces. Grounded in [[structured-output]] and [[typed-tools]] in the wiki: "use typed
output when downstream code needs data, not prose" [SDK 30].
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["low", "medium", "high", "critical"]


# ── Catalog / world types ────────────────────────────────────────────────────
class Course(BaseModel):
    """One course in the (small, fake) catalog."""

    id: str
    title: str
    credits: float
    term: str
    topics: list[str] = Field(default_factory=list)
    requires_instructor_permission: bool = False
    timeslot: str | None = None


class StudentProfile(BaseModel):
    """The advised student. Lives in LOCAL context, never model context."""

    student_id: str
    name: str
    program: str
    planning_term: str
    completed_courses: list[str] = Field(default_factory=list)
    gpa: float
    credits_completed: float
    standard_max_credits_per_term: float
    interests: list[str] = Field(default_factory=list)


# ── Tool output types ─────────────────────────────────────────────────────────
class PrereqCheck(BaseModel):
    """Result of `check_prerequisites` for one course."""

    course_id: str
    found: bool
    eligible: bool
    missing_prerequisites: list[str] = Field(default_factory=list)
    needs_instructor_permission: bool = False
    notes: str = ""


class RiskFlag(BaseModel):
    """One policy/eligibility risk. `code` is a named, stable policy identifier."""

    code: str  # MISSING_PREREQ | CREDIT_OVERLOAD | INSTRUCTOR_PERMISSION | TIME_CONFLICT | GOOD_STANDING | COURSE_NOT_FOUND
    severity: Severity
    course_id: str | None = None
    message: str
    requires_advisor_approval: bool = False


# ── Structured final output ─────────────────────────────────────────────────-
class RecommendedCourse(BaseModel):
    course_id: str
    title: str
    credits: float
    eligible: bool
    rationale: str


class CourseRecommendation(BaseModel):
    """The typed recommendation object the rest of the code could consume [SDK 30-31]."""

    student_id: str
    term: str
    recommended_courses: list[RecommendedCourse] = Field(default_factory=list)
    total_credits: float = 0.0
    risks: list[RiskFlag] = Field(default_factory=list)
    requires_advisor_approval: bool = False
    approval_reason: str | None = None
    missing_info: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    summary: str = ""
