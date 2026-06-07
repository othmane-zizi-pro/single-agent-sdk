"""Read-only loaders for the fixture world.

The JSON files in `fixtures/` are the **immutable source of truth** (the
[[runner-and-state]] "recomputed" axis): they are read fresh, never mutated. `Catalog`
bundles the catalog + prerequisite table + policy rules so tools can look things up.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .models import Course, StudentProfile

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_json(name: str) -> object:
    with open(_FIXTURES_DIR / name, encoding="utf-8") as f:
        return json.load(f)


class Catalog:
    """The course world: catalog + prerequisites + policies. Read-only."""

    def __init__(
        self,
        courses: list[Course],
        prerequisites: dict[str, list[str]],
        policies: dict,
    ) -> None:
        self.courses = courses
        self._by_id = {c.id: c for c in courses}
        self.prerequisites = prerequisites
        self.policies = policies

    # ── lookups (pure) ─────────────────────────────────────────────────────
    def get_course(self, course_id: str) -> Course | None:
        return self._by_id.get(_normalize_id(course_id))

    def prereqs_for(self, course_id: str) -> list[str]:
        return list(self.prerequisites.get(_normalize_id(course_id), []))

    @property
    def thresholds(self) -> dict:
        return self.policies["thresholds"]

    @property
    def rules(self) -> dict:
        return self.policies["rules"]


def _normalize_id(course_id: str) -> str:
    """Tolerate 'insy662', 'INSY-662', 'INSY 662' → 'INSY 662'."""
    s = course_id.strip().upper().replace("-", " ")
    if " " not in s:
        # split letters/digits, e.g. INSY662 -> INSY 662
        i = 0
        while i < len(s) and not s[i].isdigit():
            i += 1
        if 0 < i < len(s):
            s = f"{s[:i]} {s[i:]}"
    return " ".join(s.split())


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    courses = [Course(**c) for c in _load_json("courses.json")]  # type: ignore[arg-type]
    prerequisites = _load_json("prerequisites.json")
    policies = _load_json("policies.json")
    return Catalog(courses, prerequisites, policies)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def load_student_profile() -> StudentProfile:
    return StudentProfile(**_load_json("student_profile.json"))  # type: ignore[arg-type]
