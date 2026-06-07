"""Local run context (`RunContextWrapper`) — application state the model never sees.

Per the boundary sentence [SDK 34]: "if the model needs to reason over it → model context;
if only code needs it → local context." The student profile, the catalog handle, the run
id, and the tool/override audit logs all live here. Tools read this; the model does not.
See [[local-vs-model-context]].
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .fixtures import Catalog, load_catalog, load_student_profile
from .models import StudentProfile


@dataclass
class AdvisingContext:
    profile: StudentProfile
    catalog: Catalog
    run_id: str
    tool_calls: list[dict] = field(default_factory=list)
    override_requests: list[dict] = field(default_factory=list)

    def log_tool(self, name: str, args: dict, summary: str) -> None:
        self.tool_calls.append({"tool": name, "args": args, "summary": summary})


def build_context(run_id: str) -> AdvisingContext:
    """Load the read-only world fresh and wrap it in a run context."""
    return AdvisingContext(
        profile=load_student_profile(),
        catalog=load_catalog(),
        run_id=run_id,
    )
