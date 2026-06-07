---
tags: [concept, core, output]
updated: 2026-06-03
---
# Structured output

**Use typed output when downstream code needs data, not prose** [SDK 30]. Set
`output_type=<PydanticModel>` on the agent; the result `final_output` is then a validated
object your code can consume [SDK 31]: "the result can become application data."

```python
class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]

agent = Agent(name="Calendar extractor", instructions="...", output_type=CalendarEvent)
```

## Why it matters for governance
A typed contract makes the agent's output **inspectable and testable** — [[evals]] can
assert on fields (`requires_advisor_approval == True`) instead of reading prose, which the
deck insists on: "tests test behavior, not wording" [SDK 92], [Intro 86]. Contracts-first is
the harness/engineering posture [Intro 99], [MAS 112].

## Our output type
`CourseRecommendation`: `student_id`, `term`, `recommended_courses[]` (id, title, credits,
`eligible`, rationale), `total_credits`, `risks[]` (`code`, `severity`, `course_id?`,
`message`, `requires_advisor_approval`), `requires_advisor_approval`, `approval_reason?`,
`missing_info[]`, `next_steps[]`, `summary`. The structured object is exactly the
"return structured next steps" the lab asks for [SDK 125].

Related: [[typed-tools]] · [[evals]] · [[agent]]
