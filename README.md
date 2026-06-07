# McGill MMA Course-Advising Agent

A small-but-real **single-agent** system built on the **OpenAI Agents SDK** (Python) that
helps a McGill MMA student choose courses, surface risks, and decide **when a human advisor
must approve**. Built for *Designing & Building Agentic AI Systems* (Othmane Zizi, 260000000).

It operates over a tiny, self-contained fixture world — ~11 courses, a prerequisite table, a
student profile, and six policy rules — so every design choice (typed tools, structured
output, a guardrail, an approval gate, a state strategy, traces, evals) is visible on a small
surface. The design is grounded in the course materials; the reasoning is recorded in the
companion wiki at [`llm-wiki-agentic-ai/`](llm-wiki-agentic-ai/index.md) (start at
[`synthesis/assignment-mapping.md`](llm-wiki-agentic-ai/synthesis/assignment-mapping.md)).

---

## What it does

> *"I'm planning Winter 2026 and I'd like to add INSY 662. Is that all right?"*

The agent checks prerequisites and policies with **deterministic tools**, then returns a
**typed `CourseRecommendation`** (recommended courses, risks, an approval flag, next steps).
If the student asks to do something blocked — register without a prerequisite, overload the
term, take an instructor-permission course — the agent must get a **human advisor's approval**
(the run literally **pauses**). Attempts to *bypass* policy are **blocked by a guardrail**.

## Architecture

```
              user turn (CLI / API)
                      │
        ┌─────────────▼──────────────┐   InputGuardrailTripwireTriggered
        │  Runner.run (replay state) │──────────────► POLICY_BYPASS_OR_OUT_OF_SCOPE
        └─────────────┬──────────────┘                 (named input guardrail → block)
                      │
        ┌─────────────▼──────────────┐     local context (RunContextWrapper)
        │  Agent: "McGill MMA Course  │◄──── StudentProfile + Catalog handle
        │  Advisor"  (model: gpt-4.1) │      (the model never sees the raw profile)
        │  output_type=CourseRecomm.  │
        └─────────────┬──────────────┘
                      │ typed tools (the model chooses; CODE executes)
   ┌──────────────────┼─────────────────────┬───────────────────────────┐
   ▼                  ▼                     ▼                            ▼
search_courses  check_prerequisites   flag_policy_risk        request_advisor_override
(read catalog)  (deterministic        (deterministic policy   (needs_approval=True →
                 eligibility)          engine → RiskFlags)      RUN PAUSES for a human)
                      │
        ┌─────────────▼──────────────┐
        │  deterministic finalizer    │  code fills student id / course facts / totals,
        │  (code owns facts + safety) │  and ELEVATES the approval flag from the policy engine
        └─────────────┬──────────────┘
                      ▼
        CourseRecommendation  +  trace id  +  evidence packet
```

The flow mirrors the course's lab spec exactly ([SDK 124–126]): *ask for missing constraints
→ check policy → produce a recommendation → pause before submitting an override → return
structured next steps.*

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) (Python is managed for you) and an OpenAI API key.

```bash
# 1. Install dependencies (creates .venv with Python 3.12+, installs openai-agents etc.)
uv sync                 # add --extra dev to also install pytest

# 2. Credentials — copy the template and add your key
cp .env.example .env    # then edit .env:
#   OPENAI_API_KEY=sk-...           (https://platform.openai.com/api-keys)
#   OPENAI_MODEL=gpt-4.1            (configurable; any tool-calling OpenAI model)
```

`.env` is git-ignored. Without a key you can still run the **offline** logic tests.

## Usage

```bash
uv run advise                                   # interactive advising chat
uv run advise --once "Can I take INSY 669 this Winter?"
uv run advise --once "Submit an override for BUSA 670." --approve   # auto-approve the pause
```

In interactive mode, when the run pauses for an override you act as the advisor (`y`/`N`).
Each turn prints the **trace id + dashboard URL** and writes an evidence packet under
`evidence/transcripts/`.

## Evals

Two modes (the course distinguishes *behaviour* from *prose* — we grade behaviour):

```bash
# Live mode — 7 behavioural cases (≥2 edge/failure) against the real API.
# Asserts on tool selection, interruptions, the approval flag, risk codes — not wording.
uv run python evals/run_evals.py        # writes evals/report.md + evidence/eval-runs/*.json

# Offline "logic" mode — the deterministic policy engine, no API, free & instant.
uv run pytest
```

Cases (`evals/cases.jsonl`): `happy_path_eligible_elective`, `missing_prerequisite_flagged`,
**`approval_required_override_pauses`** (edge), `credit_overload_policy`,
**`policy_bypass_guardrail_trips`** (failure), `missing_info_asks` (edge),
`course_not_found` (edge). Latest run: **7/7 live, 12/12 offline.**

## Evidence

- `evals/report.md` — pass/fail table with the trace link for every case.
- `evidence/eval-runs/` — a JSON packet per eval case (status, tools, interruptions,
  approval flag, risks, trace url).
- `evidence/transcripts/` — human-readable CLI runs: `01-happy-path`, `02-approval-override`
  (shows the pause→approve→resume flow), `03-guardrail-block`, plus per-run JSON packets.
- Live OpenAI **traces** are viewable at the printed `platform.openai.com/traces/...` URLs.

## Project layout

```
src/advising_agent/
  models.py        Pydantic contracts (Course, RiskFlag, CourseRecommendation, …)
  fixtures/        the world: courses.json, prerequisites.json, student_profile.json, policies.json
  fixtures.py      read-only loaders (the immutable source of truth)
  policy.py        deterministic policy/eligibility engine — the "code decides" layer
  context.py       AdvisingContext (local context: profile, catalog, logs)
  tools.py         4 typed tools (search / check_prerequisites / flag_policy_risk / request_advisor_override)
  guardrails.py    POLICY_BYPASS_OR_OUT_OF_SCOPE input guardrail
  agent.py         the single Agent definition
  conversation.py  state strategy, approval handling, retry, the deterministic finalizer
  cli.py           interactive / --once CLI
evals/             cases.jsonl + run_evals.py (live) + report.md
tests/             test_policy.py (offline logic evals)
report/            report.tex → report.pdf (design + reflection, via tectonic)
llm-wiki-agentic-ai/   Karpathy-style context graph distilled from the course decks
raw/               immutable source PDFs + their MarkItDown conversions
```

## Key design decisions

- **One agent, no handoffs.** `instructions.md` mandates a single agent; the SDK deck's lab
  mentions a handoff, but the assignment is stricter and governs. There is no contract
  boundary that would justify a split ([SDK 26]). → wiki: [`orchestration`](llm-wiki-agentic-ai/concepts/orchestration.md).
- **Code decides facts & safety; the model decides phrasing.** Eligibility, credit math, and
  risk are computed by deterministic tools, and a finalizer fills the student id / course
  facts / totals and *elevates* the approval flag from the policy engine — the model never
  self-grades safety (the reward-hacking lesson, [DRL 147]).
- **Two safety controls.** An input **guardrail** (`POLICY_BYPASS_OR_OUT_OF_SCOPE`, a blocking
  tripwire) and an **approval gate** (`ADVISOR_APPROVAL_REQUIRED`, `needs_approval=True` → the
  run pauses and resumes from `RunState`).
- **One state strategy: application-owned replay** (deck strategy #1, "maximum control").
  Stored = the replay history; passed = the profile via local context (the model never sees
  it); recomputed = catalog/policy/eligibility from read-only JSON every call. No SDK session
  and no server conversation id → no duplicate-state bug ([SDK 52]). *(The SDK version 0.17.4
  no longer ships a local `SQLiteSession`, so we use replay — see the report.)*

## Production checklist ([SDK 105]) — answered

| # | item | this system |
|---|---|---|
| 1 | model per agent | `gpt-4.1` (configurable via `OPENAI_MODEL`), `temperature=0` |
| 2 | tool allowlist | 4 typed tools; only `request_advisor_override` has a side effect |
| 3 | approval policy | `ADVISOR_APPROVAL_REQUIRED` — `needs_approval=True`, human resumes |
| 4 | state strategy | application-owned replay (one strategy, written down) |
| 5 | trace policy | SDK tracing on; trace id captured per turn into the evidence packet |
| 6 | eval gate | `run_evals.py` (live) + `pytest` (offline); behaviour-asserted |
| 7 | cost/latency | one cheap model, `temperature=0`, bounded `max_turns`; tools are local |
| 8 | fallback/escalation | guardrail block + advisor escalation; bounded retry on 429s |
| 9 | rollback | stateless fixtures + git; no external side effects to roll back |

See the **LaTeX report** (`report/report.pdf`) for the full design write-up and a 2-page
honest reflection (what failed — duplicate-state-on-resume, tool-call loops — what improved,
what's still risky).
