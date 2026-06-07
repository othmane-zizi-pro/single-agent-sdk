---
tags: [concept, safety, approval, escalation]
updated: 2026-06-03
---
# Human approval (escalation)

The blocking, named control at the center of our design. "Automate what can be automated.
Pause for what cannot" [SDK 63].

## The mechanism [SDK 67]
```python
@function_tool(needs_approval=True)
async def cancel_order(order_id: int) -> str:
    return f"Cancelled order {order_id}"

result = await Runner.run(agent, "Cancel order 123.")
if result.interruptions:
    state = result.to_state()
    for interruption in result.interruptions:
        state.approve(interruption)        # or state.reject(...)
    result = await Runner.run(agent, state)  # resume the SAME run
```

## Approval lifecycle [SDK 68–69]
1. Model decides a reviewed tool call is needed.
2. SDK records an **interruption**.
3. Result returns `interruptions` + resumable **state** (often *no* final output yet).
4. Application approves or rejects.
5. The **same run resumes from state** — *not* a new user turn.

> "Approvals are paused runs, not new user turns. Treating them as new turns is how you lose
> context." [SDK 68] In the harness this is a first-class **protocol event**
> (`requestApproval` → allow/deny), not a prompt convention [Harness 59–61].

## The design question [SDK 71], [Intro 93], [MAS 137]
> "Would we be comfortable if this happened at 3 a.m. with no human in the loop?"
If no, add one of: approval, narrow tool permission, dry run, audit log, eval case. Refuse
to ship until at least one is in place. Human review is a **designed system, not a backup
plan** [MAS 137]; "preference is not permission" [DRL 134].

## Resume gotcha (learned the hard way)
When resuming a paused run, call `await Runner.run(agent, state)` — do **NOT** pass `context=`
again. The `RunState` already carries the run context *including the approvals you just
recorded*; re-passing a fresh context clobbers them, so the run restarts and re-pauses on the
same tool **forever** (the tool body never executes). This bit us in `openai-agents` 0.17.4 and
took A/B variant testing to root-cause. See [[runner-and-state]].

## Our named escalation rule
`ADVISOR_APPROVAL_REQUIRED` — implemented via `needs_approval=True` on
`request_advisor_override`. The run **pauses** (interruption); no override is "submitted" and
no committed recommendation is finalized until a human advisor approves. Triggered by:
enrolling without prereqs, credit overload, instructor-permission courses, or
below-good-standing load changes. This is the lab's "pause before submitting an override"
[SDK 125]. Tested by `approval_required_override_pauses`. See [[evals]].

Related: [[guardrails]] · [[runner-and-state]] · [[autonomy-and-risk]]
