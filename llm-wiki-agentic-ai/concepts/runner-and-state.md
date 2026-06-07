---
tags: [concept, core, state]
updated: 2026-06-03
---
# Runner & state

## One run = one application turn [SDK 48]
A single `Runner.run` may call the model several times, execute tools, switch agents, pause
for approval, stream events, and return a result carrying state. To the application, all of
that is **one turn**.

## Result is more than `final_output` [SDK 73–75]
Result surfaces: `final_output`; `to_input_list()`/history; `last_agent`;
`last_response_id`; `interruptions` + resumable state. An **interrupted run may have no
final answer — that is expected, not a bug** [SDK 75]; the payload is *what needs approval,
why, and the state to continue*. See [[human-approval]].

## State strategies — pick exactly one [SDK 49–52]
| strategy | where state lives | good fit |
|---|---|---|
| Replay history | your application | maximum control |
| **SDK session** (`SQLiteSession`) | your storage + SDK | durable, resumable chat |
| Conversation ID | OpenAI Conversations API | server-managed state |
| Previous-response ID | OpenAI Responses API | light continuation |

**The duplicate-state bug [SDK 52]:** replaying full history *and also* passing a
server-managed continuation → duplicated context, strange answers, higher cost, confusing
traces. "Pick one state strategy. Write it down. Test it." [Harness] and [DRL 152] agree:
*no trace, no learning system.*

## A good application stores [SDK 76]
request id, trace id, model & agent names, tool calls & outcomes, approvals & reviewers,
final output or interruption state, eval status → this is the [[tracing-and-evidence|evidence
packet]].

## Our choice (written down, per [SDK 52])
**Application-owned replay** — deck strategy #1, "maximum control" — and *nothing else* (no SDK
session, no Responses/conversation id). After each completed turn we keep
`history = result.to_input_list()` and pass it as the next turn's input. Student profile rides
in [[local-vs-model-context|local context]]; catalog/policy/eligibility are **recomputed** from
read-only JSON every tool call; on approval we resume the **same run** from `result.to_state()`,
never from the user's last message.

> **Why replay and not the deck's `SQLiteSession`?** The installed SDK (`openai-agents`
> 0.17.4) no longer ships a local `SQLiteSession`; replay is equally valid, fully inspectable,
> and avoids the duplicate-state bug by having exactly one conversation-truth source. Adapting
> the deck's idealized API to the real installed SDK was itself part of the work.

> **Gotcha we hit:** the approval pause is a *within-run* pause via `RunState`, not a second
> conversation strategy. When resuming (`Runner.run(agent, state)`) you must **not** re-pass
> `context=` — the `RunState` already carries the context incl. the approvals you recorded;
> re-passing a context clobbers them and the run re-pauses forever. See [[human-approval]].

Related: [[agent]] · [[human-approval]] · [[tracing-and-evidence]]
