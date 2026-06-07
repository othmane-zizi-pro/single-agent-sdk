---
tags: [concept, core, tools]
updated: 2026-06-03
---
# Typed tools

**A tool is a contract between the model and your application** [SDK 36]: it defines what it
does, its required (typed) parameters, side effects, permission boundary, retry safety, and
failure modes. "The model chooses. Your code executes. The contract keeps that arrangement
safe."

## Schema design ladder [SDK 38]
- **Poor:** `run_action(query: str)` — stringly typed, generic blast radius [SDK 117].
- **Better:** `cancel_order(order_id: int, reason_code: str)` — typed, specific.
- **Best:** `request_order_cancellation(order_id, reason_code)` — **requires approval before
  side effect**, logs requester and trace_id. → [[human-approval]].

The Friday refund storm [SDK 64]: `refund_order(query)` (stringly typed) + no approval pause
+ unread traces → 4,300 refunds, 62 wrong. "The model did not go rogue. The harness was
missing." Fix [SDK 117]: make each tool specific, type the args, name side effects, add
approval where it belongs.

## Tool call lifecycle [SDK 39]
model selects → **validate schema** → policy/approval? → execute application code → return
**structured** result → trace & continue. "Most production incidents are decided in this
slide."

## Tool types [SDK 40] + MCP
function tool (your code/business system) · hosted OpenAI tool · hosted/local **MCP** tool
(expanded tool surface = expanded trust boundary; MCP forces the question "should this agent
use this capability in this context?" [MAS 95]). We use **function tools** only.

## In the SDK
```python
@function_tool
def check_prerequisites(course_id: str) -> PrereqCheck: ...
```
Python type hints + docstring become the tool schema the model sees.

## Our four typed tools
`search_courses` · `check_prerequisites` · `flag_policy_risk` · `request_advisor_override`
(`needs_approval=True`). Deterministic logic lives in tools, **not** the model — the
[[reinforcement-learning|reward-hacking]] lesson: don't let the model self-grade eligibility.
See [[../synthesis/assignment-mapping]].

Related: [[structured-output]] · [[human-approval]] · [[local-vs-model-context]]
