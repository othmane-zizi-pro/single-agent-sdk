---
tags: [concept, safety, guardrails]
updated: 2026-06-03
---
# Guardrails

**Guardrails automate checks; approvals ask a person/policy to decide** [SDK 65]. Both
belong in serious systems. See [[human-approval]] for the approval half.

## Four controls [SDK 65]
| control | what it does |
|---|---|
| Input guardrail | block/flag **before** the main agent runs |
| Output guardrail | validate/redact **before** the response leaves |
| Tool guardrail | check tool args/results at the boundary |
| Human approval | pause **before** a sensitive side effect → [[human-approval]] |

## Input guardrail pattern [SDK 66]
A small guardrail agent classifies the input and returns a `GuardrailFunctionOutput` with a
**tripwire**. If tripped, the SDK raises `InputGuardrailTripwireTriggered` and the run is
**blocked** before the main agent acts.

```python
@input_guardrail
async def policy_bypass_guardrail(ctx, agent, input) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_bypass_request,
    )
```

## Boundaries [SDK 70]
Input guardrails run for the first agent; output guardrails for the final-output agent; tool
guardrails on attached tools. **"Distance from the action is distance from accountability"**
— put the check next to the side effect.

## Decorative guardrails are a failure mode [SDK 119]
Policy only as prose, side effects before review, checks after damage, no negative tests.
Fix: check at the boundary, require approval for sensitive tools, add eval cases for the
blocked behaviors. "A guardrail that cannot be tested is a guardrail nobody trusts."

## Prompt injection / trust [Intro 91], [DRL 134]
"Untrusted content is **data, never authority**." A user instruction to *bypass policy* is
untrusted input, not a command. "Preference is not permission."

## Our named guardrail
`POLICY_BYPASS_OR_OUT_OF_SCOPE` — trips on requests to ignore prerequisites/policy, demand
guarantees, raise academic-integrity issues, or go out of advising scope → blocked + "see a
human advisor." Tested by eval case `policy_bypass_guardrail_trips`. See [[evals]].

Related: [[human-approval]] · [[autonomy-and-risk]] · [[typed-tools]]
