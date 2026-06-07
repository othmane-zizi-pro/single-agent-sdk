---
tags: [concept, safety, governance]
updated: 2026-06-03
---
# Autonomy & risk levels

## Autonomy is a ladder, not a switch [Harness 122–123]
read → plan → edit → test/PR → address review → merge → deploy/mutate. **Each rung needs its
own policy; skipping a level is how teams discover what they should have approved first.**
"Autonomy should rise only as evidence rises" [Intro 96]; rollout stages offline → shadow →
assistive → semi-autonomous → autonomous [Intro 95]. RL framing: exploration is fenced;
"an explorer without guardrails is a liability that learns" [DRL 56].

## Risk levels & required controls [Intro 96]
| risk | example | required control |
|---|---|---|
| Low | summarize a public doc | citation checks |
| Medium | draft a customer response | policy + human review |
| High | update an operational record | approval, rollback, trace |
| Critical | move money, change access, affect safety | explicit authorization, formal controls |

## Stop rules [Harness 126]
Stop and ask for human review on conflicting docs, auth/permission changes, production-data
mutation, a required check that cannot run, scope blowout. "Stop rules protect both the user
and the agent." Escalation is part of the design, not an admission of weakness [Harness 125].

## Where our agent sits
Advising is **assistive / medium-risk**: it recommends, it does not enrol. The one action
that *would* be higher-risk — submitting an override — is gated by
[[human-approval|`ADVISOR_APPROVAL_REQUIRED`]]. Our explicit boundary:
- **Permitted:** search catalog, check prereqs, flag risks, recommend, ask for info.
- **Forbidden / escalate:** self-approving overrides, bypassing prerequisites, guaranteeing
  outcomes → [[guardrails|`POLICY_BYPASS`]].
- **Logging:** every run leaves an [[tracing-and-evidence|evidence packet]].

Related: [[human-approval]] · [[guardrails]] · [[agentic-foundations]]
