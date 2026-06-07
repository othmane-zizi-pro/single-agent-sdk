---
tags: [concept, orchestration, scope]
updated: 2026-06-03
---
# Orchestration: handoffs vs agents-as-tools (and why we use neither)

## The first question [SDK 56]
**Who owns the user-facing answer?**

| pattern | who replies | what changes | use when |
|---|---|---|---|
| Handoff | the specialist | active agent | ownership should move [SDK 58] |
| Agent-as-tool | the manager | nested tool call | a bounded sub-task; ownership stays [SDK 59] |

`as_tool()` exposes an agent as a callable tool; `handoffs=[...]` transfers control.

## When to split agents [SDK 61], [Intro 100], [MAS 9]
Split **only** when the contract changes — different tools, guardrails, approval policy,
model, output type, or owner. "Do not split just to make the architecture diagram look more
impressive. The traces have to make sense afterwards." MAS earns its complexity only when
one agent is not enough, and "if splitting makes ownership murkier, you're designing the
wrong split" [MAS 9].

## Our decision: a single agent, no handoffs
`../instructions.md` mandates **one agent, no multi-agent system**. The [SDK 124] lab text
mentions "one specialist handoff," but the assignment is stricter and **governs**. A single
advising agent has one contract (advice only), one approval policy, one output type — there
is no contract boundary that would justify a split. We still apply the single-agent design
principles the MAS deck stresses [MAS 112]: role clarity, explicit contracts, externalized
state, observability-first. We pay none of the multi-agent coordination cost
([[multi-agent-coordination]]).

Related: [[agent]] · [[multi-agent-coordination]]
