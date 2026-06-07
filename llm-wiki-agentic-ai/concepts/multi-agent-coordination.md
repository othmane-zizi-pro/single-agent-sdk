---
tags: [concept, multi-agent, breadth]
updated: 2026-06-03
---
# Multi-agent coordination (breadth)

Why we **don't** go multi-agent — and what we borrow anyway. Full deck notes:
[[../sources/multi-agent-systems]].

## When more agents help [MAS 9]
Only when work decomposes into clear roles and one agent is genuinely not enough. "The goal
is not more agents. The goal is clearer responsibility. If splitting the system makes
ownership murkier, you are designing the wrong split." Echoed by [SDK 26] and [Intro 100]:
*start with one agent.*

## The machinery (what we skip)
- **Topologies** [MAS 18]: star / hierarchy / mesh.
- **Communication** [MAS 50–61]: typed message headers, pub-sub/blackboard/gossip,
  distributed-systems failure modes (deadlock, message storm, clock drift).
- **Coordination** [MAS 64–73]: central scheduler ↔ hierarchy ↔ market (**Contract Net**
  auction) ↔ consensus (Raft/Paxos/PBFT).
- **Incentives & emergence** [MAS 15, 76–82]: reward design = org design; collusion,
  oscillation, free-riding. "If agents can game it, they eventually will."
- **Interop** [MAS 92–99]: A2A (exchange *work*) + MCP (tool/context discovery + auth).

All of this is real engineering cost and new failure surface. Our single agent incurs none
of it.

## What we keep [MAS 112]
The MAS "boring rules" apply to one agent too: **single responsibility, explicit contracts,
externalized state, observability-first, security by design.** Our advisor honors each —
see [[orchestration]] and [[../synthesis/assignment-mapping]].

Related: [[orchestration]] · [[reinforcement-learning]] · [[agent]]
