---
tags: [source, multi-agent, breadth]
updated: 2026-06-03
---
# Source — Building Multi-Agent Systems

**Deck code:** `MAS` · 157 slides. Module 4: "from single agents to digital organizations."
**Breadth context for us:** our assignment is deliberately *single-agent*
([[orchestration]]), so this deck mainly tells us *what we are choosing not to build*, and
why that restraint is correct ([SDK 26], [Intro 100]).

## Core ideas
- **Why MAS [MAS 9–10]:** earn the complexity only when one agent is not enough — context
  limits, specialization, parallelism, resilience, distributed ownership. "MAS is an
  organizational design problem at least as much as a model design problem." If a split
  makes ownership *murkier*, it's the wrong split.
- **Emergence [MAS 15–16]:** local interactions → global behavior nobody wrote down. Useful
  (resilience, efficiency) vs dangerous (collusion, oscillation, opacity). "The
  architecture decides which version shows up."
- **Taxonomy & topology [MAS 17–18]:** star, ring, mesh, hierarchy, heterarchy; sync vs
  event-driven; central KB vs ledger vs gossip; cooperative/competitive/hybrid.
- **Communication [MAS 50–61]:** channels (direct, pub-sub, stigmergic, blackboard, gossip);
  typed message headers (trace_id, agent_id, deadline, idempotency key); distributed-systems
  failure modes return in "agent clothing" (deadlock, message storm, clock drift).
- **Coordination [MAS 64–73]:** central scheduler ↔ hierarchical ↔ market ↔ gossip
  consensus; **Contract Net Protocol** (task auction); consensus (Raft/Paxos/PBFT). "The
  right choice depends on the cost of being wrong."
- **Incentives [MAS 76–82]:** reward design is organizational design; risks (free-rider,
  collusion, front-running); "if agents can game it, they eventually will."
- **MARL bridge [MAS 83–90]:** multi-agent RL adds non-stationarity, credit assignment,
  partial observability, incentive conflict. "Most business MAS should start without MARL —
  and earn it." Connects to [[reinforcement-learning]].
- **Interoperability [MAS 92–99]:** A2A (agents exchange *work* — task ids, progress,
  retries) + MCP (tool/context discovery + auth scope). Trace + policy keep both honest →
  see MCP note in [[typed-tools]].
- **Design principles [MAS 112]:** single-responsibility agents, explicit contracts, fail
  fast, externalize state, observability-first, loose coupling, versioning, security by
  design.
- **Ops, eval, HITL [MAS 121–143]:** golden signals; multi-layer eval grid (agent →
  interaction → system → business → ethics); guardrail patterns; HITL taxonomy (approval
  gate / feedback / coaching / override). "Human review is a designed system, not a backup
  plan." → reinforces [[human-approval]] + [[autonomy-and-risk]].

## Takeaway for our build
The MAS deck's single-agent design principles (role clarity, explicit contracts,
externalized state, observability-first) apply *directly* to a single agent — we honor them
without paying multi-agent coordination cost. See [[multi-agent-coordination]].
