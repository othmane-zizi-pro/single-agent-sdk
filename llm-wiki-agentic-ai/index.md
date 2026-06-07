---
tags: [index]
updated: 2026-06-03
---
# Index — `llm-wiki-agentic-ai`

Content catalog of the course context graph. Start here, then drill in. Navigation:
[[SCHEMA]] (conventions) · [[log]] (history) · [[synthesis/overview]] (the thesis) ·
[[synthesis/assignment-mapping]] (requirement → design).

## Synthesis
| page | what it gives you |
|---|---|
| [[synthesis/overview]] | the single thesis across all five decks + concept graph |
| [[synthesis/assignment-mapping]] | every `instructions.md` requirement → concept → our design decision |

## Sources (one per deck)
| page | deck | code |
|---|---|---|
| [[sources/openai-agents-sdk]] | Building AI Agents with the Agents SDK (contains our lab) | `SDK` |
| [[sources/intro-to-agentic-ai]] | Building Agentic AI Systems (foundations) | `Intro` |
| [[sources/harness-engineering]] | Harness Engineering | `Harness` |
| [[sources/multi-agent-systems]] | Building Multi-Agent Systems | `MAS` |
| [[sources/deep-rl-for-agentic-ai]] | Deep RL for Agentic AI | `DRL` |

## Concepts — core (directly used by our agent)
| page | one-liner |
|---|---|
| [[concepts/agent]] | the seven fields; "the agent is not the model"; start with one |
| [[concepts/typed-tools]] | tools are contracts, not plugins; the schema-design ladder |
| [[concepts/structured-output]] | `output_type` Pydantic; result becomes application data |
| [[concepts/local-vs-model-context]] | `RunContextWrapper`; the model never sees local context |
| [[concepts/runner-and-state]] | one run = one turn; pick exactly one state strategy |
| [[concepts/guardrails]] | input/output/tool guardrails; tripwires; trust boundary |
| [[concepts/human-approval]] | `needs_approval`; interruptions; resume from state |
| [[concepts/tracing-and-evidence]] | trace before tuning; the evidence packet |
| [[concepts/evals]] | golden scenarios; grade the path, not the prose |
| [[concepts/orchestration]] | handoff vs agent-as-tool; why we stay single-agent |

## Concepts — breadth (course context)
| page | one-liner |
|---|---|
| [[concepts/agentic-foundations]] | perceive-reason-act-learn; workflow vs agent; the 8-item checklist |
| [[concepts/autonomy-and-risk]] | the autonomy ladder; risk levels; stop rules |
| [[concepts/cognitive-frameworks]] | BDI/OODA/ReAct/Reflection/ToT/ReWOO |
| [[concepts/reinforcement-learning]] | MDP/Bellman; algorithm families; RLHF; reward hacking |
| [[concepts/multi-agent-coordination]] | topologies/coordination/A2A+MCP; why we skip it |

**Stats:** 5 sources · 15 concepts · 2 synthesis · 22 content pages. Raw decks:
`../raw/converted-md/` (5).
