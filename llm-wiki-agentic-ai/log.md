# Log — `llm-wiki-agentic-ai`

Append-only. Each entry: `## [date] type | title`. Grep the last 5 with
`grep "^## \[" log.md | tail -5`.

## [2026-06-03] ingest | All five course decks
- Converted 5 PDFs → markdown with MarkItDown (`../raw/converted-md/`).
- Read in full: `openai-agents-sdk`, `intro-to-agentic-ai`, `openai-harness-engineering`,
  `multi-agent-systems`; read ~80% of `deep-reinforcement-learning` (foundations → PPO →
  RLHF → practical system design → retail; remainder is labs/takeaways).
- Created wiki: `SCHEMA.md`, `index.md`, `log.md`, 5 source pages, 14 concept pages,
  `synthesis/overview.md`, `synthesis/assignment-mapping.md`.
- Key finding: the `SDK` deck contains the exact assignment lab ("course advising agent,"
  [SDK 124–126]). The doctrine across all decks is consistent — *the agent is not the
  model* ([Intro 7], [SDK 7]); it is model + typed tools + state + guardrails + approvals
  + traces + evals. This wiki is the persistent record of that doctrine.

## [2026-06-03] query | Grounding the agent design
- Produced `synthesis/assignment-mapping.md` linking each `../instructions.md` requirement
  to the concept(s) that justify our design choice in `../plan.md` / `../src/`.
