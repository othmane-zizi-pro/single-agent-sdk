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

## [2026-06-14] ingest | OpenAI Spinning Up in Deep RL (`SU`)
- Converted `../raw/spinningup-openai-com-en-latest.pdf` → markdown with MarkItDown
  (`../raw/converted-md/spinningup-openai-com-en-latest.md`, ~10k lines). The other 5 decks
  were already converted on 2026-06-03; this was the only remaining source.
- Read in full: Part 1 (key concepts), Part 2 (taxonomy), Part 3 (policy-gradient derivation),
  the "Spinning Up as a Deep RL Researcher" rigor chapter, and the PPO key-equations section;
  skimmed the VPG/TRPO/DDPG/TD3/SAC algorithm docs.
- Created `sources/spinning-up-deep-rl.md`. Registered citation code `SU` in `SCHEMA.md`
  (documentation → cite by **section number**, e.g. `[SU §7.2.5]`, not slides).
- Updated `concepts/reinforcement-learning.md` (now **core**, not breadth — the current
  `../instructions.md` is the RL/DRL assignment): added SU's precise vocab, the
  policy-optimization-vs-Q-learning fork, the policy-gradient equation, and the rigor playbook.
  Added cross-refs from `concepts/evals.md` (fair baseline · ≥3 seeds · ablations) and
  `concepts/tracing-and-evidence.md` ("measure everything"; broken RL fails silently).
- Updated `index.md` (new source row + RL one-liner + stats → 6 sources, 6 raw decks,
  23 content pages).
- Key finding: Spinning Up is the **implementation-grade backbone** for this assignment —
  MDP framing first ("design beats the algorithm"), simplest-algorithm-first, fast toy-env
  iteration (fits the 10–15 min limit), and honest baseline-vs-agent evaluation over multiple
  seeds. Its model-bias + silent-failure warnings feed the required failure-analysis section.
  Note: synthesis pages (`overview.md`, `assignment-mapping.md`) still describe the *previous*
  course-advising build and were left unchanged — migrating them is a separate task.

## [2026-06-14] query | Migrate synthesis to the RL/DRL assignment
- Decisions confirmed with Othmane: **domain = retail inventory replenishment**;
  **path = tabular Q-learning (headline) + DQN/PPO stretch bonus** (both equal value; "not a
  compute contest").
- Rewrote `synthesis/overview.md` — new thesis: *"the MDP design beats the algorithm"*; the
  agent = policy + MDP framing + baseline + safety envelope + evaluation + deploy decision.
  Re-cited all six decks (incl. `SU`) toward the RL framing; kept the three recurring questions.
- Rewrote `synthesis/assignment-mapping.md` — explicit MDP table (state/action/reward/
  transition/horizon/evaluator); mapped every new `instructions.md` deliverable + the 25-pt
  rubric → concept → concrete design; added a failure-analysis table (reward hacking, unsafe,
  instability, overfitting) and the policy/code/human decision split.
- Updated `index.md`: synthesis one-liners + a note that the wiki now spans two assignments
  (RL/DRL is current; the SDK-advisor concept tables are kept for reference, their governance
  ideas still apply).
- Next: write `../plan.md` from this mapping, then scaffold `../src/` (simulator → baseline →
  Q-learning → eval/plots → DQN/PPO stretch) and the LaTeX business memo.
