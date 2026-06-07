---
tags: [source, harness, ops]
updated: 2026-06-03
---
# Source — Harness Engineering

**Deck code:** `Harness` · 158 slides. Based on three OpenAI articles (Harness engineering;
Symphony orchestration spec; Codex App Server). The discipline of building the **control
system around** coding agents — relevant to us for *legibility, plans-as-artifacts,
approvals, evidence, and evals*.

## Core ideas
- **Thesis [Harness 2–3, 156]:** "Agents amplify the environment they are placed in. Clear
  repo, clear tools, clear tests → more leverage. Messy repo → faster mess." A harness makes
  agent work **legible, bounded, repeatable, reviewable** [Harness 6].
- **Six words [Harness 7]:** harness, legibility, worktree, gate, approval, evidence.
- **Legibility [Harness 22–32]:** "if the agent cannot see it, the agent cannot use it."
  Push durable knowledge into the repo; use a small **AGENTS.md table of contents** +
  **progressive disclosure**, not a giant instruction blob.
- **Plans as first-class artifacts [Harness 33–38]:** a plan names goal, scope, files, stop
  rules, gates, assumptions, open questions, evidence. "If the plan is sloppy, that
  sloppiness shows up in the diff." → motivates our `../plan.md`.
- **Architecture as enforceable rules [Harness 40–47]:** docs explain, linters/tests
  enforce. **Error messages are prompts** — name the rule, why, where, the fix, the verify
  command. "If the same review comment appears three times, promote it into the harness."
- **Codex harness primitives [Harness 49–64]:** Item → Turn → Thread; approval is a
  **protocol event** (`requestApproval` → allow/deny), not a prompt convention →
  reinforces [[human-approval]].
- **Tools, sandboxes, skills [Harness 66–72]:** policy is the boundary; worktree isolation
  (one task/workspace/branch); skills are versioned operating procedures.
- **Autonomy ladder [Harness 122–124]:** read → plan → edit → test/PR → review → merge →
  deploy. Each rung needs its own policy. Approval policy belongs in **config, not memory**.
  Stop rules protect both user and agent → [[autonomy-and-risk]].
- **Evals & evidence [Harness 110–115]** → [[evals]] + [[tracing-and-evidence]]. Harnesses
  evaluate the **process**, not just the code: did it read the right docs, stay in scope,
  run the right gates, request approval, produce evidence? "A correct diff produced by an
  out-of-scope agent is still a failed run." The **evidence packet** (task id, prompt/plan,
  model, files, commands, results, screenshots/traces, approvals, follow-ups) is what turns
  "it worked" into a record you can audit on Friday.
- **Entropy & garbage collection [Harness 102–108]:** agents copy local patterns, so bad
  patterns spread; cleanup must be scheduled. Golden principles → promote into checks.

## Five design questions [Harness 155]
1. What can the agent see? 2. What can it do? 3. What proves progress? 4. What stops the
run? 5. What gets better after each failure? — our agent answers these via local context,
typed tools, evidence packet, the approval gate, and the eval suite.
