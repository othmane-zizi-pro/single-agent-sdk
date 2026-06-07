Build a small but real single-agent system using the OpenAI Agents SDK. The system should help a student make a decision in a domain you already understand well: course advising at McGill.

You construct the small fixtures yourself: a fake course catalog, a prerequisite table, a student profile, and a few policy rules. Keep them small; about ten courses is plenty. The point is to scope the world the agent operates in, not to model McGill. The agent then uses those fixtures to help a student choose courses, surface risks, and decide when human advisor approval is required.

Scope

One agent. No multi-agent system. No production deployment. No broad autonomous side effects. The point is to do one agent well.

What to build

Agent implementation — Python or TypeScript Agents SDK app.
At least 2 typed tools — for example search_courses, check_prerequisites, or flag_policy_risk.
Structured output — a typed recommendation object the rest of your code could consume.
One guardrail or escalation rule — explicit, blocking, named.
A clear state strategy — what is stored, what is passed, what is recomputed.
At least 5 eval cases — including at least 2 edge or failure cases.
Evidence packet — traces, logs, screenshots, run transcripts.
Reflection — 1–2 pages: what failed, what improved, what is still risky.
How you will be graded — 25 points

Category

Points

Agent design and use-case clarity

4

Correct SDK use — tools, structured output

5

Guardrails, approval logic, state strategy

5

Eval cases and trace / evidence quality

5

README, reproducibility, usability

3

Reflection and failure analysis

3

Four things to know

Every assignment is a code project. You ship a working repo with a great README.md — slide decks alone are not a passing submission.

We grade behavior over polish: a working agent with sloppy slides will outscore a polished slide deck with no working code. AI assistance is allowed and expected, but you own the design, and you must be able to defend any decision in a one-minute review. Bring failures to class. The rubrics reward honest failure analysis, not the illusion that everything worked the first time.