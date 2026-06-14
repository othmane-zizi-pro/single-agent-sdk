# Wiki schema — `llm-wiki-agentic-ai`

This is the **schema layer** of a Karpathy-style LLM wiki (see `../karpathy-llm-wiki.md`).
It tells any LLM/agent how this wiki is structured and how to maintain it. The wiki is a
**persistent, interlinked context graph** distilled from the course materials in `../raw/`
(converted to markdown in `../raw/converted-md/`). It exists so the course-advising agent's
design decisions can be **grounded in and defended from course concepts**.

## Three layers (per the Karpathy method)
1. **Raw sources** — immutable PDFs in `../raw/` + their MarkItDown conversions in
   `../raw/converted-md/`. We read these; we never edit them.
2. **The wiki** — this directory. LLM-generated, interlinked markdown. We own it.
3. **The schema** — this file + the project `../CLAUDE.md`.

## Directory layout
- `index.md` — catalog of every page (content-oriented). Read this first to navigate.
- `log.md` — append-only chronological record (ingests, queries, lints).
- `sources/` — **one summary page per deck.** Faithful "what this deck says" notes.
- `concepts/` — **cross-deck concept pages.** Each distills one idea that recurs across
  multiple decks and links to where it appears. This is where synthesis lives.
- `synthesis/` — top-level `overview.md` (the unifying thesis) and `assignment-mapping.md`
  (maps every assignment requirement → concept → our concrete design decision).

## Conventions
- **Wikilinks:** link related pages with `[[page-name]]` (Obsidian-style, no extension).
- **Source citations:** cite a deck + slide range with a short code, e.g. `[SDK 124–126]`.
  Codes: `SDK` = openai-agents-sdk · `Intro` = intro-to-agentic-ai · `Harness` =
  openai-harness-engineering · `MAS` = multi-agent-systems · `DRL` =
  deep-reinforcement-learning · `SU` = spinning-up-deep-rl. Slide numbers are the `n/total`
  markers in the converted md. `SU` is documentation, not slides — cite by **section
  number** (`[SU §7.2.5]`) or chapter name (`[SU "Researcher"]`).
- **Frontmatter:** each page starts with YAML `tags` + `updated` for Obsidian Dataview.
- **One idea per concept page.** Keep pages short and linked rather than long and isolated.

## Maintenance workflow
- **Ingest:** read a raw source → write/update its `sources/` page → update affected
  `concepts/` pages → update `index.md` → append a `log.md` entry.
- **Query:** read `index.md` → drill into relevant pages → answer with `[citations]`. File
  good answers back as new pages when they're reusable.
- **Lint:** check for contradictions, stale claims, orphan pages, missing cross-references,
  concepts mentioned but lacking a page.
