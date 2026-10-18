# AI Use Log

This is our running record of AI assistance used in the project. It supports the course's AI citation requirement and links each use to the relevant work, files, and pull request.

## Running log

Replace the placeholder row below with real entries. Use one row per distinct use; several entries can link to the same pull request.

| Entry ID | Date / contributor | AI tool / model | Purpose and prompt reference | Contribution / affected files |
| --- | --- | --- | --- | --- |
| AI-001 | 2026-10-14 / Ethan Abraham | Anthropic, Claude Code (cloud session, then desktop app); model: Not shown (cloud session), Claude Opus 5.5 (desktop app) | Built and refined CLAUDE.md with Claude. Used proposal document as a baseline for Claude to recreate as context for it to help us with quick access our research points.| `CLAUDE.md`, `docs/ai-use.md` |
| AI-002 | 2026-10-17 / Aiden Dsouza | Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5 | Rubric review of the Draft tab of the proposal against the instructor's design-doc requirements: inconsistencies, gaps, risks, suggested fixes. Prompt: "Run a comprehensive review on the Draft tab of the MARL - Project Proposal…". Conversation is in the claude.ai Project. | Draft tab of [MARL - Project Proposal](https://docs.google.com/document/d/17HkHDRMuwPThTEuvaUXZlCOuXGG5NcDrOIlu-tjuJHo/edit) (review only, no text written). Human checks: pending. The team decides every open design choice and verifies the textbook refs (§3.4–3.5 pp. 49–56; §9.3.2 p. 226; §9.4.2 Fig. 9.3 p. 235; §9.5.3 p. 249; §9.5.4–9.5.5 p. 259) and Yu et al. (2022) before citing them. PR: [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5) |
| AI-003 | 2026-10-17 / Aiden Dsouza | Anthropic, Claude (claude.ai) with Claude in Chrome; model: Claude Opus 5.5 | Posted 50 "[Claude review]" comments on the Draft tab, anchored to the passages flagged in AI-002. Corrected 4 that wrongly called pending suggestions "merged duplicates". Prompt: "make appropriate comments regarding the review into the draft doc…". | Draft-tab comments only; no doc text changed (one accidental suggestion was rejected immediately). Human checks: pending. The team reviews each comment before acting, and accepts or rejects all pending suggestions before export. PR: [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5) |
| AI-004 | 2026-10-17 / Aiden Dsouza | Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5 | Explained the review comment on the episode time limit: why the undefined "All Actions Possible" upper bound conflicts with the separate "par" formula, and why agents and the critic should observe the normalised time τ = t/T_max. Prompt: "…can you explain this point better". | Proposal doc, Draft tab: Loss Condition, Time Bounds and Reward Structure. Human checks: pending. The team chooses the T_max values and the time-penalty design. PR: [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5) |
| AI-005 | 2026-10-17 / Aiden Dsouza | Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5 | Explained a per-agent critic V(h_i, s) vs. one shared critic V(s): bias when the critic can't see what agents know, variance, fairness against the IA2C baseline, plus suggested doc wording. Prompt: "What is the impact of choosing the critic to be per agent or a singular shared?" | Proposal doc, Draft tab: Solution Approach (main solution). Human checks: pending. Verify textbook §9.4.2 (pp. 232–235, including the Lyu et al. 2023 point it cites) and Yu et al. (2022) §5.2 before citing. PR: [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5) |
| AI-006 | 2026-10-17 / Aiden Dsouza | Anthropic, Claude (claude.ai) with Claude in Chrome; model: Claude Opus 5.5 | Inserted suggested edits with "[Claude review] Why:" notes into the Draft tab: alarm radius, maximum hold time K, guard spawn values, communicator map and staleness, message vocabulary, formal model table, time limit T_max, reward structure, RQ1/RQ2, Significance wording, baseline wording and fairness, Solution memory sentence, testing protocol. Prompt: "in SUGGESTION mode add in what you think needs to still be done and why + a table with the detailed formal model". | Proposal doc, Draft tab: suggestions and comments only, nothing accepted. One accidental whole-tab replacement was undone immediately. Human checks: pending. The team confirms via version history, accepts or rejects each suggestion, and sets the placeholder values. PR: [#6](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/6) |
| AI-007 | 2026-10-17 / Aiden Dsouza and Ethan Abraham | Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5 | Drafted the slide ruleset for Claude Design: deck structure locked to the FINAL tab, no made-up content or results, exact numbers and names, question list, final checklist. | `claude_slide-ruleset.md` (in the claude.ai Project files). Human checks: pending. The team reviews the rules against the course's presentation requirements. PR: Pending |
| AI-008 | 2026-10-17 / Aiden Dsouza and Ethan Abraham | Anthropic, Claude Design; model: Claude Opus 5.5 | Built the proposal slide deck from the FINAL tab of "MARL - Project Proposal" following the slide ruleset (AI-007). | [Heist on a Budget — Project Proposal](https://docs.google.com/presentation/d/18StiE2g2R_irjuwJR1lpBrpOiyCrNNKpZ9q36aim3Zo/edit) (33 slides). Human checks: pending. The team checks every slide against the FINAL tab and runs the ruleset's checklist (section 7). PR: Pending |

## Keeping the log up to date

1. **Record the use while working.** Include AI assistance with code, debugging, tests, explanations, writing, or slides. Describe the task and how the output influenced the work; avoid vague entries such as “used AI for coding.”
2. **Record the source accurately.** Include the provider, tool, model or version if available, and date. Write `Not shown` when the model is unavailable. Save a prompt summary and, where available, a conversation or transcript reference. Follow any citation format specified by the course.
3. **Connect the evidence.** Link the Kanban card, affected files or sections, and the PR that contains the AI-assisted work. If the work has no PR, write `N/A` and link the relevant artifact, such as slides in the shared Drive folder.
4. **Close the loop before merging.** Replace `Pending` with the PR link, record human checks and their results, and have the other person review the entry alongside the code. Keep earlier entries when adding new ones.

## Reference from the pull request

Add the relevant entry IDs to the PR description so the PR points back to this log:

```markdown
AI use: AI-001, AI-002 — see docs/ai-use.md in this PR.
```

Use only IDs that exist in the log. This gives a traceable path in both directions: **AI-use entry → card / files / PR**, and **PR → AI-use entries**.
