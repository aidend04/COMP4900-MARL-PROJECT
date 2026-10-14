# AI Use Log

This is our running record of AI assistance used in the project. It supports the course's AI citation requirement and links each use to the relevant work, files, and pull request.

## Running log

Replace the placeholder row below with real entries. Use one row per distinct use; several entries can link to the same pull request.

| Entry ID | Date / contributor | AI tool / model | Purpose and prompt reference | Contribution / affected files | Kanban card | Pull request / commit | Human review and verification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AI-001 | 2026-10-14 / Ethan Abraham | Anthropic, Claude Code (cloud session, then desktop app); model: Not shown (cloud session), Claude Opus 5.5 (desktop app) | Built and refined CLAUDE.md with Claude. Used proposal document as a baseline for Claude to recreate as context for it to help us with quick access our research points.| `CLAUDE.md`, `docs/ai-use.md` | Make a CLAUDE.md file | Pending | Pending: Ethan to review the diff before opening the PR; Aiden to review the PR |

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
