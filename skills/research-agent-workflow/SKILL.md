---
name: research-agent-workflow
description: Research coding workflow for MNN experimental features. Use when planning, implementing, reviewing, or resuming research-oriented changes that need strict scope control, wiki state tracking, branch hygiene, and incremental reviewable delivery.
---

# MNN Research Agent Workflow

> Trigger: use this skill for experimental or research-driven engineering tasks,
> especially when the user is worried about scope creep, branch sprawl, lost
> context, or agent-written code becoming hard to review.

This skill controls how an agent works. It does not replace topic-specific
technical skills such as LLM support, new operators, ARM optimization, or CI.

## Required Startup

1. Read the repository `AGENTS.md` / active project instructions.
2. Read the topic wiki before implementation:
   - `wiki/<topic>/README.md`
   - `wiki/<topic>/implementation-plan.md`
   - `wiki/<topic>/open-questions.md` if present
   - If this repo uses `.wiki/`, use the matching `.wiki/<topic>/...` path.
3. Check the current git state with `git status --short`.
4. Identify whether the request is planning, implementation, review, resume, or
   cleanup.
5. State the current scope before editing files.

If the topic wiki does not exist, create or propose the smallest useful wiki
state before implementation.

## Scope Gate

Before code edits, define:

- Scope: what will be delivered in this task.
- Non-scope: related work that must not be implemented now.
- Expected modules/files.
- Validation plan.
- State updates: wiki files that should be updated at the end.

For fragile research work, ask for confirmation before implementing if the
scope materially changes the current design.

Read `references/task-scope.md` when the request is broad, multi-module, or
ambiguous.

## Implementation Rules

- Do not access `schema/private/` or `source/internal/`.
- Read relevant source before proposing edits.
- Use Chinese for user-facing planning, reviews, and wiki / documentation written
  for the user. Use English for code, source files, code comments, identifiers,
  tests, commit messages, PR titles, and changelog-style summaries.
- Prefer one branch / worktree / draft PR per small deliverable.
- Keep changes minimal and reviewable.
- Do not mix design docs, scheduler logic, backend changes, benchmarks, and CI
  retuning in one task unless explicitly requested.
- Prefer mock or isolated tests before wiring experimental behavior into the
  LLM runtime.
- Preserve MNN performance and binary-size priorities.
- Before editing files, explain the intended edits.

Read `references/branch-and-pr.md` before creating branches, worktrees, commits,
or PR summaries.

## Completion Rules

At the end of a non-trivial task, update or propose updates to the topic wiki:

- What changed.
- What remains incomplete.
- Tests run.
- Risks and known limitations.
- Next smallest task.

After changing research design assumptions, grep the topic wiki for superseded
terms from the previous design and reconcile contradictions before finishing.
Examples include old trace formats, old budget units, unsupported subsystems that
are now in scope, or policy names that changed.

For staged baseline work, distinguish simulated accounting from real runtime
effects in code logs, wiki status, and final user messages. Do not describe a
resource movement baseline as implemented until backend resources are actually
released/reloaded or otherwise affected.

Read `references/wiki-state.md` when updating or reconstructing project state.

After completing any non-trivial skill-driven task, run the Retrospective skill
and update the relevant skill only with reusable lessons.
