# Wiki State Reference

Use this reference when creating, updating, or reconstructing research context.

## Recommended Topic Layout

Use the existing wiki root if present. Prefer `.wiki/<topic>/` when the repo
already uses `.wiki/`; otherwise use `wiki/<topic>/`.

```text
<wiki-root>/<topic>/
  README.md
  design.md
  implementation-plan.md
  open-questions.md
  notes.md
  adr/
    0001-baseline-scope.md
```

Do not create all files by default. Create the smallest set needed for the
current task.

## File Roles

| File | Role |
|------|------|
| `README.md` | One-screen topic overview and links |
| `design.md` | Current technical design and assumptions |
| `implementation-plan.md` | Ordered task list and current status |
| `open-questions.md` | Unresolved decisions blocking implementation |
| `notes.md` | Chronological notes from implementation/review |
| `adr/*.md` | Stable decisions that should not be rediscovered |

## Status Update Template

Append or update concise state:

```text
## <YYYY-MM-DD> Update

Changed:
- ...

Validation:
- ...

Risks:
- ...

Next:
- ...
```

## Context Recovery

When resuming after context loss:

1. Read `README.md`, `implementation-plan.md`, and latest `notes.md`.
2. Check `git status --short`.
3. Read only source files related to the active task.
4. Restate the current task and last known state before editing.

Do not rely on chat history if wiki and git state disagree.
