# Branch and PR Reference

Use this reference before creating branches, worktrees, commits, or PR
summaries for research work.

## Branches

Use one branch per small deliverable.

Suggested names:

```text
research/<topic>-design
research/<topic>-trace-loader
research/<topic>-scheduler-mru
research/<topic>-runtime-hook
research/<topic>-benchmark
```

If multiple agent tasks must run at once, prefer `git worktree` so each task has
an isolated checkout.

## Commits

Follow the repository commit style:

```text
[Module:Type] One-line English summary
```

Examples:

```text
[LLM:Feature] Add dynamic memory trace parser
[LLM:Test] Add MRU scheduler unit tests
[Doc:Doc] Document dynamic memory baseline scope
```

Do not commit unrelated dirty work. If unrelated changes exist, mention them
and leave them untouched.

## Draft PR Summary

Use this shape for agent-authored draft PRs:

```text
## Summary
- ...

## Scope
- ...

## Non-scope
- ...

## Validation
- ...

## Risks / limitations
- ...

## Next task
- ...
```

## Review Rules

- Keep design claims traceable to wiki or source.
- Keep implementation claims traceable to changed files.
- State tests that were not run and why.
- Never mark experimental work as production-ready unless the validation
  actually covers that claim.
