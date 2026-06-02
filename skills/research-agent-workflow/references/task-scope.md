# Task Scope Reference

Use this reference when a research request is broad, ambiguous, or likely to
turn into multiple patches.

## Deliverable Shape

Every agent task should fit one of these shapes:

| Shape | Output |
|-------|--------|
| Design | Wiki / ADR only, no production code |
| Interface | Headers, light wiring, tests or mock validation |
| Isolated implementation | One contained module plus focused tests |
| Runtime wiring | Existing implementation connected to MNN runtime |
| Benchmark / CI | Test or benchmark configuration only |
| Review / cleanup | Findings, small fixes, or docs cleanup |

If the task spans more than two shapes, split it unless the user explicitly
requests a combined patch.

## Required Scope Statement

Before implementation, state:

```text
Scope:
- ...

Non-scope:
- ...

Expected files/modules:
- ...

Validation:
- ...

Wiki state to update:
- ...
```

## Split Heuristics

Split the task when it combines:

- New scheduler policy and backend memory movement.
- Disk paging and GPU buffer residency.
- Runtime LLM hooks and benchmark methodology.
- Public API changes and internal experimental implementation.
- Converter/export changes and inference runtime changes.

For MNN research baselines, prefer this order:

1. Wiki design and assumptions.
2. Trace/config parsing.
3. Mock scheduler state and policy tests.
4. Runtime hook with no backend-specific movement.
5. Backend-specific movement.
6. Benchmarks and CI.

## Stop Conditions

Stop and ask for user alignment when:

- The implementation requires changing a public API.
- The chosen hook point changes model execution semantics.
- A test requires unavailable models/devices.
- Current source contradicts the wiki design.
