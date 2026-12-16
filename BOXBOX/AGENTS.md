# BOXBOX

## Design principles

- Favor high cohesion and low coupling: group related responsibilities and make
  interfaces, state ownership, and side effects explicit.
- Test behavioral requirements and input/output contracts rather than freezing
  implementation details. Cover relevant failure and recovery paths.
- Keep documentation close to its subject, with one authoritative home for each
  rule. Separate enduring principles from current implementation and deployment
  details.
- Do not introduce backward-compatibility aliases, old-format readers, or migration
  fallbacks unless explicitly requested. Preserve intentional supported behavior;
  discuss removal of existing compatibility paths before changing their contracts.

## Documentation

- [README.md](README.md): project overview, architecture, setup, and commands.
- READMEs describe enduring user-facing behavior and supported interfaces, not
  development stages, completed work, temporary implementation gaps, or next steps.
  Keep routine development state in conversation or agent memory, not repository
  documents. Do not describe unimplemented functionality as available.
- Code comments explain responsibilities, invariants, and reasons for the current
  behavior, not the chronology of implementation.
- `docs/plan/`: reserved for genuinely long-term plans spanning multiple
  development cycles. Persist a plan here only when the user explicitly requests
  it. Keep short-term task plans, implementation steps, and checklists in chat;
  entering planning mode or receiving an implementation request does not
  authorize creating a plan document.
- `docs/logs/`: development records covering completed changes, decision rationale,
  verification results, and open issues. Create or update these records only when
  the user explicitly requests a written development log; an implementation or
  commit request alone does not authorize one. Report routine progress and
  verification in chat instead. When requested, reference related plans rather
  than duplicating them; keep raw execution logs with run artifacts.
- Before experiment work, read [exp/README.md](exp/README.md) for planning,
  deployment, execution, and result-recording conventions.
- Before changing vendored Harbor, read [docs/HARBOR.md](docs/HARBOR.md) and the
  applicable subtree guidance; keep patch documentation and regression tests
  aligned with changes.

## Collaboration

- Write shared guidance in English; use Chinese for conversation and walkthroughs.
- Deliver one coherent, independently verifiable change at a time, small
  enough for the user to understand in a single walkthrough.
- State its scope, then implement and verify it autonomously. Split work
  that grows beyond that scope.
- Hand off each change and wait for user review before editing the next.
  Overall plan approval does not waive this pause; continuous execution
  requires an explicit user request.
- Before key design decisions, explain alternatives, trade-offs, and a
  recommendation, then wait for user review. This includes architecture,
  public interfaces, evaluation semantics, and significant dependencies.
- Preserve user changes. Commit, push, discard changes, or switch branches only
  when requested.

## Verification

- Run focused local checks without model calls or environment changes
  autonomously. Explain dependency or environment changes before making them;
  follow the experiment document for experiment execution.
- Report changes, checks, results, and remaining uncertainty. Distinguish code
  inspection, mocked tests, and real execution; report blockers explicitly.
- Keep credentials out of source, documentation, and shared output.

## Walkthroughs

After each self-contained development unit, summarize the outcome and validation,
then show a short call-chain map. Walk through one segment at a time using
concrete files and functions, explaining inputs, state changes, outputs, and
failure paths. Pause after each segment for the user's questions or acknowledgement
before continuing.

Use accurate, accessible explanations and `eli5-succinct` when available and
helpful. State the limits of analogies. For documentation-only work, walk through
responsibilities and references instead of a runtime call chain.
