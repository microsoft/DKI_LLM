# Experiments

Existing commands and configuration: [project README](../README.md) and
[run example](../configs/run.example.yaml).

## 1. Prepare and run

- The agent prepares code, configuration, and explicit scripts around the existing
  PerfRace CLI. The user runs deployment and experiments unless explicitly delegated.
- Before running, confirm the deployed code version, dependencies, and configuration.
  Show the actual command, expected output, and where logs will be saved.
- **Run every experiment in a named tmux session, including short runs.**
  Record the session name and provide attach, detach, and stop commands.
  Save logs and exit status to files, not only tmux scrollback.
- Environment changes, paid runs, retries, and larger workloads require user
  agreement. Small offline checks follow the autonomy rules in `AGENTS.md`.

## 2. Name and record

- One research question gets one experiment ID, such as `exp-001-trap-recovery`.
  Check existing records, increment the number, and never reuse it.
- Each execution gets its own run ID under that experiment, including retries.
  Preserve failed runs; never overwrite earlier results.
- Keep experiment notes in `exp/`. Leave output files in the runner's configured
  location (the example uses `runs/`) and reference them from the notes.

Each run's record should answer:

| Question | Record |
| --- | --- |
| Why run it? | Experiment/run IDs, question, comparison, success criteria. |
| What ran? | Code commit and deployed uncommitted changes, benchmark version/tasks, configuration without secrets. |
| How did it run? | Host, working directory, command, tmux session, timestamps with timezone. |
| What happened? | Exit status, log/result paths, findings, failures, and unverified points. |

Keep credentials and bulky artifacts out of Git.

## 3. Model access

When using the Copilot pool with gateway accounting enabled:

```text
Task agent -> PerfRace gateway -> Nginx pool -> Copilot API backend
```

The [gateway](../perfrace/run/README.md#model-gateway) forwards JSON and SSE model
requests and counts usage per trial/session. Nginx forwards requests to the
backend pool; it does not do that accounting. Trial/session keys and upstream
credentials are separate.

Before using or changing a Copilot pool, consult its deployment-specific
operations guide and configuration. Pool services and authentication are managed
externally; keep their operational details with that deployment.
