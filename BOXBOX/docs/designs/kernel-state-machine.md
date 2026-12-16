# Review Debugging with Capture and Replay

## Problem

Debugging review behavior through full task runs is slow and makes comparisons difficult. A validation run can take 90 minutes, and separate runs may reach review with different conversation histories, task progress, and harness revisions.

We need to capture each review entry and replay a selected entry independently. This lets us investigate changes to the review strategy from the same saved starting point, reusing the task work that led to it.

```text
Identify a problem
  -> select the review entry that exposes it
  -> modify the harness prompt, SKILL, or code
  -> replay from that entry
  -> inspect whether the problem was resolved
```

## States

To capture a review's starting point and control where replay stops, we need explicit boundaries before review execution and after its candidate processing completes. Kernel exposes these boundaries through the following states.

Each state identifies a place where the caller can pause between `step()` calls. `REVIEW_READY` allows capture before review, and `REVIEW_DONE` allows replay to stop afterward. `TASK_READY` is the corresponding boundary from which task work can start or resume. Arrows describe the work performed by a step; execution stays at a boundary until the caller advances it.

| State | Meaning | What happens next |
| --- | --- | --- |
| `TASK_READY` | The task thread can execute or continue. | Run task work; handle submissions through the existing Judge flow. |
| `REVIEW_READY` | Review N has been prepared and has not started executing. | Save this entry when debugging is enabled, then execute the review and process its candidate. |
| `REVIEW_DONE` | Review N and its candidate processing have finished, with an outcome recorded. | Stop if requested by replay; otherwise prepare task continuation and enter `TASK_READY`. |
| `DONE` | Agent execution has ended. | No further task or review calls; the host completes final measurement and cleanup. |

```text
                    execute task until boxbox or fault;
                    prepare review N
             +------------------------------------------------+
             |                                                v
      +------------+                                  +--------------+
      | TASK_READY |                                  | REVIEW_READY |
      +------------+                                  +--------------+
             ^                                                |
             |                                                | execute review
             |                                                | and process candidate
             |                                                v
             |                                        +--------------+
             +----------------------------------------| REVIEW_DONE  |
                 continue task until submit/return    +--------------+
```

If task continuation requests another review, the same step returns at `REVIEW_READY` for that new review.

`submit` remains a task tool action. PerfRace measures the candidate and supplies feedback while execution remains in `TASK_READY`. An ordinary task return similarly uses the existing continuation flow. These actions do not need another set of state-like return names.

### Capture point

To replay a review from a prepared starting point, capture after its entry has been prepared and before review execution starts:

```text
Task requests review or faults
  -> prepare review N and complete any required recovery
  -> REVIEW_READY N [capture here]
  -> execute review N
```

The saved entry includes the prepared review number and any fault recovery already performed. Replay starts review N directly, without allocating another review number or recording the triggering fault again.

## Debugging interface

We provide `perfrace debug -c debug.yaml` for two operations:

- **Capture:** Save each review's starting state for later debugging, then continue the original run.
- **Replay:** Restore a selected entry in an independent environment and execute until review finishes or the task run ends.

```text
perfrace debug -c debug.yaml
  +-- capture -> save each review entry -> continue the original run
  `-- replay  -> restore a saved entry -> advance to the selected stopping state
```

### Capture

Capture references an existing run configuration; its tasks, models, budgets, Gateway, resources, and output location come from that file:

```yaml
mode: capture
run_config: exp/config.yaml
```

Capture accepts `mode` and `run_config`. The referenced configuration must select tasks or datasets and time-budgeted candidate agents. A baseline is evaluated alongside the candidates. Each candidate saves every `REVIEW_READY` entry, including reviews triggered by runtime faults. The referenced file remains unchanged.

Captures are written to `<trial>/agent/transitions/<N>/capture`.

### Replay

Replay restores one captured review and advances to the requested stopping state. Model and reasoning settings come from the captured state; replay has its own budget, Gateway session, and output directory:

```yaml
mode: replay
from: <trial>/agent/transitions/0003/capture
until: REVIEW_DONE
task_budget_sec: 600
output_dir: exp/replay-example
api_gateway:
  base_url: http://127.0.0.1:4000/v1
  api_key: ${env:LLM_API_KEY}
```

Replay selects its task from `from`. `until` selects where execution stops:

- **`REVIEW_DONE`:** Finish the selected review and its candidate processing, then stop before task continuation.
- **`DONE`:** Continue task work, submissions, Judge feedback, and subsequent reviews through final delivery and measurement.

`task_budget_sec` sets the execution time budget, excluding restoration and setup. For a 90-minute continuation, set `until: DONE` and `task_budget_sec: 5400`. `DONE` uses Trial's budget policy and requires more than 300 seconds. Results are written to `<output_dir>/replay/result.json`.

Set `harness_source` to a local harness source directory to test changes from the
saved entry. Replay copies that source into its restored harness repository,
commits it, and loads the new revision with the saved conversations and state.
Git history and `.runtime` state are retained. The source diff, Git bundle, and
starting revision are recorded with the replay results. Without this option,
replay uses the captured revision. The original capture remains unchanged.

## Debugger integration

We implement capture and replay execution in a [`DebugAgent`](../../perfrace/debug/agent.py) wrapper around the [agent adapter](../../perfrace/installed/terminus_boxbox.py) because both need control between `step()` calls while Trial expects a `run/resume()` interface. The wrapper drives the adapter one step at a time, saving review entries in capture mode or stopping at the requested boundary in replay mode.

```text
Trial.run()
  -> DebugAgent.run/resume()
           -> adapter.step()
           -> capture an entry, continue, or stop
```

[`debug.runner.run()`](../../perfrace/debug/runner.py) prepares the environment and wrapper for Trial. For replay, it restores the saved state, then saves results and cleans up the restored environment after execution.

### Capture

[`DebugAgent.run()`](../../perfrace/debug/agent.py) saves each review entry at `REVIEW_READY`, then continues execution. Each entry is an independent capture:

```text
DebugAgent.run()
  -> reach REVIEW_READY
  -> adapter.snapshot()          Kernel + runtime state
  -> capture_trial(snapshot)
       -> add task / trial configuration
       -> capture()
            +-- state.json       state + configuration
            +-- image + archives environment, logs, evidence
            `-- manifest.json    references to saved data
  -> continue review
```

State export is implemented in [`Kernel.snapshot()`](../../boxbox/terminus_boxbox/kernel/lifecycle.py); `capture_trial()` and `capture()` assemble and persist the entry in [`capture.py`](../../perfrace/debug/capture.py).

### Review replay

Replay uses one execution path, with `execution_state == until` as its stopping condition:

```text
debug.runner.run()
  -> restore independent files and environment
  -> restore agent state and set up its terminal
  -> RestoredTrial.run()
       -> DebugAgent.run/resume() drives adapter.step()
       -> stop continuation when execution_state == until
       -> otherwise continue Trial's submission, Judge, and budget loop
  -> save results and clean up the environment
```

`RestoredTrial` supplies the restored agent, environment, and stopping condition to `CheckpointTrial`. Trial checks that condition before further scheduling; it does not need to know Kernel state names. Continuing through `DONE` retains Trial's final delivery and final Judge measurement. New checkpoints follow the captured checkpoint numbers, and the replay result links to the Trial result.

### Restoring execution state

Replay restores two parts of the saved review entry:

- **Kernel:** `REVIEW_READY`, the pending trap, review number, harness revisions, and fault-review cursor.
- **Runtime:** the task conversation, trajectory cursors, and remaining cooldown. Each review starts a fresh conversation and can consult harness Git history for earlier changes and handoffs.

After the runner restores files and materializes the saved harness revision, the [adapter](../../perfrace/installed/terminus_boxbox.py) restores execution in this order:

```text
adapter.restore(snapshot, source=saved_harness)
  -> Kernel.restore()
       -> load the saved harness and restore runtime state
       -> restore the Kernel entry at REVIEW_READY
adapter.setup(environment)
  -> start a new terminal using the restored runtime
DebugAgent drives adapter.step()
  -> execute the saved review
```

## Saving and restoring an entry

A capture stores the state, files, and evidence needed to replay one review entry:

```text
Saved entry
  +-- Docker image          main container's filesystem
  `-- capture/
        +-- manifest.json   image ID and archive index
        +-- state.json      agent state and task/trial configuration
        +-- mounts/*.tar    mounted files, including logs
        `-- evidence/*.tar  task files and earlier Judge results
```

The storage functions in [`capture.py`](../../perfrace/debug/capture.py) save and restore these artifacts:

```text
capture()
  -> pause container -> save image and archives -> unpause -> mark ready

restore(source, destination)
  -> verify saved artifacts -> unpack into a new directory
  -> return state, image ID, mount paths, and evidence paths to the runner
```

Replay uses the local Docker image and independent file copies. Running processes and shell-local state are not restored.

## Budget and failure behavior

- Capture time is excluded from the task budget and runtime cooldown through `Trial.pause_agent_time()` and `adapter.pause_time()`.
- Snapshot export or recoverable capture failures are recorded, then review continues. Failure to unpause the container stops execution.
