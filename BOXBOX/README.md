# BOXBOX

[Paper](https://arxiv.org/abs/2611.09218) · [Project website](https://microsoft.github.io/DKI_LLM/boxbox/)

BOXBOX is a mechanism for agent-triggered harness revision, validation, hot
reloading, and recovery. Different harnesses can implement it in their own
languages and retain their existing Harbor integrations; they do not need a
shared SDK. This repository currently contains the Terminus-based implementation
and PerfRace construction and evaluation tools. Three complete
[example tasks](examples/README.md) are included under `examples/tasks/`.
The full benchmark is versioned separately in **PerfRace-Bench**. Select a task
with `--path`; construction and release tools also use `PERFRACE_INSTANCE_ROOT`.

## Install

Linux, Docker Engine with Compose, Python 3.12–3.13, and `uv` are required.

```bash
git clone https://github.com/microsoft/DKI_LLM.git
cd DKI_LLM/BOXBOX
uv sync
uv run perfrace --help
```

The vendored Harbor framework is installed locally. Pair Verification additionally
requires the Copilot CLI and tmux on the host. Provider gateways and authentication
services are managed externally; this repository does not launch them.

The root Python package installs both `boxbox` and `perfrace` and exposes the
`perfrace` command. There is no separate BOXBOX CLI or container-side service.

## Attribution

BOXBOX and PerfRace build on Harbor and Terminus 2. See
[Harbor attribution and local patches](docs/HARBOR.md) for the pinned upstream
base, license, patch functions, affected files, and regression tests.

## Run

Complete the [run prerequisites](perfrace/run/README.md#preliminary), including
Docker disk-quota support, before evaluation.

Copy `configs/run.example.yaml` to `configs/local.yaml`, choose a model, select
`terminus-frozen` in `job.agents`, and set
`LLM_BASE_URL` and `LLM_API_KEY` for your externally managed endpoint. Then:

```bash
uv run perfrace run -c configs/local.yaml --path /path/to/PerfRace-Bench/<task-id>
uv run perfrace plot runs/<run-name>
uv run perfrace plot runs/<run-a> runs/<run-b> --watch
```

To use a bundled task, replace the external path with
`examples/tasks/pysad--nab-relative-entropy`. The [example guide](examples/README.md)
describes all three tasks, their resource requirements, and their run commands.

For offline spin diagnostics, pass completed trial directories to the standalone
[`tools/spin.py`](tools/spin.py) script:

```bash
python tools/spin.py runs/<run-name>/<trial-name> --output spin.json
```

The new JSON report contains turn labels, continuous segments, timing metrics
and source locations. This analysis does not call a model.

Harness debugging uses `uv run perfrace debug -c debug.yaml`. Capture mode
references an existing run configuration; replay mode restores a saved review
entry. See the [debugging interface](docs/designs/kernel-state-machine.md#debugging-interface).

### Agent integration

Terminus Frozen uses a fixed Terminus harness and a PerfRace adapter:

```text
boxbox/
└── terminus_boxbox/
    ├── terminus/
    │   ├── agent.py    # ordinary model, tools, terminal, and conversation
    │   ├── boxbox.py   # editable review integration
    │   ├── review.py
    │   ├── prompt-templates/
    │   └── validation.py
    ├── kernel/
    └── seed.py
perfrace/
└── installed/
    ├── terminus_frozen.py
    ├── terminus_boxbox.py
    └── patch.py
```

The ordinary runtime is `boxbox.terminus_boxbox.terminus.Terminus`. It owns native tool calls, terminal
recovery, conversation continuation, context summarization, and ordinary
trajectories. Its bundled `terminus/prompt-templates/task.txt` contains the
PerfRace optimization, Git experiment, and Judge/submission instructions.
The runtime code does not import PerfRace or BOXBOX, invoke official evaluation,
or manage a research budget. Its Harbor `run(instruction, environment, context)`
entry point returns `None`. After a successful run,
`context.metadata["completion_tool"]` records the called completion tool's name,
or `None` for an ordinary return. Completion is reported only after the entire
native tool batch has executed and conversation state has been saved. While a
completion tool is configured, text-only responses receive an internal nudge.
With no completion tool, text-only responses return to the caller. Failures
report no completion.

For Frozen H0, select `name: terminus-frozen` in `job.agents`, or use
`import_path: perfrace.installed.terminus_frozen:TerminusFrozenAgent`. Its adapter
implements Harbor's `BaseAgent` directly, imports the installed `Terminus` class,
and creates one runtime during setup. It owns `run`, `resume`, and final delivery,
and maps the runtime's `completion_tool == "submit"` into a PerfRace verification request.
It does not initialize a BOXBOX Kernel, deploy an editable harness Git repository,
load review files, or configure reviewer permissions. Ordinary model and terminal
recovery remains available; unrecoverable errors propagate to the trial.

To request an intermediate evaluation, an adapter must set
`context.metadata["perfrace_verification_requested"]` to the boolean `True`
after a successful explicit submission. Reset the flag before each agent turn
and preserve unrelated metadata. Missing or non-`True` values do not request
evaluation; failed turns do not trigger evaluation even if the flag is set.
The trial reads this shared flag, not harness-specific tool names or return
values. Each adapter translates its own harness's submission mechanism into it.

The editable BOXBOX integration is
`boxbox.terminus_boxbox.terminus.boxbox.TerminusBoxBox`. It extends ordinary
`Terminus` with review behavior rather than duplicating its execution loop.
The complete `terminus/` tree owns runtime code, terminal sessions, review
implementation, prompts, and candidate validation helpers. The fixed `kernel/`
owns validation, activation, retention, and rollback. Reviews return their decision
to the Kernel through `finish` or a text response.

The [harness editing guide](boxbox/terminus_boxbox/terminus/README.md) helps
reviewers locate the agent loop, tools, prompts, review behavior, and continuing
state. It is included in the candidate source copy for review sessions.

Frozen imports only ordinary `Terminus`; neither the parent directory nor the
`terminus` package entry imports the BOXBOX integration or Kernel. BOXBOX loads
`boxbox.py:TerminusBoxBox` explicitly from each candidate's complete source tree.
Relative imports keep its ordinary runtime and review code in that same version.
After successful activation, subsequent reviews use the selected version's
review implementation and prompts; no host patch re-applies initial
policy over candidate edits. Failed activation retains or restores the selected
predecessor.

For BOXBOX, `harness_source` selects an existing harness directory and
`harness_revision` selects a committed version of that directory's Git repository.
The source root must contain the complete `terminus/` package contents, including
`__init__.py`, `agent.py`, and `boxbox.py`; the fixed Kernel is not copied into it.
`boxbox.terminus_boxbox.seed.materialize(source, destination, revision=None, overlay=None)`
copies a directory or exports a Git revision. The optional overlay replaces files
by relative path in the new copy. Neither input is modified, Git history is not
inherited, and existing destinations are not overwritten.

Adapters, runtimes, model calls, and the BOXBOX Kernel run on the host. The task
workspace and persistent tmux shells remain in the container.

For Terminus Frozen, PerfRace supplies `submit` and owns evaluation and continuation:

- A successful submission returns through the adapter to the trial. PerfRace
  evaluates the workspace after the entire tool batch, then resumes the same
  conversation and terminal with verifier feedback.
- Agent-phase failures do not trigger evaluation. PerfRace records the segment
  and resumes with recovery guidance.
- Final delivery exposes neither submission nor review tools. The agent leaves
  the best candidate and finishes with text; the trial then scores the workspace,
  including when the work budget expires before a final response.

Terminus Frozen requires an explicit model and task budget. It uses the installed
harness and its bundled task prompt without copying or dynamically loading source
files. It does not accept `harness_source` or `harness_revision`.

Native tool results retain their original call IDs. Context summarization keeps
tool names, arguments, IDs, and results in a text-only copy for the three-step
summary, questions, and answers handoff. Cancellation makes a best-effort terminal
interrupt, bounded to two seconds, without closing the session or replaying work.

`task_budget_sec` includes target work and intermediate official verification. It must exceed 300 seconds. An in-progress agent turn is
not forcibly interrupted at the final five-minute notice boundary; when it
returns, the remaining time is available for final delivery. An evaluation that
has already started may finish within its own verifier timeout even if it uses
the remaining work budget. Final scoring runs separately. Checkpoint counts do
not limit submissions. When the gateway is enabled, its counters provide the
authoritative usage totals; otherwise agent-reported provider usage is retained.

`--dry-run` resolves configuration without executing a task. `run --patch
<submission-directory>` evaluates existing Git patches through the same official
verifier, without starting a model-backed optimizer.

Performance profiling is opt-in through `performance_profile: {}` and applies to
all Docker trials in that run. Storage quotas require compatible Docker backing
storage (overlay2 on XFS with project quotas); no silent quota downgrade is applied.
Task CPU and memory requirements are unchanged.

Checkpoint trials save [candidate source snapshots](perfrace/run/README.md#candidate-source-snapshots)
to retain independently recoverable code for each evaluated checkpoint, with
separate capture timing that does not consume the work budget.

## Construct tasks

```bash
uv run perfrace discover --help
uv run perfrace discover import-projects repos.txt --output data/projects --token-file /path/to/tokens.json
uv run perfrace --settings configs/local-settings.yaml filter --help
uv run perfrace --settings configs/local-settings.yaml verify-dashboard --candidate-file data/projects/candidates.jsonl
```

Use `configs/settings.example.yaml` as the local settings template. Each stage names
its model explicitly. Discovery and user-provided project lists feed the same Filter
and agent–human Pair Verification pipeline. The dashboard supports interactive
sessions, resumption, acceptance and rejection. Acceptance promotes a task into
the benchmark repository. [Publishing snapshots](perfrace/release/README.md) is
a separate command that stores runtime images and task packages in GHCR.

## Development

```bash
uv run pytest
uv run ruff check boxbox perfrace --select F821,F822,F823
```

Tests should verify behavioral requirements and input/output contracts, not
freeze default prompt wording, internal module paths, or a copy of the current
implementation. Checking that caller-supplied instructions survive configuration
and execution is appropriate. Unit tests and mocks remain useful when they
exercise a meaningful behavior.
