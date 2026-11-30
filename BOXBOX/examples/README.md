# PerfRace task examples

These three tasks include project source, workload inputs, Docker build recipes,
and verifiers. Run them from a BOXBOX checkout with the existing `perfrace` CLI.

| Task | Optimization target | CPU / memory / disk limit |
| --- | --- | --- |
| [PySAD](tasks/pysad--nab-relative-entropy/instruction.md) | Python streaming anomaly detection on seven NAB time series | 2 CPUs / 8 GiB / 10 GiB |
| [Eucalypt](tasks/eucalypt--config-render-speed/instruction.md) | Rust interpreter rendering Kubernetes configuration | 2 CPUs / 8 GiB / 10 GiB |
| [CCC](tasks/ccc--compile-speed/instruction.md) | Rust C compiler compiling the SQLite 3.46.0 amalgamation | 2 CPUs / 16 GiB / 20 GiB |

The task packages occupy about 39 MiB. Their Docker images and build caches
require additional space. Project source and workload inputs are included as
ordinary Git files. Initial Docker builds download public base images, OS
packages, and language dependencies; Docker reuses its build cache on later runs.

## Run an example

Complete the [installation](../README.md#install) and
[Docker setup](../perfrace/run/README.md#preliminary). Copy
[`configs/run.example.yaml`](../configs/run.example.yaml) to `configs/local.yaml`,
choose a model, and configure `LLM_BASE_URL` and `LLM_API_KEY` for your endpoint.

Check task packages locally:

```bash
uv run perfrace lint examples/tasks/*
```

Following the [experiment conventions](../exp/README.md), start a named tmux
session from the repository root:

```bash
tmux new-session -s perfrace-example -e DOCKER_CONTEXT=perfrace
```

Inside that session, run PySAD with the fixed Terminus harness. This command
makes model calls through the endpoint configured above:

```bash
mkdir -p runs
run_id="example-pysad-$(date -u +%Y%m%dT%H%M%SZ)"
uv run perfrace run -c configs/local.yaml \
  --agent terminus-frozen \
  --path examples/tasks/pysad--nab-relative-entropy \
  --job-name "$run_id" \
  >"runs/$run_id.console.log" 2>&1
run_status=$?
printf '%s\n' "$run_status" >"runs/$run_id.exit-status"
```

Logs and results are stored under `runs/`. Exit status `0` means the command
completed successfully. Detach with `Ctrl-b d`, reattach with
`tmux attach -t perfrace-example`, and stop the foreground run with `Ctrl-C`
inside that session.

Select another task by changing `--path`, or pass `--path examples/tasks` to run
all three. Select `--agent terminus-boxbox` for the BOXBOX harness. Add `--dry-run`
to inspect the resolved configuration without building images or calling a model.

## Task structure and scoring

Each task owns:

- `instruction.md`: the optimization goal, editable scope, and local workload command.
- `task.toml`: the task identity, resource limits, and measurement configuration.
- `environment/`: a Dockerfile and its complete source and workload build context.
- `tests/`: correctness checks, independent inputs, reference results, and timing code.
- `report.md`: source revisions and the evaluation contract.
- `NOTICE`: third-party attribution and license locations.

`perfrace run` reads the task, builds its Dockerfile, and launches the chosen
agent. The verifier invokes `tests/test.sh`, checks correctness, and measures
performance. Correct submissions receive the unmodified baseline's time divided
by the candidate's time; incorrect submissions receive zero reward.

The source revisions and retained benchmark review metadata are recorded in each
task's `report.md`. Third-party sources and inputs retain their accompanying
licenses; see each task's `NOTICE`.
