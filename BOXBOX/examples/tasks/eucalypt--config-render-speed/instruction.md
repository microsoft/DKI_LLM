# Optimize eucalypt configuration rendering

Our deployment workflow uses **eucalypt**, a Rust tool and functional language
for structured data, to expand a service inventory into Kubernetes resources
for multiple environments. Rendering `workload/config.eu` is taking too long.
Please optimize eucalypt so this workflow finishes faster while producing
byte-identical output and preserving the language's general behavior.

The workspace root contains the eucalypt source in `eucalypt/` and the
configuration program and inventory in the read-only `workload/` directory.

## Build and run

Run these commands from the workspace root:

```bash
cargo build --release --manifest-path eucalypt/Cargo.toml
./workload/run.sh
```

The program imports its inventory relative to its own directory, so use
`workload/run.sh` for the complete render.

## Profiling

Adding `-S` to the interpreter invocation in `workload/run.sh` prints VM
metrics and a per-phase timing breakdown to stderr. Release builds include
debug symbols, and `perf`, `samply`, and `flamegraph` are available.

## Requirements

- Edit only files under `eucalypt/`, including its standard library.
- Do not modify anything under `workload/`.
- Preserve byte-identical rendering and parsing, evaluation, and rendering
  semantics for other eucalypt programs.
- Do not add logic that recognizes this program, its path, file name,
  contents, inputs, or output.
- Do not return cached or precomputed output instead of executing the program
  normally.

## Performance goal

Minimize the wall-clock seconds required by `./workload/run.sh`. Lower is
better.
