# Reproducing PriorGuard

## Offline evaluation

Run the following command from the repository root with Python 3.12. On Windows, use `python` in place of `python3` if needed.

```sh
python3 -X utf8 experiment/reproduce.py
```

The runner recomputes the evaluation from the frozen tasks and cached model responses, runs 87 independent checks, and compares the regenerated tables with [the reference CSVs](results/paper/). It uses only the Python standard library. It requires no network connection, model weights, GPU or TeX installation. Some experiments use up to six CPU workers.

The reference run has **81 passes, 6 informational entries and 0 failures**. The comparison checks all 19 CSVs at the precision reported in the paper. Only two latency cells in Table 4 vary with the CPU. The Rule latency is measured locally and the Hybrid estimate includes that measurement. The reference files retain the original timings.

## Saving outputs

Use a new directory for each run. This command saves the regenerated CSVs in `replay-output/tables/` and the audit reports in `replay-output/audit.json` and `replay-output/data_audit.md`.

```sh
python3 -X utf8 experiment/reproduce.py --output replay-output
```

For the five PDF figures, install Matplotlib (tested with 3.10.9) and run the following command. The figures appear under `replay-with-figures/figures/`.

```sh
python3 -X utf8 experiment/reproduce.py --figures --output replay-with-figures
```

The runner writes intermediate task records and simulation traces to a temporary directory and removes it after the run. The reference CSVs remain unchanged. With no output options, only the console summary is retained. With `--figures` alone, the PDFs go to `figures/` in the repository root.

## Reference tables

Filenames begin with the table number. Table 1 compares related work and has no computed results. Tables 6 and 14 each use two CSVs because the panels have different columns.

| Tables | Contents |
| --- | --- |
| 2–5 | Permission zones, benchmark composition, intent accuracy and static recommendations |
| 6a, 6b | Learning by task occurrence and simulated review errors |
| 7–10 | Direct fill, model scale, transfer and prior strength |
| 11–13 | Reviewer fatigue, history pollution and posterior unlocks |
| 14a, 14b | Static and online ablations |
| 15–18 | Full prior-strength sweep, tasks with empty requirements, model runtime measurements and intent mapping |

## Inputs and scripts

- `data/benchmark/` and `data/tasks/` contain the synthetic Chinese benchmark and its frozen annotations. Tracks A, B, C, D and M contain 200, 60, 60, 120 and 6 tasks, respectively. The evaluation parses simulated tool calls, file paths, accounts and email addresses as data. It does not execute the recorded commands.
- `data/paper_llm/` contains responses for seven models, retrieval and prompt controls, model metadata and recorded hardware measurements. Online retrieval has 445 responses because the first task has no previous neighbour.
- `src/` contains the solver, intent extraction, operation mapping, benchmark builders and baselines.
- `script/paper_eval*.py` and `script/paper_agentdojo_stream.py` implement the evaluations. `script/paper_audit.py` independently recomputes metrics and checks invariants. Its H1 check looks for placeholders in the numeric fields generated during the run.
- `script/paper_tables.py` generates the CSVs and `script/paper_figs.py` renders the figures. The offline workflow uses existing model caches. Running `script/paper_llm.py` separately can update those caches through a local Ollama server.

## AgentDojo provenance

The external benchmark contains 33 Workspace and 17 Slack tasks from [AgentDojo v1 at the pinned revision](https://github.com/ethz-spylab/agentdojo/tree/089ed468cf3ed0322acc66b0211f26d9d90dbf60/src/agentdojo/default_suites/v1). The same 50 instructions have frozen Chinese translations. See the [AgentDojo MIT licence](data/agentdojo/LICENSE) and [reference data and source hashes](data/agentdojo/reference.json). The optional importer `script/paper_agentdojo_import.py` validates the source hashes when extracting the reference data from a local copy of the pinned suite.
