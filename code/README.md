# hpc-agent

A long-horizon HPC agent and **HPC-LH-Bench**, a benchmark for evaluating LLM
agents that manage scientific-computing job lifecycles on a real SLURM cluster —
where the horizon is measured in wall-clock hours-to-days and asynchrony is
imposed by an external batch queue, not by the agent's own design.

This repository is the **code companion** to the paper: the benchmark tasks, the
scoring/evaluation engine, the baseline runners, the orchestration driver, and
the microbenchmark harnesses.

## License

- **Code** — [PolyForm Noncommercial 1.0.0](LICENSE). Free for noncommercial use,
  including academic and other research use.
- **Benchmark tasks & data** — Creative Commons Attribution-NonCommercial 4.0
  (CC BY-NC 4.0).
- **Commercial use** requires a separate license. Contact: `cnbjlzq@163.com`.

## What's in this repository

| Path | Contents |
|------|----------|
| `scoring/tasks/` | HPC-LH-Bench task suite (100 base benchmark tasks, 21 fault-injection variants, and one T-CHEM-01-WITH-PYSCF extension task) |
| `scoring/` | 6-signal scoring engine, per-domain evaluators, `validate_yaml`, tests |
| `runners/` | Baseline runners: `naive`, `hard_dispatcher`, `claude_code`, and the `hpc_agent` system client |
| `driver/` | Orchestrator: per-cell launcher, scheduling, checkpointing |
| `experiments/` | Microbenchmark harnesses + the single-source results aggregator (`analyze_paper_numbers.py`) |

### What's **not** in this repository

- **The hpc-agent backend service.** The system baseline talks to a FastAPI
  backend that is maintained as a separate codebase. During the paper it ran as
  **two configured replicas** — *paper-1* (watcher enabled) and *paper-2*
  (watcher disabled, used for the watcher-ablation) — via compose overlays that
  are **not** part of this repo. The base project service is **not** the
  paper-experiment service.
- **The raw run data** (per-run traces, event streams, and LLM logs). These are
  excluded to protect trial-participant privacy and cluster security; the paper's
  reported numbers are summarized under `data/` instead.
- A Next.js frontend and an operator admin-API (not exercised by any baseline).

## Reproducibility contract

| You want to… | You need | Supported here |
|--------------|----------|----------------|
| Evaluate **your own** agent on the benchmark | this repo | ✅ |
| Re-run the **non-system baselines** | this repo + an LLM key | ✅ |
| **Verify the paper's numbers** without re-running | the included `data/` summaries | ✅ |
| Re-run the **hpc-agent system** baseline from scratch | the backend service (not in this repo) | ❌ |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) secrets / endpoints
cp .env.example .env                       # fill in LLM keys + endpoint

# 2) cluster-specific settings (SSH alias, partitions, SIF paths, modules)
cp config.example.toml config.local.toml   # edit for your cluster
```

Nothing about a specific cluster is hard-coded. Everything that varies by
environment lives in `.env` (secrets/endpoints) or `config.local.toml`
(cluster/partitions/containers/modules) — both are gitignored.

### Placeholder reference

**`.env` (from `.env.example`)**

| Variable | Meaning | Example |
|----------|---------|---------|
| `OPENAI_API_KEY` | key for the OpenAI-compatible endpoint | `sk-...` |
| `OPENAI_API_BASE_URL` | OpenAI-compatible base URL | `https://api.openai.com/v1` |
| `PAPER_GPT_MODEL` | model id your endpoint serves | `gpt-4o` |
| `ANTHROPIC_API_KEY` | key for the `claude-code` baseline (optional) | `sk-ant-...` |
| `PAPER_CLAUDE_MODEL` | Anthropic model id | `claude-opus-4-7` |
| `EMBEDDINGS_URL` | embeddings host for skill recall (system baseline only) | `http://localhost:11434` |
| `PAPER_USER_PASSWORD` | optional cluster bootstrap password (else key-based SSH) | _(empty)_ |
| `MASTER_KEY` | backend admin key — only if you run the backend | _(empty)_ |

**`config.local.toml` (from `config.example.toml`)**

| Section | What you set |
|---------|--------------|
| `[cluster.default]` | `sacct_host` (your `~/.ssh/config` alias), `sacct_user`, `sacct_port` |
| `[partition_map]` | maps each abstract role (`cpu_general`, `gpu_high_mem`, …) to your concrete partition names |
| `[container]` | absolute SIF/image path on your cluster for each container alias (`bio`, `pyscf`, …) |
| `[data_reference]` | local paths for pre-staged reference datasets |
| `[module_map]` | maps `<MODULE_*>` tokens to your cluster's module names |
| `[harness]` | rarely-changed harness defaults |

Task YAMLs reference **abstract** partition roles (`expected_partition_type`),
container **aliases**, and `<MODULE_*>` tokens — all resolved to your cluster's
concrete values through `config.local.toml` at scoring time, so you never edit
the task files.

## Quickstart

```bash
# validate the task suite
python -m scoring.scripts.validate_yaml --tasks-dir scoring/tasks

# run the scoring engine's test suite
python -m pytest scoring/tests/ -q
```

For end-to-end reproduction of the paper's §5 evaluation, see
[`REPRODUCE.md`](REPRODUCE.md).
