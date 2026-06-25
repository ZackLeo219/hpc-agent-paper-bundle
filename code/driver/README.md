# driver — experiment orchestration

`driver.orchestrate` runs one `(baseline, task, replicate)` cell at a time, with
retry, checkpoint/resume, and optional post-run scoring. The paper's
microbenchmarks (Sections 5.2–5.6) are driven through this package and the
launchers under `experiments/_launchers/`.

## Baselines

| short | paper name | LLM | notes |
|---|---|---|---|
| `hpc-main` | **hpc-agent** | GPT-5.5 (via the fork backend) | the system; full tool/skill/watcher stack |
| `hpc-noW` | **hpc-agent-noW** | GPT-5.5 (via the fork backend) | watcher-ablation arm (watcher disabled) |
| `naive` | naive | GPT-5.5 | generic agent loop, no skills/chain-cap/watcher |
| `claude-code` | claude-code | Claude Opus 4.7 | Anthropic CLI, `--effort max` |
| `hard-dispatcher` | hard-dispatcher | GPT-5.5 | rule-table recovery baseline (B2 only) |

`hpc-main`/`hpc-noW` do not call the LLM directly — they drive the hpc-agent
platform service, whose LLM
configuration lives in that service's own `.env`. The other three are
self-contained runners.

## Quick start

```bash
# dry-run the plan for one baseline
python -m driver.orchestrate --dry-run --baselines hpc-main

# run R1 of two tasks on naive (smoke)
python -m driver.orchestrate \
    --baselines naive \
    --tasks T-BIO-01,T-BIO-06 \
    --replicates 1 \
    --task-concurrency 2
```

## Env vars

| name | required for | example |
|---|---|---|
| `OPENAI_API_KEY` | the GPT-5.5 baselines | `sk-...` |
| `OPENAI_API_BASE_URL` | OpenAI-compatible endpoint | `https://api.openai.com/v1` |
| `ANTHROPIC_API_KEY` | `claude-code` | `sk-ant-...` |
| `PAPER_USER_PASSWORD` | `hpc-main` / `hpc-noW` (fork user) | _(fork password)_ |
| `PAPER_GPT_MODEL` | override GPT model (default `gpt-5.5`) | `gpt-5.5` |
| `PAPER_CLAUDE_MODEL` | override Claude model | `claude-opus-4-7` |

## Checkpoint / resume

Each completed `run_id` is recorded in `<runs-dir>/_driver/done_runs.txt`.
`--checkpoint-resume` (on by default) skips already-recorded
`(baseline, task, replicate)` tuples; `--no-checkpoint-resume` forces a rerun.
Failures are recorded in `<runs-dir>/_driver/failed_runs.txt`.

## Concurrency & retry

- task scheduler: `--task-concurrency` (default 30)
- LLM semaphores: 5 OpenAI / 100 Anthropic
- retry on failure ≤ 3, exponential backoff (60s / 5min / 30min)

## Scoring

When the driver finishes it calls `scoring.eval_all` once to fill the scoring
section of every `score.json` (use `--skip-scoring` to defer).
