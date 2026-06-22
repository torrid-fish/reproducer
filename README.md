# reproducer — local, git-native experiment runner (`rx`)

A from-scratch, **local-first** take on the OpenResearch (`orx`) workflow. It
keeps the parts of `orx` that make fast reproductions efficient — the git
experiment tree, the fixed-run-command contract, evidence-first runs, and the
stacked-bushes research loop — but runs everything **on your own machine** and
logs metrics as **TensorBoard event files** instead of to a cloud service.

No cloud backend, no Weights & Biases, no required third-party packages: the core
is pure Python stdlib + git. `tensorboard` is optional (only for charting).

## Why this works locally
`orx`'s code layer is *already* just plain git — every experiment is a branch and
the diff is the hypothesis. Only its cloud compute and its DuckDB "evidence" store
are proprietary, and both have clean local equivalents:

| orx | reproducer |
|---|---|
| experiment = `orx/<slug>` branch | experiment = `exp/<slug>` branch (`rx new`) |
| fixed run command on every node | `run_command` in `.rx/config.json` (`rx cmd`) |
| run = cloud-provisioned execution | run = local subprocess in an isolated git worktree (`rx run`) |
| fresh container per run (clean env) | fresh worktree + `uv sync --frozen` per run (`--uv`) |
| `.openresearch/artifacts/` → cloud | `$RX_ARTIFACTS_DIR` → `.rx/runs/<id>/artifacts/` |
| W&B metrics | TensorBoard event files in `$RX_TB_DIR` |
| DuckDB evidence DB | in-memory SQLite over `.rx/` metadata (`rx query`) |
| `orx skill` manual | `SKILL.md` |

## Layout
```
reproducer/
  rx              # the CLI (executable; python3 stdlib only)
  rx_tb.py        # zero-dependency TensorBoard scalar writer + reader
  SKILL.md        # the methodology (cardinal rules + reproduction loop)
  examples/quadratic/   # a self-contained demo experiment
```

## Install
```sh
chmod +x reproducer/rx
ln -s "$PWD/reproducer/rx" ~/.local/bin/rx      # or add reproducer/ to PATH
```
To use the skill in Claude Code, copy/symlink this folder into your skills dir:
```sh
ln -s "$PWD/reproducer" ~/.claude/skills/reproducer
```

## 60-second tour (the included demo)
```sh
mkdir demo && cp reproducer/examples/quadratic/* demo/ && cd demo
git init -q && git add -A && git commit -qm "baseline: quadratic seed"

rx init --cmd "bash run.sh"     # record the fixed run command
rx run                          # baseline control run

rx new "LR 0.5" --parent main --desc "lr=0.5 in config.json"
git checkout exp/lr-0-5 && sed -i 's/"lr": 0.1/"lr": 0.5/' config.json
git commit -am "lr=0.5"
rx run lr-0-5

rx tree
rx metrics lr-0-5
rx query "select branch, last from metrics where tag='loss' order by last"
tensorboard --logdir .rx/runs   # chart all runs together
```

## Environments (`uv`) — each node gets its own
`rx init --uv` makes every run build its environment from **its own committed
`pyproject.toml` + `uv.lock`**, inside the isolated worktree, via `uv sync
--frozen` — then activates that venv for the run command. So a branch that
changes dependencies runs against the matching env, and a stale shared `.venv`
can never leak across nodes. Your interactive checkout and its `.venv` are never
touched (runs live in `.rx/worktrees/<id>`, removed after each run). Commit
`uv.lock` on every branch; each run records `requirements.lock.txt` (`uv pip
freeze`) + the python version and lock hash as provenance. Verified end-to-end: two branches
pinning different `six` versions each ran against their own pinned version.

## Logging metrics from your experiment code
`rx` sets `RX_TB_DIR`, `RX_ARTIFACTS_DIR`, `RX_RUN_DIR` and puts `rx_tb` on
`PYTHONPATH`. Either use the bundled zero-dependency writer:
```python
import os, rx_tb
w = rx_tb.SummaryWriter(os.environ["RX_TB_DIR"])
w.add_scalar("loss", loss, step)
w.close()
```
…or point torch/TF's own `SummaryWriter` at `os.environ["RX_TB_DIR"]` — the
on-disk format is identical (verified against the real TensorBoard reader and the
standard CRC32C test vector). Write an `EVAL.md` (and any breakdowns/rollouts) to
`os.environ["RX_ARTIFACTS_DIR"]` to read back with `rx eval` / `rx artifact`.

## What's intentionally omitted vs orx
- **Cloud compute / provisioning** — runs are local only.
- **Literature search (`orx lit`/`paper`)** — use the `deep-research` skill or a
  browser; not part of the local loop.
- **Report upload** — write a local `report.md`; there's no board to publish to.
- Metrics are **TensorBoard**, not W&B (by design).
