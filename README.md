# rx — local, git-native experiment runner

A from-scratch, **local-first** take on the OpenResearch (`orx`) workflow. It
keeps the parts of `orx` that make fast reproductions efficient — the git
experiment tree, the fixed-run-command contract, evidence-first runs, and the
stacked-bushes research loop — but runs **compute on your own machine** and
tracks metrics in **Weights & Biases** the standard way, with every run wired
into the right project/group/tags automatically.

The rx CLI itself is pure Python stdlib + git (it never imports `wandb`).
Experiment code logs to wandb (a normal dependency on each branch); scalars are
**mirrored locally** under `.rx/runs/<id>/wandb/`, so `rx metrics` / `rx query`
work offline while charts and cross-run comparison live in the wandb UI.

## Why this works locally
`orx`'s code layer is *already* just plain git — every experiment is a branch and
the diff is the hypothesis. Only its cloud **compute** is proprietary; its
experiment tracking (W&B) and evidence store have clean local-friendly
equivalents:

| orx | rx |
|---|---|
| experiment = `orx/<slug>` branch | experiment = `exp/<slug>` branch (`rx new`) |
| fixed run command on every node | `run_command` in `.rx/config.json` (`rx cmd`) |
| run = cloud-provisioned execution | run = local subprocess **or** a SLURM job, by launcher (`rx run`) |
| fresh container per run (clean env) | fresh worktree + `uv sync --frozen` per run (`--uv`) |
| `.openresearch/artifacts/` → cloud | `$RX_ARTIFACTS_DIR` → `.rx/runs/<id>/artifacts/` |
| W&B metrics | **W&B metrics** (rx wires project/group/tags/config) + a local scalar mirror |
| DuckDB evidence DB | in-memory SQLite over `.rx/` metadata (`rx query`) |
| `orx skill` manual | `SKILL.md` |

## Layout
```
rx/
  rx              # the CLI (executable; python3 stdlib only — never imports wandb)
  rx_wandb.py     # the rx↔wandb bridge: idiomatic wandb logging + stdlib read-back
  SKILL.md        # the methodology (cardinal rules + reproduction loop)
  examples/quadratic/   # a self-contained demo experiment
```

## Install
```sh
chmod +x rx/rx
ln -s "$PWD/rx/rx" ~/.local/bin/rx      # or add rx/ to PATH
```
To use the skill in Claude Code, copy/symlink this folder into your skills dir:
```sh
ln -s "$PWD/rx" ~/.claude/skills/rx
```

## 60-second tour (the included demo)
```sh
pip install wandb               # the demo's train.py logs to wandb
mkdir demo && cp rx/examples/quadratic/* demo/ && cd demo
git init -q && git add -A && git commit -qm "baseline: quadratic seed"

rx init --cmd "bash run.sh" --wandb-mode offline   # offline = log locally, no login needed
git add rx_wandb.py && git commit -qm "vendor rx_wandb logger"   # rx init wrote it into the repo
rx run                          # baseline control run

rx new "LR 0.5" --parent main --desc "lr=0.5 in config.json"
git checkout exp/lr-0-5 && sed -i 's/"lr": 0.1/"lr": 0.5/' config.json
git commit -am "lr=0.5"
rx run lr-0-5

rx tree
rx metrics lr-0-5
rx query "select branch, last from metrics where tag='loss' order by last"
# drop `--wandb-mode offline` (after `wandb login`) to chart/compare runs in the wandb UI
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

## Launchers — local (default) or SLURM
A **launcher** decides *where* a run executes; pick it once at `rx init`. The
experiment tree, the fixed-run-command contract, and the EVAL/metrics round-trip
are identical across launchers.

- **`--launcher local`** (default): a run is a subprocess `rx` owns, in an
  isolated worktree on this machine.
- **`--launcher slurm`**: a run is a **SLURM job the scheduler owns**. `rx run`
  does `sbatch --parsable` and stores the **job id** as the durable run handle;
  state comes from `sacct`/`squeue`, not a babysitter process — so a run survives
  a dropped login session, and `rx wait` polls the queue once for every in-flight
  job. Terminal states map richly: `COMPLETED`→`done`, while
  `TIMEOUT`/`OUT_OF_MEMORY`/`FAILED`/`CANCELLED` each surface their reason in
  `rx runs` and `rx status`.

```sh
rx init --launcher slurm --cmd "python train.py"   # scaffolds slurm/job.sbatch
#   …edit the #SBATCH resource block (partition/gres/time/mem)…
git add slurm/job.sbatch && git commit -m "slurm: resources"
rx run --detach            # → `sbatch`; tracks the job id
rx wait && rx runs         # reconcile against the scheduler
```
The committed `slurm/job.sbatch` has two user-owned zones — the **`#SBATCH`
resource block** (changing it per branch is a first-class hypothesis) and an
optional **env-setup** section (`module load` / `conda`, between the
`# rx:env-setup` markers). `rx` injects the rest at submit time: the log path,
the rx contract plus the `WANDB_*` env (so `import rx_wandb` works and the run
lands in the right wandb project — `rx_wandb` is staged into the shared run dir),
the worktree `cd`, the `--uv` env build, and the run command. **The repo must
live on a filesystem the compute nodes can see**; the
generated script preflights this and fails with a clear message (not an opaque
signal) if it can't. See `examples/quadratic/slurm/job.sbatch` for a reference
template and `SKILL.md` for the full workflow.

## Fetching the paper (`rx paper`) — settings come from disk, not memory
`rx paper <arxiv-id|url>` downloads a paper's **arXiv LaTeX source** into a
git-ignored `paper/` folder, so the exact hyperparameters, architecture, and
eval protocol are text you can `grep` rather than facts you half-remember.
```sh
rx paper 1706.03762                       # an id, or any arxiv.org URL
#   -> paper/1706.03762/source/        the .tex (tables/config live here)
#      paper/1706.03762/manifest.json  arxiv id, title, abs url, sha256, file list
grep -rinE "learning rate|warmup|dropout|optimizer" paper/*/source/*.tex
```
Each paper lands in its **own `paper/<arxiv-id>/` subfolder**, so a repro that
draws on several papers keeps them side by side. It's source-only and arXiv-only
by design: the LaTeX is the most faithful record of the numbers, and *finding*
the paper is the job of your search skill — **combine `deep-research`/the web
with `rx paper`** (search to get the arXiv id, then fetch). PDF-only or non-arXiv
papers: drop a readable copy into `paper/<paper-name>/` by hand. `paper/` is local
reference (git-ignored), so re-run `rx paper` in a fresh checkout when you need
it. The governing rule, encoded in `SKILL.md`: **read any setting out of
`paper/`; never reconstruct it from memory** — a config typed from memory is a
different experiment.

## Logging metrics from your experiment code
`rx init` vendors **`rx_wandb.py`** into the repo root — the canonical logging
interface — and wires the whole wandb experiment-management setup through the
environment (`WANDB_PROJECT`/`WANDB_NAME`/`WANDB_RUN_GROUP`/`WANDB_TAGS`/`WANDB_DIR`/…).
Commit `rx_wandb.py` so every branch can import it; then:
```python
import rx_wandb
rx_wandb.init(config={"lr": lr})                 # → wandb.init(), auto-configured
rx_wandb.log({"loss": loss, "acc": acc}, step=s) # → wandb.log() + local mirror
rx_wandb.finish()
```
`rx_wandb` is a **complete front door to wandb**: `init`/`log`/`finish` add a
local scalar mirror (`.rx/runs/<id>/wandb/rx_scalars.jsonl`, so `rx metrics` /
`rx query` work offline), and every other attribute forwards to `wandb` — so
`rx_wandb.Image(...)`, `rx_wandb.define_metric(...)`, `rx_wandb.log_artifact(...)`,
`rx_wandb.watch(model)`, `rx_wandb.run`, `rx_wandb.config`, … all work without a
separate `import wandb`. (Plain `import wandb` still works — the same env wires it
up — but only the wrapper writes the mirror; rx then falls back to wandb's own
`wandb-summary.json` for last-value summaries.) Full history/charts live in the
wandb UI. Write an `EVAL.md` (and any breakdowns/rollouts) to
`os.environ["RX_ARTIFACTS_DIR"]` to read back with `rx eval` / `rx artifact`.

## What's intentionally omitted vs orx
- **Cloud compute / provisioning** — runs are local or on your own SLURM cluster;
  there's no managed cloud backend.
- **Literature *search*** — finding the right paper isn't built in; **combine
  your search skill (`deep-research`/browser) with `rx paper`**: search to locate
  the arXiv id, then `rx paper <id>` fetches its LaTeX **source** into the
  git-ignored `paper/` folder so settings are read from disk, not memory (arXiv
  only — drop non-arXiv papers into `paper/` by hand). See below.
- **Report upload** — write a local `report.md`; there's no board to publish to.
- Experiment **tracking is W&B** (like orx); only the *compute* is local. Use
  `--wandb-mode offline` (then `wandb sync`) if you want to stay fully local.
