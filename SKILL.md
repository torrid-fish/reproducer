---
name: rx
description: Drive fast, local ML reproductions with the `rx` CLI — a git-native experiment tree where every node is a branch, runs execute on this machine, and metrics are tracked in Weights & Biases (mirrored locally so rx works offline). Use whenever the user wants to reproduce a paper/result locally, run a structured sweep of experiments, or iterate toward a goal under a compute budget without cloud compute.
---

# rx

`rx` drives local ML research the way OpenResearch drives cloud research, minus
the cloud **compute**. Experiments are **git branches**, runs execute as **local
subprocesses** (or SLURM jobs), and metrics are logged to **Weights & Biases** —
rx wires every run into the right project/group/tags automatically, so charts and
cross-run comparison live in the wandb UI. Scalars are also **mirrored locally**
under `.rx/runs/<id>/wandb/` so `rx metrics` / `rx query` work without a network
round-trip. All rx state lives in `.rx/` at the repo root (git-ignored). Run
`rx <command> -h` for exact flags.

## Cardinal rules — these keep results comparable

1. **Never edit the baseline.** The baseline branch is the control every variant
   is measured against. To try an idea, branch a **child** and edit the child.
   Editing the baseline moves the goalposts and invalidates every comparison.
   (Sole exception: *seeding* an empty baseline with starting code before any
   run exists.)
2. **The run command and the env-build mechanism are a fixed contract —
   identical on every node.** Set the run command once with `rx init --cmd` /
   `rx cmd --set`, then leave it alone. Do **not** give nodes different commands,
   and do **not** vary behavior through ad-hoc env vars (`LR=0.5 python …`). The
   only thing that may differ between nodes is the **committed code/config** on
   the branch. Dependencies count as committed config: `pyproject.toml` /
   `uv.lock` may legitimately differ between nodes, because every node builds its
   env the **same deterministic way** (`uv sync --frozen` from its own lock) — see
   "Environments" below.
3. **Vary code, not knobs-in-the-command.** Put hyperparameters in committed
   config/code files and branch a child per variant — never sweep them by
   editing the run command. Every node runs the *same* command over *different
   code*, so their metrics and `EVAL.md`s stay comparable.
4. **Grow the tree downward, not sideways.** Fan a small set of co-equal options
   *within* a round, then **descend onto that round's winner** for the next
   round. A baseline with a long row of direct children and no grandchildren is
   the failure mode.

## The reproduction workflow

### 0a. Fetch the paper first — `paper/` is the source of truth for settings
Before seeding or forming a single hypothesis, pull the paper onto disk so its
exact settings are something you *read*, not something you remember:
```sh
rx paper 2310.06825                 # an arXiv id, or any arxiv.org URL
#   -> paper/2310.06825/source/        the LaTeX source (.tex hyperparameter tables)
#      paper/2310.06825/manifest.json  arxiv id, title, abs url, sha, file list
```
Each paper gets its **own subfolder under `paper/`**, named by its arXiv id (so a
repro that leans on several papers keeps them side by side). `rx paper` downloads
the **arXiv LaTeX source** — text, ideal for `grep` — into the git-ignored
`paper/` folder. It handles **arXiv only**; to *find* the right paper, or to get
a non-arXiv one, **combine your search skill (`deep-research`/web) with
`rx paper`**: search to locate the arXiv id, then `rx paper <id>` fetches it. For
a PDF-only or non-arXiv paper, drop a readable copy into `paper/<paper-name>/` by
hand (use a short kebab-case name as the folder).

**The rule — read settings from `paper/`, never from memory.** Whenever you need
a hyperparameter, architecture detail, dataset, or eval protocol — LR, batch
size, #layers, warmup, optimizer, schedule, metric definition, anything — grep
it out of the paper's `source/` (e.g. `grep -rin warmup paper/*/source`) and
trace where you found it in the node's `--desc`. A value typed from memory is a
*different experiment*; reading from `paper/` is what keeps the reproduction
faithful. `paper/` is git-ignored (local reference), so just re-run `rx paper` in
a fresh checkout when you need it again.

### 0b. Seed the baseline from real code — don't reimplement
For a paper or known method, **start from the authors' (or a strong community)
repo**, not code typed from memory — it is faster, more faithful, and a far
better control. The paper now in `paper/` usually links the official code in its
intro/repro section. `git clone` it, make it the initial commit on the baseline
branch, then set the run command. Only seed by hand if a genuine search turns up
no usable implementation.

### 1. Initialize
```sh
cd <the-repo>            # a git repo whose baseline branch holds the seed code
wandb login                            # once per machine (or set WANDB_API_KEY; or use --wandb-mode offline)
rx init --uv --cmd "python train.py"   # --uv: build each run's env from its committed lockfile
#   wandb project defaults to the repo name; override with --wandb-project / --wandb-entity,
#   or `rx init --wandb-mode offline` to log locally only and `wandb sync` later.
rx run                                 # run the baseline first → a control EVAL.md + metrics
```
**Tracking setup.** rx owns the wandb experiment-management layout so runs stay
comparable: one **project** per study (the repo), each run **named** by its
run_id, **grouped** with its round's siblings, **tagged** by slug/round/launcher,
and carrying a **config** block (branch, parent, commit, command). It's all wired
through `WANDB_*` env vars. `rx init` also **vendors `rx_wandb.py` into the repo
root** — the canonical logging interface; commit it on the baseline so every
branch can `import rx_wandb` (see step 5). Add `wandb` to each branch's deps so
runs can import it (`uv add wandb` with `--uv`):
```sh
git add rx_wandb.py && git commit -m "vendor rx_wandb logger"
```

### Environments — per-node, never a stale shared `.venv`
With `--uv`, each run is built and executed in its **own isolated git worktree**,
and the env is materialized there with `uv sync --frozen` from **that node's
committed `pyproject.toml` + `uv.lock`** — then that venv is activated for the run
command. Consequences:

- A node that changes dependencies gets the matching env automatically; a stale
  `.venv` from another node **cannot** leak in (the worktree has no `.venv` until
  `uv sync` builds one, and it's torn down after the run).
- Your own working tree and interactive `.venv` are never touched — runs happen
  in `.rx/worktrees/<id>`, not your checkout.
- Re-syncs are cheap: uv hardlinks from its global cache, so per-run venvs cost
  little beyond the first install.
- **Commit `uv.lock` on every branch.** `--frozen` installs the lock exactly; if a
  branch has no lock, `rx` warns that the env is unpinned and resolves freshly.
- Provenance is recorded: each run stores `requirements.lock.txt` (`uv pip
  freeze`) as an artifact, plus the python version and `uv.lock` hash in its
  metadata.

Without `--uv`, runs use the ambient interpreter (`PATH`), and keeping envs
correct is on you — prefer `--uv` for any project with real dependencies.

### Launchers — local subprocess (default) or SLURM job
A **launcher** decides *where* a run executes. It is chosen once at `rx init`
and is orthogonal to everything else (the tree, the run command, EVAL/metrics
all work identically across launchers).

- **`--launcher local`** (default) — a run is a subprocess `rx` owns on this
  machine, in an isolated worktree. `rx run` (foreground) streams its output;
  `--detach` backgrounds it.
- **`--launcher slurm`** — a run is a **SLURM job the scheduler owns**. `rx run`
  does `sbatch` and stores the **job id** as the durable run handle; run state is
  derived from `sacct`/`squeue`, *not* from a local process. So there is **no
  babysitter process**: a run survives a dropped login session, and `rx wait`
  polls the queue once for every in-flight job. Terminal states are mapped
  richly — `COMPLETED`→`done`, and `TIMEOUT`/`OUT_OF_MEMORY`/`FAILED`/`CANCELLED`
  each surface their reason in `rx runs` / `rx status` (that distinction drives
  the next hypothesis).

#### SLURM setup (one-time)
```sh
rx init --launcher slurm --cmd "python train.py"   # scaffolds slurm/job.sbatch
#   …edit the #SBATCH resource block in slurm/job.sbatch…
git add slurm/job.sbatch && git commit -m "slurm: resources"   # COMMIT it
```
`slurm/job.sbatch` is a **committed** template with two user-owned zones:
1. the **`#SBATCH` resource block** — partition / gres / time / mem. Because it
   is committed per-branch, *changing resources is a first-class hypothesis*
   (cardinal rule 2): "bump to 64 GPUs + grad-checkpointing" is a real branch
   diff a child can carry.
2. an optional **env-setup** section (between the `# rx:env-setup` markers) for
   `module load` / `conda` / `source` lines that run on the compute node.

`rx` owns the rest, injected at `rx run` time: `--output`/`--error`/`--job-name`
(log path points into the run dir), the rx contract (`RX_RUN_DIR` /
`RX_ARTIFACTS_DIR`) plus the `WANDB_*` env that wires this run into wandb, the
`cd` into the run's worktree, the `--uv` env build, and the run command.
`rx_wandb` is staged into the (shared) run dir and put on `PYTHONPATH`, so
`import rx_wandb` works on the compute node exactly as it does locally.

#### SLURM requirements & gotchas
- **The repo must be on a filesystem the compute nodes can see** (a shared/parallel
  FS, not `/tmp` or node-local scratch). The generated script preflights this and
  fails with a clear *"shared-FS check FAILED on `<node>`"* message (exit 78)
  instead of an opaque signal. `rx run` also warns at submit time if `.rx/`
  resolves to an obviously node-local path.
- `rx run` **submits and returns**; without `--detach` it then polls the queue
  until the job is terminal and prints the result (Ctrl-C just stops watching —
  the job keeps running and `rx wait` / `rx runs` reconcile it later).
- Drive the per-completion loop exactly as for local runs (`rx wait` → `rx runs`
  → act): on SLURM, "slots" are jobs you queue, and the scheduler — not `rx` —
  decides when they run, so you can queue more than there are free GPUs.

#### Multi-GPU (FSDP / DDP) — it's just a bigger resource block
Distributed training is **not** a special launcher; it's the ordinary contract
with more GPUs and a distributed entrypoint. Do **not** drop to raw `sbatch` for
it — that breaks tracking (metrics/eval never land on the node). Instead:
1. Bump the committed resource block: `#SBATCH --gres=gpu:8` (a real branch diff,
   cardinal rule 2).
2. Set the **fixed run command** to a distributed launcher — still one command,
   identical on every node: `rx cmd --set "torchrun --nproc_per_node=8 train.py"`
   or `"accelerate launch --num_processes 8 ... train.py"`.
3. Log normally. `rx_wandb` logs from **global rank 0 only** by default, so
   calling `rx_wandb.init/log/finish` unconditionally on every rank is correct —
   the local mirror and `n` never get N-fold duplicated. Guard your own
   once-per-run side effects (writing `EVAL.md`, saving the final checkpoint) with
   `if rx_wandb.is_main_process():`. (Opt every rank back in with
   `RX_WANDB_ALL_RANKS=1` only if you really want per-rank logs.)

Single-node multi-GPU works as-is (the launcher runs on the allocation's node and
all its GPUs are visible). For **multi-node**, wrap the command in `srun` yourself
and have `torchrun` read SLURM's rendezvous env.

#### Resumable runs — training that outlives one time window
When a full run needs **more wall-clock than one partition window** (e.g. a 5 h
cap but ~13 h of training), `rx init --launcher slurm --resumable` makes each node
a **self-resubmitting job chain that is still ONE rx node and ONE wandb run**:

- each link trains for a budget, checkpoints, and the scheduler starts the next
  link (`--dependency=afterany`) — rx injects all that scaffolding; you never
  hand-write a chain script;
- all links **share one `WANDB_RUN_ID`** (`WANDB_RESUME=allow`), so metrics and
  the final `eval/*` land on a single run, and the worktree (your checkpoint dir)
  **persists across links**;
- the chain stops when the run is **logically done**, which only your code knows.

The run command's contract under `--resumable` (read both via `rx_wandb`):
```python
budget = rx_wandb.run_budget_sec()   # seconds before this link is killed; None if not resumable
# ... train, checkpointing periodically; save + exit cleanly before `budget` elapses ...
if training_is_truly_complete:       # reached total steps/epochs — NOT a budget exit
    rx_wandb.mark_done()             # writes $RX_DONE_MARKER; the chain stops resubmitting
rx_wandb.finish()                    # or finish(done=True) as sugar for mark_done()+finish()
```
A crash leaves no marker, so the chain **safely continues** (resumes from the last
checkpoint). The per-link budget = the committed `#SBATCH --time` minus a margin.
Fold eval into the same command so it scores on the final link and logs to the
same run: `"<train…> ; [ -f \"$RX_DONE_MARKER\" ] && python eval.py"`. Stop a
chain (every link, including the queued successor) with **`rx cancel <ref>`** — a
plain `scancel` of one link would just be picked up by its `afterany` successor.

Two things to know about the safety net:
- rx caps a **crash-loop**: it tells a real (checkpointing) link from one that
  crashes on startup by whether the link **logged new scalars** — so `rx_wandb.log`
  at least once per link (you already log per step). After **3 consecutive links
  with no logged progress** the chain gives up (`failed`) instead of resubmitting
  forever.
- Resumability covers **running** links. If the *first* link dies during startup
  (preflight / `uv sync` / preemption before it queues its successor), the chain
  ends rather than retrying — that startup failure is usually a real config/env
  bug to fix, not something to loop on.

### 2. Carve out a minimal reproduction (on a child, never the baseline)
A faithful full repro is the control; a *minimal* one is what you iterate on.
Branch a child and **shrink to the smallest config that still shows the paper's
claim** — fewer steps, smaller model/data, shorter schedule — by editing config
on the child. Keep the full baseline untouched as the reference. Pick the
smallest setup whose headline metric still moves in the claimed direction; note
what you cut in the child's `--desc`. The full config you shrink *from* — and the
target numbers you check against — come from `paper/`, not memory.

### 3. Form one round of hypotheses
The co-equal options of a **single** decision (which LR? which schedule?), each a
concrete, committed change. Don't mix decisions from different rounds into one
batch — that produces a flat fan.

### 4. Create the round as a bush, edit each child's code
All of this round's options are **siblings under one parent**: the baseline for
the *first* round, the **previous round's winner** for every round after.
```sh
rx new "LR 0.5" --parent <winner> --desc "Set lr=0.5 in config.json; nothing else."
rx new "LR 0.9" --parent <winner> --desc "Set lr=0.9 in config.json; nothing else."

git checkout exp/lr-0-5      # realize the hypothesis: edit ONLY the files it touches
#   …edit config…
git commit -am "lr=0.5"      # commit on the branch — rx runs the committed tree
```
Leave the run command alone (rule 2). `rx run` refuses a branch with no diff over
its parent (the "forgot to commit" guard); pass `--force` to run it deliberately.

### 5. Make runs emit evidence
While editing a node, have the code write inspectable evidence — not just a log:
- **scalars** via `rx_wandb` — the canonical logging interface, vendored into
  the repo by `rx init` and already wired through the env:
  ```python
  import rx_wandb                                   # the vendored project file
  rx_wandb.init(config={"lr": lr})                  # → wandb.init(), auto-configured
  rx_wandb.log({"loss": loss, "acc": acc}, step=s)  # → wandb.log() + local mirror
  rx_wandb.finish()
  ```
  `rx_wandb` is a **complete front door to wandb**: `init`/`log`/`finish` add the
  local mirror, and every other attribute forwards to `wandb` — so
  `rx_wandb.Image(...)`, `rx_wandb.define_metric(...)`, `rx_wandb.log_artifact(...)`,
  `rx_wandb.watch(model)`, `rx_wandb.run`, `rx_wandb.config`, … all work; you
  never need a separate `import wandb`. The local mirror
  (`.rx/runs/<id>/wandb/rx_scalars.jsonl`) is what makes `rx metrics` / `rx query`
  work offline; full history/charts live in the wandb UI.
  rx already records `branch`, `parent`, `commit`, `command`, `run_id`, and `slug`
  in the run config, so **don't pass those keys again** in your own `config=` — they'd
  shadow rx's. The experiment's description (`rx new --desc` / `rx desc`) is carried
  into wandb's native run **Notes** field automatically, so you rarely set a note by
  hand; to override it from code, pass `rx_wandb.init(notes="...")`.
- **artifacts** (an `EVAL.md`, per-sample breakdowns, rollouts, CSVs) written to
  `$RX_ARTIFACTS_DIR`. They're archived per-run and read back with `rx eval` /
  `rx artifact`. `import rx_wandb` resolves to the vendored repo copy (rx also
  keeps the install copy on `PYTHONPATH` as a fallback).

### 6. Launch and drive a per-completion loop
```sh
rx run lr-0-5 --detach        # background; repeat per ready child up to your budget
rx run lr-0-9 --detach
# then loop until drained:
loop:
  rx wait                     # returns on the FIRST completion (or "drained")
  rx runs                     # SOURCE OF TRUTH: re-read all run states, act on each newly-terminal run
  # decide: refill a freed slot, promote a winner, or stop
```
`rx wait` is a sleep-until-change signal, not the source of truth: a run that
finishes between calls is already terminal next time and won't be reprinted —
reconcile against `rx runs` every wake. `drained: no runs in flight` is the exit.
(Omit `--detach` to run one node synchronously in the foreground instead.)

### 7. Analyze each finish, then promote / refill / stop
Read results before deciding — don't infer from status:
```sh
rx eval <run|branch>          # the EVAL.md
rx metrics <run|branch>       # scalar summaries (last/min/max/n), from the local mirror
rx status <branch>            # branch, parent, latest commit + a `git diff parent...commit` recipe
rx query "select branch, last from metrics where tag='loss' order by last"
# chart every run together in the wandb UI: open the run's project, group by
# `group` (the round) or filter by tag/slug — comparison lives there.
```
- **Refill** — mediocre/inconclusive: launch the next queued child.
- **Promote** — clear win: this node becomes the **parent for the next round**,
  so the gain carries forward (this is what grows the tree deeper).
- **Stop** — goal met, or ~3 consecutive regressions.

## Command reference
| Command | What it does |
|---|---|
| `rx init [--cmd "<c>"] [--uv] [--launcher local\|slurm] [--resumable] [--wandb-project <p>] [--wandb-entity <e>] [--wandb-mode online\|offline\|disabled] [--metric <key>] [--baseline <b>]` | Create `.rx/`, record the fixed run command + wandb settings, and vendor `rx_wandb.py` into the repo root (commit it). `--uv` builds each run's env from its committed lockfile; `--launcher slurm` runs each node as a SLURM job and scaffolds `slurm/job.sbatch`; `--resumable` (slurm only) makes each node a self-resubmitting, budget-bounded job chain sharing ONE wandb run — for training that outlives one time window (see Launchers → Resumable runs); `--metric` sets the study-wide headline metric shown per node (see `rx metric`). Git-ignores `.rx/`, `artifacts/`, `.venv/`, `wandb/`. |
| `rx paper <arxiv-id\|url> [--force]` | Download the paper's arXiv LaTeX **source** into git-ignored `paper/<arxiv-id>/source/` (+ `manifest.json`). Read settings/hyperparameters from there, never from memory; combine with your search skill to locate the id / for non-arXiv papers (drop those into `paper/<name>/`). |
| `rx cmd [--set "<c>"]` | View or set the run command. |
| `rx new "<title>" [--parent <slug\|branch>] [--desc "<change>"] [--metric <key>]` | Create child branch `exp/<slug>` off a parent. `--metric` sets the headline metric this node (and its descendants) display in the tree, overriding the inherited/study default. |
| `rx run [<slug\|branch>] [--detach] [--force]` | Checkout + run the committed command locally; capture log, artifacts, wandb metrics (mirrored locally). |
| `rx wait [<branch>] [--timeout <s>]` | Block on one branch's run, or (no arg) the next completion in the project. |
| `rx cancel <ref>` | Cancel a SLURM run. For a `--resumable` chain it stops **every** link (by the shared `rx-<run_id>` job name) including the queued `afterany` successor, then records `cancelled` and tears down the worktree. |
| `rx tree [<ref>] [--focus [<ref>]] [--depth N]` / `rx runs` | Print the experiment tree / the run table. Bare `rx tree` prints the **whole** tree (how you spot the flat-fan failure mode). `<ref>` prints just the subtree rooted at that node; `--focus [<ref>]` shows the ancestor spine + that node's subtree + its round's siblings (default `<ref>` = the current branch) — the everyday "where am I / where next" view once the tree grows large; `--depth N` caps rendered descendant depth. |
| `rx status <ref>` | Branch, parent, latest run + commit, and a local `git diff` recipe. |
| `rx logs <ref> [--head] [--bytes N]` | Read a run's terminal log. |
| `rx eval <ref>` / `rx artifact <ref> [key]` | Read `EVAL.md` / list-or-read artifacts. |
| `rx metrics <ref>` | Scalar metric summaries for a run (from the local wandb mirror). |
| `rx metric [<slug>] [--set <key> \| --clear]` | View/set the **headline metric** — the single number `rx tree`/`rx runs` shows per node. No slug = study-wide default; a slug = override for that experiment, inherited by the round it spawns. `<key>` is an exact metric key, a glob (`eval/*`), or a substring (`avg`); with none set, rx falls back to a summary-ish metric (`…/avg`, `accuracy`, …) instead of blind alphabetical order. |
| `rx desc <slug> [--set <t> \| --stdin]` | View/set an experiment's notes. |
| `rx query "<sql>"` | Read-only SQL over `experiments`, `runs`, `metrics`. |

A `<ref>` is a run_id, a slug, or a branch. Slugs come from `rx tree`; run_ids
from `rx runs`.

## Notes
- **`rx` runs the working tree**, not a remote tip — but commit before running so
  the run's `commit` field and the `git diff parent...commit` recipe are
  meaningful. A dirty tree is recorded as `dirty: true`.
- `.rx/`, `artifacts/`, `.venv/`, `wandb/` and `paper/` are git-ignored, so
  experiment-branch diffs show **only the real code change** — the diff is the
  hypothesis. `paper/` (fetched by `rx paper`) is local reference material, not
  code that affects a run.
- **Each run = one wandb run** in the project, named by run_id, grouped by round,
  tagged by slug/round/launcher, with branch/parent/commit/command in its config.
  Re-running a branch makes a new run_id (and a new wandb run), so history is kept.
- With `--uv`, dependency changes are first-class hypotheses: edit
  `pyproject.toml`, run `uv lock`, and commit `pyproject.toml` + `uv.lock` on the
  child's branch — the run rebuilds the env from that lock.
- `artifacts/` is wiped at the start of each run (per-run scratch); the run's copy
  is preserved under `.rx/runs/<id>/artifacts/`.
