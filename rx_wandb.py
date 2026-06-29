"""rx_wandb -- the rx <-> Weights & Biases bridge.

Two audiences share this one module, with a clean dependency split:

  * EXPERIMENT CODE logs metrics through THIS module -- the canonical rx logging
    interface. `rx init` vendors rx_wandb.py into the repo, so `import rx_wandb`
    is always available and travels with the branch. rx wires the whole
    experiment-management setup through the environment (project / run name /
    group / tags / config), so inside a run you just:

        import rx_wandb
        rx_wandb.init(config={"lr": lr})          # -> wandb.init(), auto-wired
        rx_wandb.log({"loss": loss}, step=step)   # -> wandb.log() + local mirror
        rx_wandb.finish()

    rx_wandb is a COMPLETE front door to wandb: init/log/finish are wrapped to
    add the local mirror, and every other attribute falls through to wandb (see
    __getattr__ at the bottom) -- so rx_wandb.Image, rx_wandb.define_metric,
    rx_wandb.Artifact, rx_wandb.watch, rx_wandb.run, rx_wandb.config, ... all
    work. You never need a separate `import wandb`. (Plain `import wandb` still
    works too -- rx sets the WANDB_* env wandb reads natively -- but only the
    rx_wandb wrapper writes the local mirror.)

    Under multi-GPU (FSDP/DDP via torchrun/accelerate/srun) the script runs as N
    processes; rx_wandb logs only from global rank 0 by default, so you can call
    init/log/finish unconditionally on every rank without corrupting the mirror.
    Use `rx_wandb.is_main_process()` to guard your own once-per-run side effects.

  * THE rx CLI reads those metrics back with NO dependency on wandb (it runs
    outside the run's venv, stdlib-only): `summarize()` / `read_dir()` parse the
    local mirror, falling back to wandb's own `wandb-summary.json` when a run
    logged with plain `wandb.log` instead of the wrapper. (The CLI only ever
    touches the stdlib-only functions, so it never trips __getattr__ into
    importing wandb.)

The local mirror (`rx_scalars.jsonl`, one JSON record per `log` call) is the
analog of the old TensorBoard event file: it is what makes `rx metrics`,
`rx query` and the tree headline metric work offline. Rich charts and cross-run
comparison live in the wandb UI.
"""

import json
import os
import sys
import time

# The local scalar mirror, written next to wandb's own run files (in RX_WANDB_DIR).
SCALAR_FILE = "rx_scalars.jsonl"


# --- distributed rank awareness --------------------------------------------
#
# Under FSDP / DDP (torchrun, accelerate, srun), the SAME training script runs as
# N processes. If every rank called wandb.log() and wrote the local mirror, they
# would interleave lines into one rx_scalars.jsonl and inflate every metric's `n`
# N-fold -- silently corrupting `rx metrics` / the tree headline. So by default
# rx_wandb logs ONLY from global rank 0; non-zero ranks make init/log/finish
# no-ops. Set RX_WANDB_ALL_RANKS=1 to opt every rank back in (rare).
#
# Global rank is read from whichever launcher set it; LOCAL_RANK is the last
# resort (it equals global rank on a single node, which is the common case).
_RANK_ENV = ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "LOCAL_RANK")


def _rank():
    for k in _RANK_ENV:
        v = os.environ.get(k)
        if v not in (None, ""):
            try:
                return int(v)
            except ValueError:
                continue
    return 0


def is_main_process():
    """True on global rank 0 -- the rank rx_wandb logs from. Use it to guard any
    side effects you want to happen once per run (writing EVAL.md, saving a final
    checkpoint), e.g. `if rx_wandb.is_main_process(): ...`."""
    return _rank() == 0


def _should_log():
    return os.environ.get("RX_WANDB_ALL_RANKS") == "1" or _rank() == 0


# --- resumable-run contract (chained SLURM jobs sharing one wandb run) ------
#
# `rx run` under `--resumable` runs a node as a self-resubmitting SLURM job chain:
# each link trains for a wall-time budget, checkpoints, and the scheduler starts
# the next link -- all sharing one wandb run -- until the script signals it is
# logically finished. The script reads its budget from run_budget_sec() and calls
# mark_done() exactly once when training is truly complete (NOT on a budget-driven
# save/exit). These are no-ops outside a resumable rx run, so the same code runs
# fine as a one-shot.

def run_budget_sec():
    """Seconds rx budgets THIS chain link before the scheduler kills it (the
    committed `#SBATCH --time` minus a safety margin), or None outside a resumable
    rx run. Checkpoint and exit before this elapses; the next link resumes."""
    v = os.environ.get("RX_RUN_BUDGET_SEC")
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def mark_done():
    """Signal that this run is logically COMPLETE so a resumable rx chain stops
    resubmitting (it writes the marker file rx watches, $RX_DONE_MARKER). Call it
    once, when training has truly finished -- never on a budget-driven save/exit,
    or the chain would stop early. No-op off rank 0 or outside a resumable run."""
    if not is_main_process():
        return
    path = os.environ.get("RX_DONE_MARKER")
    if not path:
        return
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w") as f:
            f.write("%f\n" % time.time())
    except OSError as e:
        # A completed run that can't record completion would be re-trained by the
        # chain's successor -- make that loud rather than silent.
        sys.stderr.write("rx_wandb: FAILED to write DONE marker %s: %s\n" % (path, e))
        sys.stderr.flush()


# --- write side (idiomatic wandb; imports wandb lazily) --------------------

_run = None
_sidecar = None
_auto_step = 0


def init(config=None, **kwargs):
    """Start a wandb run, auto-configured from the WANDB_* env rx exports.

    `config` is merged over any config rx staged (RX_WANDB_CONFIG) so the run's
    branch/parent/commit/command are recorded alongside your hyperparameters.
    Extra kwargs are forwarded to `wandb.init` verbatim.
    """
    global _run, _auto_step
    # Non-main ranks under FSDP/DDP don't log -- one wandb run + one mirror per
    # job, owned by rank 0. (RX_WANDB_ALL_RANKS=1 opts every rank back in.)
    if not _should_log():
        _run = None
        _auto_step = 0
        return None
    try:
        import wandb
    except ImportError as e:
        raise RuntimeError(
            "rx_wandb.init() needs the `wandb` package, which this branch's env "
            "does not provide. Add it to the branch's dependencies "
            "(e.g. `uv add wandb`) and commit pyproject.toml + uv.lock."
        ) from e

    cfg = {}
    cfg_path = os.environ.get("RX_WANDB_CONFIG")
    if cfg_path and os.path.exists(cfg_path):
        try:
            with open(cfg_path) as f:
                cfg.update(json.load(f))
        except (OSError, ValueError):
            pass
    if config:
        cfg.update(config)
    # A `_note` key in config is promoted to wandb's native run "Notes" field
    # rather than logged as a config column, so config.json stays the single
    # source of truth but the annotation shows up where wandb expects it.
    note = cfg.pop("_note", None)
    if note is not None and "notes" not in kwargs:
        kwargs["notes"] = note
    kwargs.setdefault("config", cfg)
    # project / name / group / tags / dir / mode are read by wandb directly from
    # the WANDB_* env vars rx sets, so the standard call is already wired up.
    _run = wandb.init(**kwargs)
    _open_sidecar()
    _auto_step = 0
    return _run


def _open_sidecar():
    global _sidecar
    d = os.environ.get("RX_WANDB_DIR")
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        _sidecar = open(os.path.join(d, SCALAR_FILE), "a")
    except OSError:
        _sidecar = None


def log(data, step=None, **kwargs):
    """Log a dict of metrics to wandb and mirror its scalars locally."""
    global _auto_step
    if not _should_log():
        return
    import wandb
    wandb.log(data, step=step, **kwargs)
    if step is None:
        step = _auto_step
        _auto_step += 1
    else:
        _auto_step = step + 1
    _mirror(data, step)


def _flatten(data, prefix=""):
    """Flatten to {tag: float}, mirroring wandb's `parent/child` key flattening
    and dropping anything non-numeric (images, tables, histograms, ...)."""
    out = {}
    for k, v in (data or {}).items():
        key = "%s/%s" % (prefix, k) if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
            continue
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _mirror(data, step):
    if _sidecar is None:
        return
    scalars = _flatten(data)
    if not scalars:
        return
    rec = {"step": int(step), "t": time.time(), "metrics": scalars}
    _sidecar.write(json.dumps(rec) + "\n")
    _sidecar.flush()


def finish(*args, done=False, **kwargs):
    """End the wandb run and close the local mirror. Pass `done=True` to also mark
    a resumable rx run complete (sugar for calling mark_done() first)."""
    global _sidecar
    if done:
        mark_done()
    if not _should_log():
        return
    try:
        import wandb
        wandb.finish(*args, **kwargs)
    finally:
        if _sidecar is not None:
            try:
                _sidecar.close()
            finally:
                _sidecar = None


# --- read side (stdlib only; never imports wandb) --------------------------

def _read_sidecar(path):
    """Parse the rx scalar mirror -> {tag: [(step, value, wall), ...]}."""
    series = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            step = rec.get("step", 0)
            wall = rec.get("t", 0.0)
            for tag, val in (rec.get("metrics") or {}).items():
                try:
                    series.setdefault(tag, []).append((int(step), float(val), float(wall)))
                except (TypeError, ValueError):
                    continue
    return series


def _find_summary(wandb_dir):
    """Locate the latest `wandb-summary.json` wandb wrote under wandb_dir."""
    best = None
    for root, _dirs, files in os.walk(wandb_dir):
        if "wandb-summary.json" in files:
            p = os.path.join(root, "wandb-summary.json")
            if best is None or p > best:  # run dirs are timestamped -> latest wins
                best = p
    return best


def _read_summary(path):
    """Fallback read for plain-wandb runs: only the final summary values are
    available locally (no per-step history), so each tag gets a single point."""
    series = {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return series
    step = data.get("_step", 0)
    wall = data.get("_timestamp", 0.0)
    for tag, val in data.items():
        if tag.startswith("_"):
            continue  # wandb internals: _step, _runtime, _timestamp, ...
        try:
            series[tag] = [(int(step), float(val), float(wall))]
        except (TypeError, ValueError):
            continue
    return series


def read_dir(wandb_dir):
    """Read a run's wandb dir -> {tag: [(step, value, wall), ...]}.

    Prefers the rx scalar mirror (full per-step history); falls back to wandb's
    own summary file when a run logged with plain `wandb.log`.
    """
    series = {}
    if not wandb_dir or not os.path.isdir(wandb_dir):
        return series
    sidecar = os.path.join(wandb_dir, SCALAR_FILE)
    if os.path.exists(sidecar):
        series = _read_sidecar(sidecar)
    else:
        summ = _find_summary(wandb_dir)
        if summ:
            series = _read_summary(summ)
    for tag in series:
        series[tag].sort(key=lambda r: (r[0], r[2]))
    return series


def summarize(wandb_dir):
    """Reduce a run's wandb dir to {tag: {n, min, max, first, last, last_step}}."""
    summary = {}
    for tag, points in read_dir(wandb_dir).items():
        if not points:
            continue
        values = [v for _s, v, _w in points]
        summary[tag] = {
            "n": len(values),
            "min": min(values),
            "max": max(values),
            "first": values[0],
            "last": values[-1],
            "last_step": points[-1][0],
        }
    return summary


# --- complete-front-door forwarding ----------------------------------------

def __getattr__(name):
    """Forward any attribute not defined above to wandb, so `import rx_wandb`
    is a drop-in superset of `import wandb`: rx_wandb.Image, rx_wandb.Artifact,
    rx_wandb.define_metric, rx_wandb.watch, rx_wandb.alert, rx_wandb.run,
    rx_wandb.config, ... all resolve to the real wandb. Only init/log/finish are
    overridden (to add the local mirror). wandb is imported lazily here, so the
    stdlib-only rx CLI -- which only calls the read-side functions -- never
    triggers this path. (PEP 562 module __getattr__; Python 3.7+.)"""
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)  # don't intercept dunders / import machinery
    try:
        import wandb
    except ImportError as e:
        raise AttributeError(
            "rx_wandb.%s forwards to the `wandb` package, which is not installed "
            "in this env. Add it to the branch's dependencies (e.g. `uv add "
            "wandb`)." % name
        ) from e
    return getattr(wandb, name)
