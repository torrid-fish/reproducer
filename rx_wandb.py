"""rx_wandb -- the rx <-> Weights & Biases bridge.

Two audiences share this one module, with a clean dependency split:

  * EXPERIMENT CODE logs metrics the standard wandb way. rx wires the whole
    experiment-management setup through the environment (project / run name /
    group / tags / config), so inside a run you just:

        import rx_wandb
        rx_wandb.init(config={"lr": lr})          # -> wandb.init(), auto-wired
        rx_wandb.log({"loss": loss}, step=step)   # -> wandb.log() + local mirror
        rx_wandb.finish()

    Plain `import wandb; wandb.init()` works too -- rx exports the WANDB_* env
    vars wandb reads natively, so a vanilla run still lands in the right
    project/run/group with the right tags and config. The rx_wandb wrapper adds
    one thing on top: it mirrors every scalar to a small local JSONL so rx's
    offline commands keep working without a round-trip to the wandb server.

  * THE rx CLI reads those metrics back with NO dependency on wandb (it runs
    outside the run's venv, stdlib-only): `summarize()` / `read_dir()` parse the
    local mirror, falling back to wandb's own `wandb-summary.json` when a run
    used plain `wandb.log` instead of the wrapper.

The local mirror (`rx_scalars.jsonl`, one JSON record per `log` call) is the
analog of the old TensorBoard event file: it is what makes `rx metrics`,
`rx query` and the tree headline metric work offline. Rich charts and cross-run
comparison live in the wandb UI.
"""

import json
import os
import time

# The local scalar mirror, written next to wandb's own run files (in RX_WANDB_DIR).
SCALAR_FILE = "rx_scalars.jsonl"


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
    import wandb
    wandb.log(data, step=step, **kwargs)
    if step is None:
        step = _auto_step
        _auto_step += 1
    else:
        _auto_step = step + 1
    _mirror(data, step)


def _mirror(data, step):
    if _sidecar is None:
        return
    scalars = {}
    for k, v in (data or {}).items():
        try:
            scalars[k] = float(v)
        except (TypeError, ValueError):
            continue  # skip non-scalar payloads (images, tables, histograms, ...)
    if not scalars:
        return
    rec = {"step": int(step), "t": time.time(), "metrics": scalars}
    _sidecar.write(json.dumps(rec) + "\n")
    _sidecar.flush()


def finish(*args, **kwargs):
    """End the wandb run and close the local mirror."""
    global _sidecar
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
