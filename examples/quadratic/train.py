"""Toy 'training': minimize f(x) = (x - 3)^2 by gradient descent.

A stand-in for a real reproduction. The point is the CONTRACT, not the math:

  * hyperparameters live in `config.json` (committed code/config) -- NOT in the
    run command, so each experiment branch varies only this file;
  * metrics are logged to Weights & Biases the standard way -- rx has already
    wired the project / run name / group / tags / config through the env, so the
    code just calls `rx_wandb.init/log/finish`;
  * a human-readable EVAL.md is written to $RX_ARTIFACTS_DIR.

`rx` sets the WANDB_* / RX_* env and puts rx_wandb on PYTHONPATH. (rx_wandb is a
thin wrapper over `wandb` that also mirrors scalars locally so `rx metrics` /
`rx query` work offline; plain `import wandb; wandb.init()` works too.)
"""

import json
import os

import rx_wandb

cfg = json.load(open("config.json"))
lr, steps, x = cfg["lr"], cfg["steps"], float(cfg["start"])

art_dir = os.environ.get("RX_ARTIFACTS_DIR", "artifacts")
os.makedirs(art_dir, exist_ok=True)

rx_wandb.init(config={"lr": lr, "steps": steps, "start": cfg["start"]})
loss = None
for step in range(steps):
    loss = (x - 3.0) ** 2
    grad = 2.0 * (x - 3.0)
    x -= lr * grad
    rx_wandb.log({"loss": loss, "x": x}, step=step)
    if step % 10 == 0:
        print("step %3d  loss=%.6f  x=%.6f" % (step, loss, x))
rx_wandb.finish()

final = (x - 3.0) ** 2
print("final loss=%.6e  x=%.6f" % (final, x))

with open(os.path.join(art_dir, "EVAL.md"), "w") as f:
    f.write("# EVAL\n\n")
    f.write("- lr: %s\n- steps: %s\n- start: %s\n\n" % (lr, steps, cfg["start"]))
    f.write("- **final_loss**: %.6e\n- **final_x**: %.6f\n" % (final, x))
