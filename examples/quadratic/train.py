"""Toy 'training': minimize f(x) = (x - 3)^2 by gradient descent.

A stand-in for a real reproduction. The point is the CONTRACT, not the math:

  * hyperparameters live in `config.json` (committed code/config) -- NOT in the
    run command, so each experiment branch varies only this file;
  * scalars are logged to TensorBoard event files under $RX_TB_DIR;
  * a human-readable EVAL.md is written to $RX_ARTIFACTS_DIR.

`rx` sets RX_TB_DIR / RX_ARTIFACTS_DIR and puts rx_tb on PYTHONPATH.
"""

import json
import os

import rx_tb

cfg = json.load(open("config.json"))
lr, steps, x = cfg["lr"], cfg["steps"], float(cfg["start"])

tb_dir = os.environ.get("RX_TB_DIR", "tb")
art_dir = os.environ.get("RX_ARTIFACTS_DIR", "artifacts")
os.makedirs(art_dir, exist_ok=True)

writer = rx_tb.SummaryWriter(tb_dir)
loss = None
for step in range(steps):
    loss = (x - 3.0) ** 2
    grad = 2.0 * (x - 3.0)
    x -= lr * grad
    writer.add_scalar("loss", loss, step)
    writer.add_scalar("x", x, step)
    if step % 10 == 0:
        print("step %3d  loss=%.6f  x=%.6f" % (step, loss, x))
writer.close()

final = (x - 3.0) ** 2
print("final loss=%.6e  x=%.6f" % (final, x))

with open(os.path.join(art_dir, "EVAL.md"), "w") as f:
    f.write("# EVAL\n\n")
    f.write("- lr: %s\n- steps: %s\n- start: %s\n\n" % (lr, steps, cfg["start"]))
    f.write("- **final_loss**: %.6e\n- **final_x**: %.6f\n" % (final, x))
