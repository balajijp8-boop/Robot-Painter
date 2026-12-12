"""Check a master checkpoint on an image it never saw, with the runtime context:
per layer transition, L1 of the predicted next layer vs the recipe (vs changing nothing).

    python -m vla.eval_master <image> [--ckpt out/vla_policy_master2.pt]
"""
import argparse

import cv2
import numpy as np

from .master import MASTER_PHRASES, stage_image
from .paint import VLA
from .train_master import LEVELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--ckpt", default="out/vla_policy_master2.pt")
    ap.add_argument("--side", type=int, default=960)
    a = ap.parse_args()
    v = VLA(a.ckpt)
    src = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    s = a.side / max(src.shape[:2])
    img = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ctx = v.context(src, MASTER_PHRASES[0])
    for k0, k1 in zip(LEVELS[:-1], LEVELS[1:]):
        can = stage_image(img, k0).astype(np.uint8)
        tgt = stage_image(img, k1).astype(np.uint8)
        out, _ = v.act(img, can, ctx)
        print(f"layer {k0:>2} -> {k1}: L1 {np.abs(out.astype(int) - tgt).mean():5.1f}  "
              f"(no change {np.abs(can.astype(int) - tgt).mean():5.1f})", flush=True)


if __name__ == "__main__":
    main()
