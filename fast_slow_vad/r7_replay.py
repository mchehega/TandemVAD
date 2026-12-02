import json
from pathlib import Path

import numpy as np

from context_infer import ContextJudge
from fast import Policy, load_clip, run
from joint_fast import joint_score
from paper_scores import CAL, SEED
from r7_route import MOTION, RESERVE, Reserve, Scale, priority
from routing import BUDGET
from slow import Judge

OUT = Path("results/r7")


class Features:
    def __init__(self, refs):
        self.refs = refs
        self.prev = None
        self.clip = None

    def __call__(self, row, block):
        if row["clip"] != self.clip:
            self.prev = None
            self.clip = row["clip"]
        joint, change = [], []
        for x in block:
            joint.append(joint_score(x, self.prev, self.refs)[0])
            if self.prev is None:
                change.append(0.0)
            else:
                delta = np.maximum(0, 1 - np.einsum("pd,pd->p", x, self.prev))
                change.append(float(np.partition(delta, -10)[-10:].mean()))
            self.prev = x
        row.update(r1_route=row["scores"], r4_joint=joint, change=change)
        return False
