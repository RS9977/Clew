"""The configuration pool over which the per-flag effects are distilled.

* FlagPool programs (data/flagpool/flagpool_gcc14.npz, 91 programs): each program's 2,000 packaged configurations,
  the pools we used.
* Any other program: 2,000 dense random configurations, each flag flipped with p = 0.5, drawn with
  random.Random(f"{seed}:{program}") and ActionSpace.sample(rng, p_flip=0.5) (the same distribution as the FlagPool
  pools).
"""
from __future__ import annotations

import random

import numpy as np

from clew.flags import bits_from_cfg, check_flag_order

N_POOL = 2000
P_FLIP = 0.5


def flagpool(npz_path, space):
    """The FlagPool pools: programs (names) and x [91, 2000, 115] (absolute flag states)."""
    z = np.load(npz_path, allow_pickle=False)
    check_flag_order([str(f) for f in z['flags']], space.dims, npz_path)
    if not np.array_equal(z['oz_x'], bits_from_cfg(space, [])):
        raise ValueError(f"{npz_path}: its -Oz flag states differ from data/flags/action_space_gcc14.json")
    x = np.unpackbits(z['x'], axis=-1)[..., :len(space)]
    return dict(programs=[str(p) for p in z['programs']], x=x)


def random_pool(space, program, seed=0, n=N_POOL, p_flip=P_FLIP):
    """2,000 dense random configurations as absolute 115-bit states [n,115]."""
    rng = random.Random(f"{seed}:{program}")
    return np.stack([(space.encode(space.sample(rng, p_flip=p_flip)) > 0.5) for _ in range(n)]).astype(np.uint8)
