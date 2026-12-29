"""GCC 14 flag space (ActionSpace) plus small helpers
for converting between flag-argument lists and the 115-bit absolute flag state used by the packaged data."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ActionSpace:
    compiler: str
    dims: list[dict]

    @classmethod
    def load(cls, path: Path) -> "ActionSpace":
        d = json.load(open(path))
        # each entry is {"flag": ..., "baseline_state": ...}; "name" is set to the flag
        dims = []
        for x in d["action_space"]:
            x = dict(x)
            x.setdefault("name", x.get("flag"))
            dims.append(x)
        return cls(compiler=d["compiler"], dims=dims)

    def __len__(self) -> int:
        return len(self.dims)

    # ---------------------------------------------------------------- encoding
    #
    # Model input layout: one dimension per flag, 1.0 if the flag is enabled in this configuration.

    @property
    def vector_dim(self) -> int:
        return len(self.dims)

    def feature_names(self) -> list[str]:
        return [d["name"] for d in self.dims]

    def encode(self, config: list[str]) -> "np.ndarray":
        flags_on: dict[str, bool] = {}
        for a in config:
            if a.startswith("-fno-"):
                flags_on["-f" + a[5:]] = False
            elif a.startswith("-f"):
                flags_on[a] = True

        vec = np.zeros(self.vector_dim, dtype=np.float32)
        for j, d in enumerate(self.dims):
            on = flags_on.get(d["name"], d.get("baseline_state") == "enabled")
            vec[j] = 1.0 if on else 0.0
        return vec

    def sample(self, rng: random.Random, p_flip: float = 0.5) -> list[str]:
        """A random point in the space, expressed as compiler arguments: each flag is changed from its -Oz state
        with probability p_flip."""
        args: list[str] = []
        for dim in self.dims:
            if rng.random() >= p_flip:
                continue
            name = dim["name"]
            on = dim.get("baseline_state") != "enabled"
            args.append(name if on else "-fno-" + name[2:])
        return args


# ----------------------------------------------------------------------------- helpers
def check_flag_order(flags, dims, source) -> None:
    """Stop unless the flag names stored in a file are the action-space flags in the same order."""
    if list(flags) != [d["name"] for d in dims]:
        raise ValueError(f"{source}: the flags stored in this file differ from data/flags/action_space_gcc14.json "
                         f"(other names or another order), so its values would be assigned to the wrong flags")


def bits_from_cfg(space: ActionSpace, cfg: list[str]) -> np.ndarray:
    """flag-argument list -> absolute 115-bit flag state (1 = flag enabled), same as ActionSpace.encode."""
    return (space.encode(cfg) > 0.5).astype(np.uint8)


def cfg_from_bits(space: ActionSpace, x) -> list[str]:
    """absolute 115-bit flag state -> the minimal flag-argument list relative to -Oz (only flags that differ from -Oz),
    in action-space order; positive form for flags -Oz leaves off, -fno- form for flags -Oz turns on."""
    x = np.asarray(x).astype(bool); out = []
    for d, on in zip(space.dims, x):
        base_on = d.get("baseline_state") == "enabled"
        if on != base_on:
            out.append(d["name"] if on else "-fno-" + d["name"][2:])
    return out
