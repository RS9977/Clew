"""The two searches of Clew that fill slots 2-20 of the candidate list; both score configurations with the search
model f_k.

propose_independent  = independent search: parallel greedy searches, each scoring single-flag changes with its own
                       gradient estimates (slot 2: best end point).
propose_model_guided = model-guided search: parallel searches that pool their estimates of each change and score it by
                       the mean plus one standard deviation over the running searches (slots 3-20: 18 best end
                       points); see its docstring for the two scoring stages and the acceptance rule.
endpoint_search      = one program, one cost model: per-program rng seed, n_pool=2000 -> 166 starts, 12 steps,
                       24-move shortlist, dedup, rescoring of the end points with the target head and a stable sort.
load_start_hamming   = start distances of the searches: configs/search_start_hamming.json holds, for each Hamming
                       distance to -Oz inside BAND, how many of the cost model's training configurations lie at that
                       distance (the labeled training data itself is not included).
Both searches start and stay in the Hamming band BAND = [51, 64] around -Oz.

Moves and the 24-move shortlist.  A move sets one flag to one of three argument states: 0 = leave it at -Oz
(pass nothing), 1 = pass the flag, 2 = pass its -fno- form.  Moves to the flag's current state are excluded; the
others stay in the move set even when they give the same configuration.  For every flag, one of states 1 and 2
sets the same bit as state 0, so a move between state 0 and that state leaves the configuration unchanged, and when
a flag differs from -Oz, the move back to state 0 and the move to the state that passes its -Oz value give the same
changed configuration.  The shortlist therefore holds up to 24 argument-state moves (fewer only when fewer moves
are available), which may include configurations equal to the current one or to each other; it does not guarantee
24 distinct changed configurations.  Only the end points are deduplicated, in two steps: each search drops repeated
argument lists (the flags it would pass), then endpoint_search drops argument lists that encode the same
configuration.
"""
from __future__ import annotations

import json
import random
import zlib

import numpy as np
import torch

BAND = (51, 64)      # Hamming distances to -Oz that the searches may visit (inclusive)
N_SHORTLIST = 24     # moves per search and step that get an exact prediction


def _require_finite(values, what):
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {what} of the search model; the search would give a meaningless result")
    return values


class _ParallelSearches:
    """State shared by both searches: the move set, the cost model, and the current configuration, argument states and
    prediction of every parallel search."""

    def __init__(self, space, rng, n_starts, emb_vec, model, start_ham, device):
        self.dev = torch.device(device)
        self.model = model.to(self.dev).eval()
        self.prog = torch.tensor(emb_vec[None, :], dtype=torch.float32, device=self.dev)

        n_flags = len(space.dims)
        self.states = [[None, d["name"], "-fno-" + d["name"][2:]] for d in space.dims]
        base_vec = space.encode([])
        # D[i][s]: change of the model input when flag i goes from -Oz to argument state s
        D = [np.stack([space.encode([a] if a else []) - base_vec for a in st]) for st in self.states]
        probe = [rng.randrange(len(self.states[i])) for i in range(n_flags)]
        assert np.allclose(base_vec + sum(D[i][probe[i]] for i in range(n_flags)),
                           space.encode(self.to_cfg(probe))), \
            "action-space encoding is not per-dimension separable"

        self.D = D
        self.moves = [(i, s) for i in range(n_flags) for s in range(len(self.states[i]))]
        self.move_vecs = np.stack([D[i][s] for i, s in self.moves])   # (n_moves, n_flags)
        self.oz_bits = base_vec > 0.5

        # Starts: draw a distance h from start_ham, then flip h uniformly chosen flags away from -Oz.
        flips = [[s for s in range(1, len(self.states[i])) if np.any(D[i][s] != 0)] for i in range(n_flags)]
        self.vecs, self.sts = [], []
        for _ in range(n_starts):
            st = [0] * n_flags
            h = int(start_ham[int(rng.random() * len(start_ham))])
            for i in rng.sample([i for i in range(n_flags) if flips[i]], h):
                st[i] = rng.choice(flips[i])
            self.vecs.append(base_vec + sum(D[i][st[i]] for i in range(n_flags)))
            self.sts.append(st)
        assert self.in_band(np.stack(self.vecs)).all(), "starts must be in the band"
        self.preds = list(self.predict(np.stack(self.vecs)).astype(float))

    def to_cfg(self, st):
        """Argument states -> the flags to pass."""
        return [self.states[i][s] for i, s in enumerate(st) if self.states[i][s] is not None]

    def in_band(self, V):
        h = ((V > 0.5) != self.oz_bits).sum(-1)
        return (h >= BAND[0]) & (h <= BAND[1])

    def predict(self, V):
        """Exact predictions [n] of the configurations V [n, n_flags]."""
        with torch.no_grad():
            x = torch.tensor(np.asarray(V, dtype=np.float32), device=self.dev)
            pr, _ = self.model(self.prog.repeat(len(V), 1), x)
        return _require_finite(pr.cpu().numpy().ravel(), "prediction")

    def linear_estimates(self, idx):
        """For each search in idx: the input change of every move [n_moves, n_flags], and the gradient estimate of every
        move's effect [n_moves] (inf for moves to the current state and moves that leave the band)."""
        x = torch.tensor(np.stack([self.vecs[i] for i in idx]), dtype=torch.float32, device=self.dev, requires_grad=True)
        pr, _ = self.model(self.prog.repeat(len(idx), 1), x)
        pr.sum().backward()
        G = _require_finite(x.grad.detach().cpu().numpy(), "gradient")
        deltas, lin = [], []
        for row, i in enumerate(idx):
            st = self.sts[i]
            delta = self.move_vecs - np.stack([self.D[j][st[j]] for j, _ in self.moves])
            eff = np.where([s != st[j] for j, s in self.moves], delta @ G[row], np.inf)
            deltas.append(delta)
            lin.append(np.where(self.in_band(self.vecs[i][None, :] + delta), eff, np.inf))
        return deltas, np.stack(lin)

    def accept(self, i, move, vec, pred):
        j, s = self.moves[move]
        self.vecs[i], self.sts[i][j], self.preds[i] = vec, s, float(pred)

    def end_points(self):
        """Distinct argument lists of the end points, in search order."""
        return [list(c) for c in dict.fromkeys(tuple(self.to_cfg(st)) for st in self.sts)]


def _shortlist(scores):
    """The N_SHORTLIST available moves with the lowest scores (inf = unavailable)."""
    short = np.argsort(scores, kind='stable')[:N_SHORTLIST]
    return short[np.isfinite(scores[short])]


def propose_independent(space, rng, n_starts, emb_vec, model, start_ham, steps=12, device="cpu"):
    """Independent search.  Each step, every active search shortlists its in-band moves with the lowest gradient
    estimate, predicts them exactly, and takes the one with the lowest prediction if that is lower than its current
    prediction, else it stops.
    start_ham: 1-D int array of start distances to -Oz, all inside BAND."""
    S = _ParallelSearches(space, rng, n_starts, emb_vec, model, start_ham, device)
    active = list(range(n_starts))
    for _ in range(steps):
        if not active:
            break
        deltas, LIN = S.linear_estimates(active)
        shorts = [_shortlist(lin) for lin in LIN]
        cands = [S.vecs[i][None, :] + delta[short] for i, delta, short in zip(active, deltas, shorts)]
        preds = np.split(S.predict(np.concatenate(cands)), np.cumsum([len(s) for s in shorts])[:-1])
        still_active = []
        for i, short, V, p in zip(active, shorts, cands, preds):
            if len(short) == 0:
                continue
            b = int(np.argmin(p))
            if float(p[b]) >= S.preds[i]:
                continue
            S.accept(i, short[b], V[b], p[b])
            still_active.append(i)
        active = still_active
    return S.end_points()


def _pool(vals):
    """Per move, over the searches where it is available (finite): mean + one standard deviation, and their number."""
    finite = np.isfinite(vals)
    cnt = finite.sum(0)
    mean = np.where(finite, vals, 0.0).sum(0) / np.maximum(cnt, 1)
    var = (np.where(finite, vals - mean[None], 0.0) ** 2).sum(0) / np.maximum(cnt, 1)
    return mean + np.sqrt(var), cnt


def propose_model_guided(space, rng, n_starts, emb_vec, model, start_ham, steps=12, device="cpu"):
    """Model-guided search: like the independent search, but moves are scored with estimates pooled over the searches.
    Each step, for the active searches:
      1. shortlist: the gradient estimate of every in-band move is pooled per move over the searches where the move is
         available, as mean + standard deviation.  Moves available in fewer than cmin = max(3, int(0.05 * n_active))
         searches are left out.  Each search shortlists its 24 available moves with the lowest pooled estimate.
      2. acceptance: each shortlisted move gets its exact prediction change (prediction after the move minus the
         search's current prediction).  These changes are pooled per move in the same way.  A move's score is the pooled
         value if at least cmin searches evaluated it, and otherwise the search's own exact change (fallback).  A
         search takes its lowest-scoring move if that score is negative, else it stops.
    Because the score can be the pooled value, a search can accept a move that raises its own predicted cost.
    start_ham: 1-D int array of start distances to -Oz, all inside BAND."""
    S = _ParallelSearches(space, rng, n_starts, emb_vec, model, start_ham, device)
    active = list(range(n_starts))
    for _ in range(steps):
        if not active:
            break
        cmin = max(3, int(0.05 * len(active)))

        deltas, LIN = S.linear_estimates(active)
        pooled, cnt = _pool(LIN)
        shorts = [_shortlist(sc) for sc in np.where(np.isfinite(LIN) & (cnt >= cmin), pooled, np.inf)]

        cands = [S.vecs[i][None, :] + delta[short] for i, delta, short in zip(active, deltas, shorts)]
        preds = np.split(S.predict(np.concatenate(cands)), np.cumsum([len(s) for s in shorts])[:-1])
        EX = np.full(LIN.shape, np.inf)                 # exact prediction changes, inf outside the shortlist
        for row, (i, short, p) in enumerate(zip(active, shorts, preds)):
            EX[row, short] = p - S.preds[i]
        pooled, cnt = _pool(EX)
        scores = np.where(np.isfinite(EX) & (cnt >= cmin), pooled, EX)

        still_active = []
        for row, (i, short, V, p) in enumerate(zip(active, shorts, cands, preds)):
            if len(short) == 0:
                continue
            sc = scores[row, short]
            b = int(np.argmin(sc))
            if sc[b] >= 0:
                continue
            S.accept(i, short[b], V[b], p[b])
            still_active.append(i)
        active = still_active
    return S.end_points()


def load_start_hamming(path):
    """Start distances (configs/search_start_hamming.json) as an array with one entry per training configuration in
    BAND; endpoint_search sorts it."""
    d = json.load(open(path))
    return np.repeat(np.array([int(h) for h in d["counts"]]), [int(c) for c in d["counts"].values()])


def program_rng(name: str) -> random.Random:
    """per-program search seed (from the program name)"""
    return random.Random(zlib.crc32(name.encode()) % 100003 + 17)


def endpoint_search(kind, space, mod, emb, name, th, device="cpu", metric="code", n_pool=2000, steps=12):
    """One program, one cost model: run the independent ('independent') or model-guided ('model_guided') search from
    max(1, n_pool // steps) starts and return the end points ranked by the model's prediction (smallest first).
    th: start distances from load_start_hamming."""
    propose = {'independent': propose_independent, 'model_guided': propose_model_guided}[kind]
    start_ham = np.sort(th[(th >= BAND[0]) & (th <= BAND[1])])
    mod.active = metric
    emb = np.asarray(emb, np.float32)
    raw = propose(space, program_rng(name), max(1, n_pool // steps), emb, mod, start_ham, steps=steps, device=device)
    dev = torch.device(device)
    V = np.stack([space.encode(c) for c in raw]).astype(np.float32)
    _, first = np.unique(V, axis=0, return_index=True); first = np.sort(first)
    cfgs = [raw[i] for i in first]; V = V[first]
    with torch.no_grad():
        e = torch.tensor(emb, device=dev).unsqueeze(0).expand(len(V), -1)
        sc = mod.all_heads(e, torch.tensor(V, device=dev))[metric].float().cpu().numpy()
    _require_finite(sc, "end-point score")
    h = ((V > 0.5) != (space.encode([]) > 0.5)).sum(1)
    assert ((h >= BAND[0]) & (h <= BAND[1])).all()
    o = np.argsort(sc, kind='stable')
    return dict(cfgs=[cfgs[i] for i in o], score=sc[o], ham=h[o], n_raw=len(raw), vec=(V[o] > 0.5), metric=metric)
