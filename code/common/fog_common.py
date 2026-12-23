"""Shared loading / event / metric machinery for the v2 FoG evaluation.

Fixes two defects found in usecase_froc.py:
  1. Daphnet's file_lab is coded {0 = not in experiment, 1 = walking, 2 = freezing};
     the old code used `lab > 0`, which turned each recording into one ~400 s
     "episode".  Here every cohort is normalised to a 0/1 freezing mask.
  2. An 8 s trailing window still contains freeze samples for up to 8 s after an
     episode ends, so an alarm there is not a genuine false alarm.  The old code
     allowed only a 1 s grace.  Here the guard after offset is configurable and
     defaults to the window length.
"""
import os

import numpy as np

try:
    import torch
    import torch.nn as nn
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    # The hand-crafted stages (C, H, J, K and everything downstream) fit sklearn models
    # and never touch the MLP head below.  Keep this module importable without a GPU
    # stack so those stages run anywhere; whatever really needs the head fails on use,
    # not on import.
    class _NoTorch:
        @staticmethod
        def no_grad(fn=None):
            return fn if fn is not None else (lambda f: f)

        def __getattr__(self, name):
            raise ImportError(f"torch is required for fog_common.{name} "
                              "(the MLP head); the hand-crafted stages do not use it")

    class _NoNN:
        Module = object

        def __getattr__(self, name):
            raise ImportError("torch is required for the MLP head")

    torch, nn, DEV = _NoTorch(), _NoNN(), "cpu"

# Where the cohort caches live.  Set FOG_CODE to run outside the original workstation.
CODE = os.environ.get(
    "FOG_CODE",
    r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project\code")
COHORTS = ["daphnet", "turning", "fogstar", "zhang", "tdcsfog", "defog"]
NAME = {"daphnet": "Daphnet", "turning": "Turning", "fogstar": "FoG-STAR",
        "zhang": "Zhang", "tdcsfog": "tdcsFOG", "defog": "deFOG"}
FNAME = {"daphnet": "daph", "turning": "turning", "fogstar": "fogstar",
         "zhang": "zhang", "tdcsfog": "tdcsfog", "defog": "defog"}
FS = 64                 # label sample rate after resampling
WIN_S = 8.0             # analysis window length (s) of the cached embeddings
HOP_S = 1.0             # embedding hop (s)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def binarise(lab, cohort):
    """Normalise a raw label vector to a 0/1 freezing mask."""
    lab = np.asarray(lab)
    if cohort == "daphnet":          # {0 not-in-experiment, 1 walk, 2 freeze}
        return (lab == 2).astype(np.int8)
    return (lab > 0).astype(np.int8)


def load(cohort):
    """-> dict with feat[N,512], subj[N], rid[N], t_end[N] (s), y[N], recs{rid:(subj,mask)}"""
    z = np.load(os.path.join(CODE, f"{FNAME[cohort]}_anticip_emb_small.npz"), allow_pickle=True)
    feat = z["feat"].astype(np.float32)
    m = z["meta"].item()
    subj = np.asarray(m["subj"])
    rid = np.asarray(m["fidx"]).astype(int)
    t_end = np.asarray(m["endsamp"]).astype(float) / FS
    file_lab = m["file_lab"]
    file_subj = m["file_subj"]
    it = file_lab.items() if hasattr(file_lab, "items") else enumerate(file_lab)
    recs = {}
    for r, lab in it:
        lab = binarise(lab, cohort)
        if lab.ndim == 0 or len(lab) < 2:
            continue
        recs[int(r)] = (file_subj[int(r)], lab)
    # recompute the window label from the *binarised* mask so Daphnet is consistent
    y = np.zeros(len(feat), np.int8)
    L = int(WIN_S * FS)
    for r, (_, lab) in recs.items():
        sel = np.where(rid == r)[0]
        for i in sel:
            en = int(round(t_end[i] * FS)) + 1
            seg = lab[max(en - L, 0):en]
            y[i] = 1 if len(seg) and seg.mean() >= 0.5 else 0
    keep = np.array([rid[i] in recs for i in range(len(rid))])
    return dict(feat=feat[keep], subj=subj[keep], rid=rid[keep],
                t_end=t_end[keep], y=y[keep], recs=recs)


def episodes(mask):
    """0/1 mask -> list of (onset_s, offset_s)."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    on = np.where(d == 1)[0]
    off = np.where(d == -1)[0]
    return [(a / FS, b / FS) for a, b in zip(on, off)]


# --------------------------------------------------------------------------- #
# detector head + training
# --------------------------------------------------------------------------- #
class MLPHead(nn.Module):
    def __init__(s, d=512, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(),
                              nn.Dropout(0.3), nn.Linear(h, 1))

    def forward(s, x):
        return s.net(x).squeeze(-1)


def train_head(X, y, epochs=60, lr=1e-3, model=None, loss="bce", seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X).to(DEV)
    y = torch.tensor(np.asarray(y), dtype=torch.float32).to(DEV)
    if y.sum() < 3:
        return None
    m = (model or MLPHead()).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr, weight_decay=1e-4)
    pw = torch.tensor([(len(y) - y.sum()) / max(float(y.sum()), 1.0)]).to(DEV)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    m.train()
    for _ in range(epochs):
        p = torch.randperm(len(y), device=DEV)
        for i in range(0, len(y), 4096):
            idx = p[i:i + 4096]
            opt.zero_grad()
            o = m(X[idx])
            if loss == "bce":
                l = bce(o, y[idx])
            else:                       # low-FPR partial-AUC surrogate
                l = pauc_loss(o, y[idx])
            l.backward()
            opt.step()
    m.eval()
    return m


def pauc_loss(logit, y, fpr_max=0.02, gamma=2.0):
    """Soft partial-AUC in the FPR<=fpr_max region: rank positives only against the
    hardest negatives (the top fpr_max fraction of negative scores)."""
    pos = logit[y > 0]
    neg = logit[y == 0]
    if len(pos) < 2 or len(neg) < 8:
        return nn.functional.binary_cross_entropy_with_logits(logit, y)
    k = max(int(len(neg) * fpr_max), 4)
    hard = torch.topk(neg, k).values                     # hardest negatives
    d = pos.unsqueeze(1) - hard.unsqueeze(0)             # want d > 0
    return torch.nn.functional.softplus(-gamma * d).mean() / gamma


@torch.no_grad()
def predict(m, X, B=16384):
    out = []
    for i in range(0, len(X), B):
        out.append(torch.sigmoid(m(torch.tensor(X[i:i + B]).to(DEV))).float().cpu().numpy())
    return np.concatenate(out) if len(X) else np.zeros(0)


# --------------------------------------------------------------------------- #
# alarm generation: persistence -> hysteresis -> refractory
# --------------------------------------------------------------------------- #
def alarm_starts(score, t, thr, n_of_m=(1, 1), thr_lo=None, refractory=0.0):
    """Turn a score series into a list of alarm ONSET times.

    n_of_m = (n, m): fire only when n of the last m windows are above `thr`.
    thr_lo: hysteresis release threshold (alarm stays latched until score < thr_lo).
    refractory: after firing, suppress new alarm starts for this many seconds.
    """
    n, mm = n_of_m
    above = score >= thr
    if mm > 1:
        c = np.convolve(above.astype(int), np.ones(mm, int), mode="full")[:len(above)]
        fire = c >= n
    else:
        fire = above
    rel = score >= (thr_lo if thr_lo is not None else thr)   # hysteresis release level
    starts = []
    latched = False
    last = -1e18
    for i in range(len(fire)):
        if not latched:
            if fire[i] and (t[i] - last) >= refractory:
                starts.append(t[i])
                last = t[i]
                latched = True
        else:
            if not rel[i]:
                latched = False
    return np.array(starts)


# --------------------------------------------------------------------------- #
# event metrics
# --------------------------------------------------------------------------- #
def score_bundle(bundles, thr, tol=2.0, guard_post=WIN_S, guard_pre=0.5,
                 n_of_m=(1, 1), thr_lo=None, refractory=0.0):
    """Pooled event metrics.

    recall  : episode has an alarm start inside [onset-guard_pre, offset+guard_post]
    timely  : episode has an alarm start inside [onset-guard_pre, onset+tol]
    fa      : alarm starts outside every [onset-guard_pre, offset+guard_post], per non-FoG hour
    burden  : fraction of windows above thr (degeneracy guard)
    latency : median delay of the first in-episode alarm relative to onset
    """
    n_ep = det = tim = fp = 0
    nonfog_h = 0.0
    w_al = w_tot = 0
    lats = []
    for recl in bundles:
        for r in recl:
            sc, t, ivs = r["sc"], r["t"], r["ivs"]
            w_al += int((sc >= thr).sum())
            w_tot += len(sc)
            st = alarm_starts(sc, t, thr, n_of_m, thr_lo, refractory)
            nonfog_h += r["nonfog_h"]
            for (on, off) in ivs:
                n_ep += 1
                inside = st[(st >= on - guard_pre) & (st <= off + guard_post)]
                if len(inside):
                    det += 1
                    lats.append(inside[0] - on)
                if np.any((st >= on - guard_pre) & (st <= on + tol)):
                    tim += 1
            if len(st):
                ok = np.zeros(len(st), bool)
                for (on, off) in ivs:
                    ok |= (st >= on - guard_pre) & (st <= off + guard_post)
                fp += int((~ok).sum())
    if n_ep == 0:
        return dict(recall=np.nan, timely=np.nan, fa=np.nan, burden=np.nan, lat=np.nan)
    return dict(recall=det / n_ep, timely=tim / n_ep,
                fa=fp / nonfog_h if nonfog_h > 0 else np.nan,
                burden=w_al / max(w_tot, 1),
                lat=float(np.median(lats)) if lats else np.nan)


def sweep(bundles, thr_grid, **kw):
    rows = [score_bundle(bundles, t, **kw) for t in thr_grid]
    return dict(thr=np.asarray(thr_grid),
                **{k: np.array([r[k] for r in rows]) for k in
                   ("recall", "timely", "fa", "burden", "lat")})


def best_at(fr, budget, key="recall", burden_max=0.5):
    ok = (fr["fa"] <= budget) & (fr["burden"] <= burden_max) & np.isfinite(fr[key])
    if not ok.any():
        return np.nan, np.nan
    i = np.where(ok)[0][int(np.nanargmax(fr[key][ok]))]
    return float(fr[key][i]), float(fr["lat"][i])


def thr_grid_from(bundles, n=300):
    pooled = np.concatenate([r["sc"] for recl in bundles for r in recl])
    g = np.unique(np.concatenate([np.quantile(pooled, np.linspace(0, 1, n)),
                                  np.linspace(pooled.min(), pooled.max(), n)]))
    return g[::-1]


# --------------------------------------------------------------------------- #
# per-subject calibration (unsupervised: uses only that subject's own scores)
# --------------------------------------------------------------------------- #
def rank_calibrate(recl):
    """Replace each score by its empirical CDF *within this subject*.  Deployable:
    needs no labels, only a period of that subject's own unlabelled recording."""
    pooled = np.concatenate([r["sc"] for r in recl])
    order = np.argsort(pooled)
    ranks = np.empty(len(pooled), float)
    ranks[order] = np.arange(len(pooled)) / max(len(pooled) - 1, 1)
    out = []
    i = 0
    for r in recl:
        k = len(r["sc"])
        q = dict(r)
        q["sc"] = ranks[i:i + k]
        out.append(q)
        i += k
    return out
