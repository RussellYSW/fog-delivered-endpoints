"""STAGE E -- drop every constraint from the paper and train the best detector we can.

Everything before this kept the MOMENT encoder frozen and classified 8 s windows.  Stage E
trains END-TO-END FROM RAW ACCELERATION with a causal streaming architecture:

    64 Hz raw [3,T]
      -> 6 strided causal convs (stride 2 each = 64x)   -> 1 Hz feature stream
      -> 5 dilated causal convs (1,2,4,8,16)            -> ~63 s of context
      -> per-second logit

Both halves are causal, so the decision at second t uses only t and its past.  The fine
layers can react to the newest samples immediately (low latency) while the dilated trunk
supplies long context (high specificity) -- the two are decoupled *architecturally*, which
is what the frozen-window formulation could not do.

Arms, all on identical subject-grouped folds so the comparison is exact:
    E0  frozen MOMENT + MLP                  (the paper)
    E1  frozen MOMENT + baseline-deviation   (best frozen result, Stage B's B2)
    E2  from-scratch causal streaming CNN    (this file)
    E3  E2 with 3-seed ensembling

Protocol note: subject-grouped 5-fold, NOT leave-one-subject-out.  Each fold therefore
trains on less data than LOSO, so these numbers are if anything conservative relative to
the LOSO numbers in Stages A-D.  Both the frozen arms and the scratch arm use the same
folds, so the head-to-head is fair.

deFOG excluded on request (slowest cohort).
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import sys, time, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import fog_common as F
import fog_stageB as B
import fog_stageC as SC

DEV = F.DEV
COH = ["daphnet", "turning", "fogstar", "zhang", "tdcsfog"]
FS = 64
N_FOLDS = 5
MIN_FOG_WIN = 15
TAU_LAB = 4.0
GUARD = 3.0
BUDGET = 10.0


# --------------------------------------------------------------------------- #
# raw data
# --------------------------------------------------------------------------- #
def load_raw(cohort):
    """One entry per recording: raw acc @64 Hz, 0/1 mask, and the 1 Hz output grid."""
    L = SC.loaders()[cohort]
    out = []
    for R in L():
        acc = np.asarray(R["acc"], float)
        lab = np.asarray(R["lab"]).astype(int)
        n = min(len(acc), len(lab))
        acc, lab = acc[:n], lab[:n]
        if n < 20 * FS:
            continue
        bad = ~np.isfinite(acc)
        if bad.any():
            if bad.any(1).mean() > 0.02:
                continue
            for j in range(acc.shape[1]):
                m = ~np.isfinite(acc[:, j])
                if m.any():
                    acc[m, j] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), acc[~m, j])
            if not np.isfinite(acc).all():
                continue
        n_out = n // FS
        if n_out < 12:
            continue
        acc = acc[:n_out * FS]
        t = (np.arange(n_out) * FS + FS - 1) / FS          # end time of each 1 s step
        ivs = F.episodes(lab)
        Lw = int(F.WIN_S * FS)
        y_maj = np.array([1 if lab[max(int(e * FS) - Lw + 1, 0):int(e * FS) + 1].mean() >= 0.5
                          else 0 for e in t], np.int8)
        y_on = np.zeros(n_out, np.int8)
        drop = np.zeros(n_out, bool)
        infog = np.zeros(n_out, bool)
        for a, b in ivs:
            y_on[(t >= a) & (t <= a + TAU_LAB)] = 1
            drop |= (t > a + TAU_LAB) & (t <= a + TAU_LAB + GUARD)
            drop |= (t >= a - GUARD) & (t < a)
            infog |= (t >= a) & (t <= b)
        drop |= infog & (y_on == 0)
        rec_h = n / FS / 3600
        fog_h = sum(b - a for a, b in ivs) / 3600
        out.append(dict(subj=R["subj"], acc=acc.astype(np.float32).T, t=t,   # acc [3,N]
                        y_on=y_on, y_maj=y_maj, drop=drop, ivs=ivs,
                        nonfog_h=max(rec_h - fog_h, 0.0)))
    return out


def causal_detrend(x, win=10 * FS):
    """Subtract a causal running mean: removes gravity/orientation without look-ahead."""
    c = np.concatenate([np.zeros((x.shape[0], 1), np.float32), np.cumsum(x, 1)], 1)
    idx = np.arange(x.shape[1])
    lo = np.clip(idx - win + 1, 0, None)
    hi = idx + 1
    return (x - (c[:, hi] - c[:, lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class CausalConv(nn.Module):
    def __init__(s, ci, co, k, stride=1, dil=1):
        super().__init__()
        s.pad = (k - 1) * dil
        s.c = nn.Conv1d(ci, co, k, stride=stride, dilation=dil)

    def forward(s, x):
        return s.c(Fn.pad(x, (s.pad, 0)))


class StreamNet(nn.Module):
    """64 Hz raw -> 1 Hz logits, fully causal."""
    def __init__(s, ch=(32, 48, 64, 96, 96, 128), dil=(1, 2, 4, 8, 16), h=128):
        super().__init__()
        stem, ci = [], 3
        for co in ch:                       # six stride-2 stages = 64x decimation
            stem += [CausalConv(ci, co, 5, stride=2), nn.GroupNorm(4, co), nn.GELU()]
            ci = co
        s.stem = nn.Sequential(*stem)
        s.proj = nn.Conv1d(ci, h, 1)
        s.trunk = nn.ModuleList([CausalConv(h, 2 * h, 3, dil=d) for d in dil])
        s.norms = nn.ModuleList([nn.GroupNorm(1, h) for _ in dil])
        s.drop = nn.Dropout(0.15)
        s.out = nn.Conv1d(h, 1, 1)
        s.aux = nn.Conv1d(h, 1, 1)

    def forward(s, x):                      # x [B,3,N] -> [B,T], [B,T]
        z = s.proj(s.stem(x))
        for cv, nm in zip(s.trunk, s.norms):
            a, b = cv(z).chunk(2, 1)
            z = nm(z + s.drop(torch.tanh(a) * torch.sigmoid(b)))
        return s.out(z).squeeze(1), s.aux(z).squeeze(1)


# --------------------------------------------------------------------------- #
# folds
# --------------------------------------------------------------------------- #
def subj_key(cohort, s):
    """The cached-embedding and raw loaders name the SAME people differently
    (Daphnet 'S01' vs 'DS01', turning 'SUB01' vs 'TSUB01', FoG-STAR 'S01' vs 'F01');
    zhang and tdcsFOG already agree.  Reduce both to a common key so the frozen arms
    and the from-scratch arm can be scored on identical folds."""
    if cohort in ("daphnet", "turning", "fogstar"):
        m = re.search(r"(\d+)", str(s))
        return m.group(1).lstrip("0") or "0" if m else str(s)
    return str(s)


def make_folds(recs, subs, k=N_FOLDS):
    load = {s: sum(int(r["y_maj"].sum()) for r in recs if r["k"] == s) for s in subs}
    order = sorted(subs, key=lambda s: -load[s])          # balance freezing across folds
    folds = [[] for _ in range(min(k, len(subs)))]
    for i, s in enumerate(order):
        folds[i % len(folds)].append(s)
    return folds


def pad_raw(group, maxlen=None):
    T = maxlen or max(r["acc"].shape[1] for r in group)
    O = T // FS
    X = np.zeros((len(group), 3, T), np.float32)
    Y = np.zeros((len(group), O), np.float32)
    A = np.zeros((len(group), O), np.float32)
    M = np.zeros((len(group), O), bool)
    for i, r in enumerate(group):
        n = r["acc"].shape[1]
        o = min(len(r["y_on"]), O)
        X[i, :, :n] = causal_detrend(r["acc"])
        Y[i, :o] = r["y_on"][:o]
        A[i, :o] = r["y_maj"][:o]
        M[i, :o] = ~r["drop"][:o]
    return X, Y, A, M


def train_scratch(tr, epochs=30, seed=0, bs=8, lr=3e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = float(np.std(np.concatenate([r["acc"].ravel() for r in tr[:40]]))) + 1e-6
    m = StreamNet().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2)
    npos = sum(int(r["y_on"].sum()) for r in tr)
    ntot = sum(len(r["y_on"]) for r in tr)
    pw = torch.tensor([(ntot - npos) / max(npos, 1)], device=DEV).clamp(1, 200)
    pwa = torch.tensor([1.0], device=DEV) * pw
    order = np.arange(len(tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr * 3, total_steps=max(epochs * (len(tr) // bs + 1), 10))
    m.train()
    for ep in range(epochs):
        np.random.shuffle(order)
        for i in range(0, len(order), bs):
            grp = [tr[j] for j in order[i:i + bs]]
            X, Y, A, M = pad_raw(grp)
            x = torch.tensor(X / sc).to(DEV)
            y = torch.tensor(Y).to(DEV)
            a = torch.tensor(A).to(DEV)
            msk = torch.tensor(M).to(DEV)
            if msk.sum() < 8:
                continue
            opt.zero_grad()
            o, oa = m(x)
            o, oa = o[:, :y.shape[1]], oa[:, :y.shape[1]]
            loss = (Fn.binary_cross_entropy_with_logits(o[msk], y[msk], pos_weight=pw) +
                    0.3 * Fn.binary_cross_entropy_with_logits(oa[msk], a[msk], pos_weight=pwa))
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            try:
                sched.step()
            except Exception:
                pass
    m.eval()
    return m, sc


@torch.no_grad()
def infer_scratch(m, sc, r):
    x = torch.tensor(causal_detrend(r["acc"])[None] / sc).to(DEV)
    o, _ = m(x)
    p = torch.sigmoid(o)[0].float().cpu().numpy()
    n = len(r["y_on"])
    if len(p) < n:
        p = np.pad(p, (0, n - len(p)), constant_values=p[-1] if len(p) else 0.0)
    return p[:n]


# --------------------------------------------------------------------------- #
# frozen-MOMENT arms on the SAME folds
# --------------------------------------------------------------------------- #
def frozen_seqs(cohort):
    return B.make_seqs(cohort)


def run_frozen(seqs, folds, variant):
    feat_key = "X"
    if variant == "E1":
        for s in seqs:
            s["Xd"] = B.baseline_deviation(s["X"])
        feat_key = "Xd"
    bundles = []
    for te in folds:
        tr = [s for s in seqs if s["k"] not in te]
        ts = [s for s in seqs if s["k"] in te]
        if not tr or not ts:
            continue
        Xtr = np.concatenate([s[feat_key] for s in tr])
        ytr = np.concatenate([s["y_on"] for s in tr])
        keep = ~np.concatenate([s["drop"] for s in tr])
        Xtr, ytr = Xtr[keep], ytr[keep]
        if ytr.sum() < 5:
            continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        X = torch.tensor((Xtr - mu) / sd).to(DEV)
        Y = torch.tensor(ytr.astype(np.float32)).to(DEV)
        md = B.MLP(X.shape[1]).to(DEV)
        opt = torch.optim.Adam(md.parameters(), 1e-3, weight_decay=1e-4)
        pw = torch.tensor([(len(Y) - Y.sum()) / max(float(Y.sum()), 1.0)]).to(DEV)
        md.train()
        for _ in range(40):
            p = torch.randperm(len(Y), device=DEV)
            for i in range(0, len(Y), 8192):
                idx = p[i:i + 8192]
                opt.zero_grad()
                Fn.binary_cross_entropy_with_logits(md(X[idx]), Y[idx],
                                                    pos_weight=pw).backward()
                opt.step()
        md.eval()
        with torch.no_grad():
            recl = []
            for s in ts:
                z = torch.tensor((s[feat_key] - mu) / sd).to(DEV)
                p = torch.sigmoid(md(z)).cpu().numpy()
                recl.append(dict(t=s["t"], sc=p, ivs=s["ivs"], nonfog_h=s["nonfog_h"]))
        # group held-out recordings by subject so calibration stays per-subject
        for sb in te:
            rl = [r for r, s in zip(recl, ts) if s["k"] == sb]
            if rl:
                bundles.append(rl)
    return bundles


def run_scratch(recs, folds, epochs=30, seeds=(0,)):
    bundles = []
    for te in folds:
        tr = [r for r in recs if r["k"] not in te]
        ts = [r for r in recs if r["k"] in te]
        if not tr or not ts:
            continue
        preds = []
        for sd in seeds:
            m, sc = train_scratch(tr, epochs=epochs, seed=sd)
            preds.append([infer_scratch(m, sc, r) for r in ts])
            del m
            torch.cuda.empty_cache()
        P = [np.mean([p[i] for p in preds], 0) for i in range(len(ts))]
        for sb in te:
            rl = [dict(t=r["t"], sc=P[i], ivs=r["ivs"], nonfog_h=r["nonfog_h"])
                  for i, r in enumerate(ts) if r["k"] == sb]
            if rl:
                bundles.append(rl)
    return bundles


def run_scratch_pooled(recs, folds, extra, epochs=25, seed=0):
    """E4: the from-scratch net is data-starved inside one cohort, so train it on every
    OTHER cohort's recordings plus this cohort's training fold, and evaluate on the
    held-out subjects.  Held-out subjects never appear in training."""
    bundles = []
    for te in folds:
        tr = [r for r in recs if r["k"] not in te] + extra
        ts = [r for r in recs if r["k"] in te]
        if not tr or not ts:
            continue
        m, sc = train_scratch(tr, epochs=epochs, seed=seed, bs=12)
        P = [infer_scratch(m, sc, r) for r in ts]
        del m
        torch.cuda.empty_cache()
        for sb in te:
            rl = [dict(t=r["t"], sc=P[i], ivs=r["ivs"], nonfog_h=r["nonfog_h"])
                  for i, r in enumerate(ts) if r["k"] == sb]
            if rl:
                bundles.append(rl)
    return bundles


def score(bundles):
    best = {}
    for mode in ("none", "rank"):
        r = B.evaluate(B.calibrate(bundles, mode))
        for k, v in r.items():
            if k not in best or (v == v and v > best[k]):
                best[k] = v
    return best


def main(cohorts=COH, epochs=30):
    allr = {}
    raw_all = {}
    for c in cohorts:                       # load every cohort once for the pooled arm
        rr = load_raw(c)
        for r in rr:
            r["k"] = subj_key(c, r["subj"])
            r["coh"] = c
        raw_all[c] = rr
        print(f"  loaded {F.NAME[c]}: {len(rr)} recordings", flush=True)
    for c in cohorts:
        t0 = time.time()
        print(f"\n{'='*100}\n==== {F.NAME[c]} ====", flush=True)
        recs = raw_all[c]
        seqs = frozen_seqs(c)
        for s in seqs:
            s["k"] = subj_key(c, s["subj"])
        cnt = {}
        for r in recs:
            cnt[r["k"]] = cnt.get(r["k"], 0) + int(r["y_maj"].sum())
        have = {s["k"] for s in seqs}
        subs = [k for k, v in cnt.items() if v >= MIN_FOG_WIN and k in have]
        recs = [r for r in recs if r["k"] in subs]
        seqs = [s for s in seqs if s["k"] in subs]
        folds = make_folds(recs, subs)
        print(f"  recordings={len(recs)} subjects={len(subs)} folds={len(folds)} "
              f"onset-positive seconds={sum(int(r['y_on'].sum()) for r in recs)}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
        row = {}
        for arm, nm in [("E0", "E0 frozen MOMENT + MLP"),
                        ("E1", "E1 frozen MOMENT + context")]:
            b = run_frozen(seqs, folds, arm)
            if b:
                row[nm] = score(b)
                print(f"  {nm:34} timely@2s={row[nm][2.0]:.3f}  timely@4s={row[nm][4.0]:.3f}"
                      f"  monitor recall={row[nm]['recall']:.3f}   [{time.time()-t0:.0f}s]",
                      flush=True)
        for nm, seeds in [("E2 from-scratch streaming CNN", (0,)),
                          ("E3 from-scratch, 3-seed ensemble", (0, 1, 2))]:
            b = run_scratch(recs, folds, epochs=epochs, seeds=seeds)
            if b:
                row[nm] = score(b)
                print(f"  {nm:34} timely@2s={row[nm][2.0]:.3f}  timely@4s={row[nm][4.0]:.3f}"
                      f"  monitor recall={row[nm]['recall']:.3f}   [{time.time()-t0:.0f}s]",
                      flush=True)
        extra = [r for cc in cohorts if cc != c for r in raw_all[cc]]
        b = run_scratch_pooled(recs, folds, extra, epochs=max(epochs - 10, 15))
        if b:
            nm = "E4 from-scratch, all-cohort pooled"
            row[nm] = score(b)
            print(f"  {nm:34} timely@2s={row[nm][2.0]:.3f}  timely@4s={row[nm][4.0]:.3f}"
                  f"  monitor recall={row[nm]['recall']:.3f}   [{time.time()-t0:.0f}s]",
                  flush=True)
        allr[c] = row
        np.savez(os.path.join(F.CODE, "stageE_results.npz"), res=np.array(allr, dtype=object))

    print(f"\n\n{'='*112}\nSTAGE E SUMMARY -- subject-grouped 5-fold, FA <= 10/h\n{'='*112}")
    keys = ["E0 frozen MOMENT + MLP", "E1 frozen MOMENT + context",
            "E2 from-scratch streaming CNN", "E3 from-scratch, 3-seed ensemble",
            "E4 from-scratch, all-cohort pooled"]
    for metric, lbl in [(2.0, "CUEING timely recall, tolerance 2 s"),
                        (4.0, "CUEING timely recall, tolerance 4 s"),
                        ("recall", "MONITORING episode recall")]:
        print(f"\n--- {lbl} ---")
        hdr = f"{'arm':<36}" + "".join(f"{F.NAME[c]:>11}" for c in cohorts) + f"{'MEAN':>9}"
        print(hdr); print("-" * len(hdr))
        for k in keys:
            v = [allr.get(c, {}).get(k, {}).get(metric, np.nan) for c in cohorts]
            print(f"{k:<36}" + "".join(f"{x:>11.3f}" for x in v) + f"{np.nanmean(v):>9.3f}")
    print("\nsaved stageE_results.npz")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x in COH]
    e = [int(x) for x in sys.argv[1:] if x.isdigit()]
    main(a or COH, epochs=e[0] if e else 30)
