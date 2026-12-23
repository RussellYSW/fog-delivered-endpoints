"""STAGE B -- can a cue fire 2-4 s after onset at <= 10 false alarms/hour?

The paper's label-horizon argument (H = p*T) binds a MEMORYLESS detector: the only
input is the trailing window, so specificity and latency must be bought with the same
evidence.  Stage B tests whether that coupling can be broken.

Key idea: at the instant a freeze begins, the detector already possesses the preceding
30-60 s for free.  Context (what was this person doing, what is their own gait baseline)
can supply specificity at ZERO latency cost; only the trigger needs to be fast.

Variants (all causal, all on the same frozen MOMENT embeddings, 1 s decision rate):
  B0  majority label, memoryless MLP                        <- the paper
  B1  onset-aligned label, memoryless MLP                   <- paper's p-sweep, roughly
  B2  onset label + baseline-deviation features             <- explicit context/trigger split
  B3  onset label + causal dilated TCN (31 s receptive fld) <- learned context
  B4  B3 trained with a low-FPR partial-AUC loss            <- optimise the right ROC region
post-hoc on the best scores:
  C1  per-subject calibration (unsupervised)
  C2  CUSUM sequential change detection (Page/Lorden optimal quickest detection)

Reported: timely recall at tolerance 2 s and 4 s under FA <= 10/h.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import sys, time
import numpy as np
import torch
import torch.nn as nn
import fog_common as F

DEV = F.DEV
MIN_FOG_WIN = 15
TAU_LAB = 4.0        # a window is an "onset" positive if it ends 0..TAU_LAB s after onset
GUARD = 3.0          # windows just outside the positive band are dropped, not used as negatives
CTX = 32             # context length (s) for B2/B3
BUDGET = 10.0


# --------------------------------------------------------------------------- #
# sequence assembly: one entry per recording, in time order
# --------------------------------------------------------------------------- #
def make_seqs(cohort):
    d = F.load(cohort)
    feat, subj, rid, t_end, recs = d["feat"], d["subj"], d["rid"], d["t_end"], d["recs"]
    y_maj = d["y"]
    seqs = []
    for r, (s, lab) in recs.items():
        sel = np.where(rid == r)[0]
        if len(sel) < 4:
            continue
        o = np.argsort(t_end[sel])
        sel = sel[o]
        t = t_end[sel]
        ivs = F.episodes(lab)
        ons = np.array([a for a, _ in ivs])
        infog = np.zeros(len(t), bool)
        for a, b in ivs:
            infog |= (t >= a) & (t <= b)
        # onset-aligned target: window ends 0..TAU_LAB s after some onset
        y_on = np.zeros(len(t), np.int8)
        drop = np.zeros(len(t), bool)
        for a in ons:
            y_on[(t >= a) & (t <= a + TAU_LAB)] = 1
            drop |= (t > a + TAU_LAB) & (t <= a + TAU_LAB + GUARD)
            drop |= (t >= a - GUARD) & (t < a)
        drop |= infog & (y_on == 0)      # already-frozen windows are neither onset nor clean negative
        rec_h = len(lab) / F.FS / 3600
        fog_h = sum(b - a for a, b in ivs) / 3600
        seqs.append(dict(subj=s, rid=r, t=t, X=feat[sel], y_maj=y_maj[sel],
                         y_on=y_on, drop=drop, ivs=ivs,
                         nonfog_h=max(rec_h - fog_h, 0.0)))
    return seqs


def baseline_deviation(X, ctx=CTX, short=3):
    """[T,512] -> [T, 512*3]: the window itself, its deviation from the subject's own
    recent (causal) baseline, and a short causal average.  Cheap, explicit version of
    'context for specificity, recent signal for trigger'."""
    T = len(X)
    cs = np.cumsum(np.vstack([np.zeros((1, X.shape[1]), np.float32), X]), 0)

    def causal_mean(k, lag):
        lo = np.clip(np.arange(T) - lag - k + 1, 0, None)
        hi = np.clip(np.arange(T) - lag + 1, 0, None)
        n = np.maximum(hi - lo, 1)[:, None]
        return (cs[hi] - cs[lo]) / n

    base = causal_mean(ctx, short)        # 32 s baseline, excluding the last 3 s
    shortm = causal_mean(short, 0)        # last 3 s
    return np.concatenate([X, X - base, shortm - base], 1).astype(np.float32)


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(s, d, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(),
                              nn.Dropout(0.3), nn.Linear(h, 1))

    def forward(s, x):
        return s.net(x).squeeze(-1)


class CausalTCN(nn.Module):
    """Causal dilated temporal conv net over the embedding sequence.
    dilations 1,2,4,8 with k=3 -> receptive field 31 steps = 31 s of context,
    while the decision at step t still uses only t and its past."""
    def __init__(s, d=512, h=128, dil=(1, 2, 4, 8)):
        super().__init__()
        s.inp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        s.convs = nn.ModuleList([nn.Conv1d(h, 2 * h, 3, dilation=v) for v in dil])
        s.dil = dil
        s.norms = nn.ModuleList([nn.GroupNorm(1, h) for _ in dil])
        s.drop = nn.Dropout(0.2)
        s.out = nn.Linear(h, 1)

    def forward(s, x, mask=None):            # x [B,T,d]
        z = s.inp(x).transpose(1, 2)         # [B,h,T]
        for cv, nm, v in zip(s.convs, s.norms, s.dil):
            r = torch.nn.functional.pad(z, (2 * v, 0))
            a, b = cv(r).chunk(2, 1)
            z = nm(z + s.drop(torch.tanh(a) * torch.sigmoid(b)))
        return s.out(z.transpose(1, 2)).squeeze(-1)   # [B,T]


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def bce_loss(logit, y, pw):
    return nn.functional.binary_cross_entropy_with_logits(
        logit, y, pos_weight=pw)


def pauc_loss(logit, y, fpr_max=0.02, gamma=2.0):
    pos, neg = logit[y > 0], logit[y == 0]
    if len(pos) < 2 or len(neg) < 16:
        return nn.functional.binary_cross_entropy_with_logits(logit, y)
    k = max(int(len(neg) * fpr_max), 8)
    hard = torch.topk(neg, k).values
    d = pos.unsqueeze(1) - hard.unsqueeze(0)
    return nn.functional.softplus(-gamma * d).mean() / gamma


# --------------------------------------------------------------------------- #
# training / inference per variant
# --------------------------------------------------------------------------- #
def pad_batch(seqs, key="X"):
    T = max(len(s["t"]) for s in seqs)
    B, D = len(seqs), seqs[0][key].shape[1]
    X = np.zeros((B, T, D), np.float32)
    M = np.zeros((B, T), bool)
    for i, s in enumerate(seqs):
        n = len(s["t"])
        X[i, :n] = s[key]
        M[i, :n] = True
    return X, M


def run_variant(seqs, subs, variant, epochs=40, seed=0):
    """LOSO.  Returns bundles (per held-out subject, list of per-recording dicts)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    seq_mode = variant in ("B3", "B4")
    feat_key = "Xd" if variant == "B2" else "X"
    if variant == "B2":
        for s in seqs:
            if "Xd" not in s:
                s["Xd"] = baseline_deviation(s["X"])
    ykey = "y_maj" if variant == "B0" else "y_on"
    bundles = []
    for te in subs:
        tr = [s for s in seqs if s["subj"] != te and s["subj"] in subs]
        ts = [s for s in seqs if s["subj"] == te]
        if not ts or not tr:
            continue
        ytr = np.concatenate([s[ykey] for s in tr])
        if ytr.sum() < 5:
            continue
        Xtr_all = np.concatenate([s[feat_key] for s in tr])
        mu, sd = Xtr_all.mean(0), Xtr_all.std(0) + 1e-6
        D = Xtr_all.shape[1]

        if not seq_mode:
            keep = ~np.concatenate([s["drop"] for s in tr]) if variant != "B0" else \
                np.ones(len(ytr), bool)
            X = torch.tensor((Xtr_all[keep] - mu) / sd).to(DEV)
            Y = torch.tensor(ytr[keep].astype(np.float32)).to(DEV)
            if Y.sum() < 3:
                continue
            m = MLP(D).to(DEV)
            opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
            pw = torch.tensor([(len(Y) - Y.sum()) / max(float(Y.sum()), 1.0)]).to(DEV)
            m.train()
            for _ in range(epochs):
                p = torch.randperm(len(Y), device=DEV)
                for i in range(0, len(Y), 8192):
                    idx = p[i:i + 8192]
                    opt.zero_grad()
                    bce_loss(m(X[idx]), Y[idx], pw).backward()
                    opt.step()
            m.eval()
            infer = lambda A: torch.sigmoid(m(torch.tensor((A - mu) / sd).to(DEV))
                                            ).detach().cpu().numpy()
        else:
            m = CausalTCN(D).to(DEV)
            opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
            npos = float(ytr.sum())
            pw = torch.tensor([(len(ytr) - npos) / max(npos, 1.0)]).to(DEV)
            order = np.arange(len(tr))
            m.train()
            for ep in range(epochs):
                np.random.shuffle(order)
                for i in range(0, len(order), 16):
                    grp = [tr[j] for j in order[i:i + 16]]
                    Xb, Mb = pad_batch(grp, feat_key)
                    Xb = (Xb - mu) / sd
                    Yb, _ = pad_batch([{**g, "_y": g[ykey][:, None].astype(np.float32),
                                        "t": g["t"]} for g in grp], "_y")
                    Db, _ = pad_batch([{**g, "_d": g["drop"][:, None].astype(np.float32),
                                        "t": g["t"]} for g in grp], "_d")
                    xb = torch.tensor(Xb).to(DEV)
                    yb = torch.tensor(Yb[..., 0]).to(DEV)
                    mb = torch.tensor(Mb & (Db[..., 0] < 0.5)).to(DEV)
                    opt.zero_grad()
                    o = m(xb)
                    if mb.sum() < 8:
                        continue
                    if variant == "B4":
                        l = pauc_loss(o[mb], yb[mb])
                    else:
                        l = bce_loss(o[mb], yb[mb], pw)
                    l.backward()
                    opt.step()
            m.eval()

            @torch.no_grad()
            def infer(A):
                x = torch.tensor(((A - mu) / sd)[None]).to(DEV)
                return torch.sigmoid(m(x))[0].cpu().numpy()

        recl = []
        for s in ts:
            sc = infer(s[feat_key])
            recl.append(dict(t=s["t"], sc=np.asarray(sc, float), ivs=s["ivs"],
                             nonfog_h=s["nonfog_h"]))
        if recl:
            bundles.append(recl)
    return bundles


# --------------------------------------------------------------------------- #
# post-hoc: per-subject calibration + CUSUM
# --------------------------------------------------------------------------- #
def calibrate(bundles, mode="rank"):
    """Per-subject score normalisation using only that subject's own UNLABELLED scores.
    'rank'    -> within-subject empirical CDF: a global threshold then means
                 'alarm on the top alpha% of THIS person's own time', which equalises
                 the alarm budget across subjects.
    'robustz' -> (s - median)/MAD; fragile when a subject rarely freezes (MAD is the
                 noise floor), which is why it degrades the pooled sweep."""
    if mode == "none":
        return bundles
    out = []
    for recl in bundles:
        pooled = np.concatenate([r["sc"] for r in recl])
        if mode == "rank":
            srt = np.sort(pooled)
            f = lambda s: np.searchsorted(srt, s, "left") / max(len(srt) - 1, 1)
        else:
            med = np.median(pooled)
            mad = np.median(np.abs(pooled - med)) + 1e-9
            f = lambda s: (s - med) / (1.4826 * mad)
        out.append([dict(r, sc=f(r["sc"])) for r in recl])
    return out


def cusum_transform(bundles, k):
    """Page's CUSUM on the calibrated score: S_t = max(0, S_{t-1} + (z_t - k)).
    Thresholding S_t is the quickest-change detector: it minimises worst-case
    expected detection delay for a given mean time between false alarms."""
    out = []
    for recl in bundles:
        nb = []
        for r in recl:
            z = r["sc"]
            S = np.zeros(len(z))
            acc = 0.0
            for i, v in enumerate(z):
                acc = max(0.0, acc + (v - k))
                S[i] = acc
            nb.append(dict(r, sc=S))
        out.append(nb)
    return out


def evaluate(bundles, tols=(2.0, 4.0), budget=BUDGET, n_of_m=(1, 1), refr=0.0):
    pooled = np.sort(np.concatenate([r["sc"] for recl in bundles for r in recl]))
    alphas = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 200),
                                       np.linspace(0.5, 1.0, 20)]))
    grid = np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in alphas])
    res = {}
    for tol in tols:
        rows = [F.score_bundle(bundles, t, tol=tol, guard_post=F.WIN_S,
                               n_of_m=n_of_m, refractory=refr) for t in grid]
        fr = dict(thr=grid, **{k: np.array([r[k] for r in rows])
                               for k in ("recall", "timely", "fa", "burden", "lat")})
        ok = (fr["fa"] <= budget) & (fr["burden"] <= 0.5) & np.isfinite(fr["timely"])
        res[tol] = float(np.nanmax(fr["timely"][ok])) if ok.any() else np.nan
        if tol == tols[0]:
            res["recall"] = (float(np.nanmax(fr["recall"][ok])) if ok.any() else np.nan)
    return res


VARIANTS = ["B0", "B1", "B2", "B3", "B4"]


def run(cohorts=None, epochs=40):
    cohorts = cohorts or F.COHORTS
    allres = {}
    for c in cohorts:
        t0 = time.time()
        print(f"\n{'='*100}\n==== {F.NAME[c]} ====", flush=True)
        seqs = make_seqs(c)
        cnt = {}
        for s in seqs:
            cnt[s["subj"]] = cnt.get(s["subj"], 0) + int(s["y_maj"].sum())
        subs = [k for k, v in cnt.items() if v >= MIN_FOG_WIN]
        n_on = sum(int(s["y_on"].sum()) for s in seqs)
        print(f"  recordings={len(seqs)} subjects={len(subs)} onset-positive windows={n_on}",
              flush=True)
        res_c = {}
        best_b, best_v = None, -1
        for v in VARIANTS:
            b = run_variant(seqs, subs, v, epochs=epochs)
            if not b:
                continue
            raw = evaluate(b)
            rnk = evaluate(calibrate(b, "rank"))
            rbz = evaluate(calibrate(b, "robustz"))
            cal = max((rnk, rbz), key=lambda r: (r[4.0] if r[4.0] == r[4.0] else -1))
            res_c[v] = dict(raw=raw, rank=rnk, robustz=rbz, cal=cal)
            print(f"  {v}: timely@4s raw={raw[4.0]:.3f} rank={rnk[4.0]:.3f} "
                  f"robustz={rbz[4.0]:.3f} | timely@2s best={cal[2.0]:.3f} | "
                  f"monitor recall={cal['recall']:.3f}   [{time.time()-t0:.0f}s]", flush=True)
            score = max([r[4.0] for r in (raw, rnk, rbz) if r[4.0] == r[4.0]] or [-1])
            if score > best_v:
                best_v, best_b = score, b
        if best_b is not None:
            cb = calibrate(best_b, "robustz")     # CUSUM needs an additive score scale
            for k in (0.5, 1.0, 2.0):
                cu = evaluate(cusum_transform(cb, k))
                res_c[f"CUSUM k={k}"] = dict(cal=cu)
                print(f"  CUSUM k={k}: timely@2s={cu[2.0]:.3f}  timely@4s={cu[4.0]:.3f}  "
                      f"monitor recall={cu['recall']:.3f}", flush=True)
        allres[c] = res_c
        np.savez(os.path.join(F.CODE, "stageB_results.npz"), res=np.array(allres, dtype=object))

    print(f"\n\n{'='*110}\nSTAGE B SUMMARY -- timely recall at FA <= 10/h "
          f"(per-subject calibrated)\n{'='*110}")
    for tol in (2.0, 4.0):
        print(f"\n--- tolerance {tol:.0f} s ---")
        hdr = f"{'variant':<14}" + "".join(f"{F.NAME[c]:>11}" for c in cohorts) + f"{'mean':>9}"
        print(hdr); print("-" * len(hdr))
        keys = VARIANTS + [k for k in allres[cohorts[0]] if k.startswith("CUSUM")]
        for v in keys:
            vals = [allres[c].get(v, {}).get("cal", {}).get(tol, np.nan) for c in cohorts]
            print(f"{v:<14}" + "".join(f"{x:>11.3f}" for x in vals) +
                  f"{np.nanmean(vals):>9.3f}")
    print("\nsaved stageB_results.npz")


if __name__ == "__main__":
    args = sys.argv[1:]
    run(cohorts=[a for a in args if a in F.COHORTS] or None,
        epochs=int([a for a in args if a.isdigit()][0]) if any(a.isdigit() for a in args) else 40)
