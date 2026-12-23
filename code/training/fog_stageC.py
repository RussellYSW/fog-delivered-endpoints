"""STAGE C -- the gait-arrest detector: escaping H = p*T by changing the question.

The label-horizon bound H = p*T applies to a MAJORITY-VOTE window label: the detector
cannot say "freezing" until the trailing window is p-full of freezing.  But that is a
property of the *label*, not of the physiology.

A freeze is, mechanically, an arrest of the step cycle.  So ask instead:
    "this person's own next step was due by now -- and it did not arrive."
The horizon of that question is ONE STEP INTERVAL (~0.5-0.7 s), not p*T.

Causal, per-patient-adaptive, self-supervised features computed at 1 Hz:
    overdue     (t - t_last_step) / this subject's own running median step interval
    fi          freeze index: band power 3-8 Hz / 0.5-3 Hz over the last 2 s
    fi_fast     same over the last 1 s
    energy      variance of |acc| over the last 1 s  (separates a freeze from sitting)
    walk_ctx    fraction of the last 10 s that contained detected steps  (context)
    cad_ratio   cadence over the last 3 s / cadence over the last 20 s
    e_drop      short-term energy / long-term energy
Step detection needs no freezing labels, so all per-patient adaptation is label-free.

Run:  python fog_stageC.py [cohort ...]
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import sys, time
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import fog_common as F

FS = 64
HOP = 64                 # 1 s decision rate, matching the embedding grid
BUDGET = 10.0
MIN_FOG_WIN = 15


def loaders():
    sys.path.insert(0, F.CODE)
    from extract_anticip_multi import LOADERS
    from rec_extra import LOADERS3
    return {**LOADERS, **LOADERS3}


# --------------------------------------------------------------------------- #
# causal signal processing
# --------------------------------------------------------------------------- #
def causal_bp(x, lo, hi):
    sos = butter(2, [lo, hi], btype="band", fs=FS, output="sos")
    zi = sosfilt_zi(sos) * x[0]
    y, _ = sosfilt(sos, x, zi=zi)
    return y


def detect_steps(mag):
    """Causal step detection on the acceleration magnitude: peaks of the 0.5-3 Hz band
    above an adaptive running RMS, with a 0.25 s refractory."""
    g = causal_bp(mag, 0.5, 3.0)
    # running RMS over ~4 s, causal
    w = 4 * FS
    cs = np.concatenate([[0.0], np.cumsum(g ** 2)])
    lo = np.clip(np.arange(len(g)) - w + 1, 0, None)
    hi = np.arange(len(g)) + 1
    rms = np.sqrt((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)) + 1e-9
    thr = 0.6 * rms
    steps = []
    refr = int(0.25 * FS)
    last = -10 ** 9
    for i in range(1, len(g) - 1):
        if g[i] > thr[i] and g[i] >= g[i - 1] and g[i] > g[i + 1] and (i - last) > refr:
            steps.append(i)
            last = i
    return np.array(steps, int)


def band_power(x, lo, hi, n):
    """Power in [lo,hi] Hz of the last n samples, evaluated at every sample (causal)."""
    b = causal_bp(x, lo, hi) ** 2
    cs = np.concatenate([[0.0], np.cumsum(b)])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return (cs[z] - cs[a]) / np.maximum(z - a, 1)


def running_var(x, n):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x ** 2)])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    k = np.maximum(z - a, 1)
    m = (cs[z] - cs[a]) / k
    return np.maximum((cs2[z] - cs2[a]) / k - m ** 2, 0.0)


def features(acc):
    """acc [N,3] @64 Hz -> feat [N, D] causal, one row per sample."""
    mag = np.linalg.norm(acc, axis=1).astype(float)
    mag = mag - np.mean(mag[:min(len(mag), 2 * FS)])
    steps = detect_steps(mag)

    N = len(mag)
    t_last = np.full(N, -1e9)
    med_iv = np.full(N, 0.6)          # default step interval (s)
    if len(steps) > 1:
        ivs = np.diff(steps) / FS
        j = 0
        buf = []
        cur_last, cur_med = -1e9, 0.6
        for i in range(N):
            while j < len(steps) and steps[j] <= i:
                if j > 0:
                    buf.append(ivs[j - 1])
                    if len(buf) > 8:
                        buf.pop(0)
                    cur_med = float(np.median(buf))
                cur_last = steps[j] / FS
                j += 1
            t_last[i] = cur_last
            med_iv[i] = np.clip(cur_med, 0.3, 1.5)
    t = np.arange(N) / FS
    overdue = np.clip((t - t_last) / med_iv, 0, 20)

    p_frz = band_power(mag, 3.0, 8.0, 2 * FS)
    p_loc = band_power(mag, 0.5, 3.0, 2 * FS)
    fi = p_frz / (p_loc + 1e-9)
    p_frz1 = band_power(mag, 3.0, 8.0, 1 * FS)
    p_loc1 = band_power(mag, 0.5, 3.0, 1 * FS)
    fi_fast = p_frz1 / (p_loc1 + 1e-9)

    e1 = running_var(mag, 1 * FS)
    e20 = running_var(mag, 20 * FS)
    e_drop = e1 / (e20 + 1e-9)

    stepmask = np.zeros(N, np.float32)
    stepmask[steps] = 1.0
    cs = np.concatenate([[0.0], np.cumsum(stepmask)])

    def rate(n):
        a = np.clip(np.arange(N) - n + 1, 0, None)
        z = np.arange(N) + 1
        return (cs[z] - cs[a]) / (np.maximum(z - a, 1) / FS)

    cad3, cad20 = rate(3 * FS), rate(20 * FS)
    walk_ctx = (rate(10 * FS) > 0.5).astype(np.float32)
    cad_ratio = cad3 / (cad20 + 1e-3)

    return np.stack([overdue, np.log1p(fi), np.log1p(fi_fast), np.log1p(e1),
                     np.log1p(e_drop), cad3, cad20, cad_ratio, walk_ctx,
                     np.log1p(p_frz1)], 1).astype(np.float32)


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build(cohort, tau_lab=4.0):
    L = loaders()[cohort]
    seqs = []
    for R in L():
        acc, lab, subj = np.asarray(R["acc"], float), np.asarray(R["lab"]).astype(int), R["subj"]
        n = min(len(acc), len(lab))
        acc, lab = acc[:n], lab[:n]
        if n < 20 * FS:
            continue
        # 12 of 106 FoG-STAR recordings carry NaN stretches in the public release.
        # Interpolate short gaps; drop the recording if more than 2% is missing.
        bad = ~np.isfinite(acc)
        if bad.any():
            if bad.any(1).mean() > 0.02:
                continue
            for j in range(acc.shape[1]):
                m = ~np.isfinite(acc[:, j])
                if m.any():
                    acc[m, j] = np.interp(np.flatnonzero(m), np.flatnonzero(~m),
                                          acc[~m, j])
            if not np.isfinite(acc).all():
                continue
        Ftr = features(acc)
        idx = np.arange(8 * FS - 1, n, HOP)      # window-end grid, same as the embeddings
        if len(idx) < 5:
            continue
        t = idx / FS
        ivs = F.episodes(lab)
        y_maj = np.array([1 if lab[max(i - 8 * FS + 1, 0):i + 1].mean() >= 0.5 else 0
                          for i in idx], np.int8)
        y_on = np.zeros(len(idx), np.int8)
        drop = np.zeros(len(idx), bool)
        infog = np.zeros(len(idx), bool)
        for a, b in ivs:
            y_on[(t >= a) & (t <= a + tau_lab)] = 1
            drop |= (t > a + tau_lab) & (t <= a + tau_lab + 3.0)
            drop |= (t >= a - 3.0) & (t < a)
            infog |= (t >= a) & (t <= b)
        drop |= infog & (y_on == 0)
        rec_h = n / FS / 3600
        fog_h = sum(b - a for a, b in ivs) / 3600
        seqs.append(dict(subj=subj, t=t, X=Ftr[idx], y_maj=y_maj, y_on=y_on,
                         drop=drop, ivs=ivs, nonfog_h=max(rec_h - fog_h, 0.0)))
    return seqs


def loso(seqs, target="y_on"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cnt = {}
    for s in seqs:
        cnt[s["subj"]] = cnt.get(s["subj"], 0) + int(s["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= MIN_FOG_WIN]
    bundles = []
    for te in subs:
        tr = [s for s in seqs if s["subj"] != te and s["subj"] in subs]
        ts = [s for s in seqs if s["subj"] == te]
        if not tr or not ts:
            continue
        Xtr = np.concatenate([s["X"] for s in tr])
        ytr = np.concatenate([s[target] for s in tr])
        keep = ~np.concatenate([s["drop"] for s in tr])
        Xtr, ytr = Xtr[keep], ytr[keep]
        if ytr.sum() < 5:
            continue
        w = np.where(ytr > 0, (len(ytr) - ytr.sum()) / max(ytr.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                             max_leaf_nodes=31, l2_regularization=1.0,
                                             random_state=0)
        clf.fit(Xtr, ytr, sample_weight=w)
        recl = [dict(t=s["t"], sc=clf.predict_proba(s["X"])[:, 1], ivs=s["ivs"],
                     nonfog_h=s["nonfog_h"]) for s in ts]
        bundles.append(recl)
    return bundles, subs


def calibrate(bundles, mode="rank"):
    if mode == "none":
        return bundles
    out = []
    for recl in bundles:
        pooled = np.concatenate([r["sc"] for r in recl])
        srt = np.sort(pooled)
        out.append([dict(r, sc=np.searchsorted(srt, r["sc"], "left") /
                         max(len(srt) - 1, 1)) for r in recl])
    return out


def evaluate(bundles, tols=(2.0, 4.0), budget=BUDGET):
    pooled = np.sort(np.concatenate([r["sc"] for recl in bundles for r in recl]))
    alphas = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 200),
                                       np.linspace(0.5, 1.0, 20)]))
    grid = np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in alphas])
    out = {}
    for tol in tols:
        rows = [F.score_bundle(bundles, th, tol=tol, guard_post=F.WIN_S) for th in grid]
        fr = {k: np.array([r[k] for r in rows]) for k in
              ("recall", "timely", "fa", "burden", "lat")}
        ok = (fr["fa"] <= budget) & (fr["burden"] <= 0.5) & np.isfinite(fr["timely"])
        out[tol] = float(np.nanmax(fr["timely"][ok])) if ok.any() else np.nan
        if tol == tols[0]:
            out["recall"] = float(np.nanmax(fr["recall"][ok])) if ok.any() else np.nan
            i = np.where(ok)[0][int(np.nanargmax(fr["recall"][ok]))] if ok.any() else 0
            out["lat"] = float(fr["lat"][i]) if ok.any() else np.nan
    return out


def main(cohorts):
    allr = {}
    for c in cohorts:
        t0 = time.time()
        print(f"\n{'='*100}\n==== {F.NAME[c]} ====", flush=True)
        try:
            seqs = build(c)
        except Exception as e:
            print(f"  SKIP ({type(e).__name__}: {e})", flush=True)
            continue
        if not seqs:
            print("  no recordings", flush=True)
            continue
        print(f"  recordings={len(seqs)}  onset-positive windows="
              f"{sum(int(s['y_on'].sum()) for s in seqs)}  ({time.time()-t0:.0f}s)", flush=True)
        row = {}
        for tgt, nm in [("y_on", "C1 gait-arrest, onset label"),
                        ("y_maj", "C2 gait-arrest, majority label")]:
            b, subs = loso(seqs, tgt)
            if not b:
                continue
            raw = evaluate(b)
            cal = evaluate(calibrate(b))
            row[nm] = dict(raw=raw, cal=cal, n_subj=len(b))
            print(f"  {nm:32} timely@2s={max(raw[2.0],cal[2.0]):.3f}  "
                  f"timely@4s={max(raw[4.0],cal[4.0]):.3f}  "
                  f"monitor recall={max(raw['recall'],cal['recall']):.3f}  "
                  f"lat={raw['lat']:.0f}s  n={len(b)}   [{time.time()-t0:.0f}s]", flush=True)
        allr[c] = row
        np.savez(os.path.join(F.CODE, "stageC_results.npz"), res=np.array(allr, dtype=object))

    print(f"\n\n{'='*110}\nSTAGE C SUMMARY -- timely recall at FA <= 10/h\n{'='*110}")
    for tol in (2.0, 4.0):
        print(f"\n--- tolerance {tol:.0f} s ---")
        hdr = f"{'variant':<34}" + "".join(f"{F.NAME[c]:>11}" for c in cohorts) + f"{'mean':>9}"
        print(hdr); print("-" * len(hdr))
        for nm in ["C1 gait-arrest, onset label", "C2 gait-arrest, majority label"]:
            vals = [max(allr.get(c, {}).get(nm, {}).get("raw", {}).get(tol, np.nan),
                        allr.get(c, {}).get(nm, {}).get("cal", {}).get(tol, np.nan))
                    if nm in allr.get(c, {}) else np.nan for c in cohorts]
            print(f"{nm:<34}" + "".join(f"{v:>11.3f}" for v in vals) +
                  f"{np.nanmean(vals):>9.3f}")
    print("\nsaved stageC_results.npz")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a in F.COHORTS]
    main(args or F.COHORTS)
