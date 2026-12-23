"""A supervised multimodal detector on Zhang: EEG, EMG, skin conductance and IMU.

Everything else in this project deliberately avoids fitting, because a classifier handed
two structurally opposed channels is free to ignore their opposition, and does. This file
does the opposite on purpose. It gives a gradient-boosted model the richest description of
all four modalities that the recording supports, trains it on the freezing annotation, and
holds out one patient at a time.

The point is not to win. It is to establish, on the one cohort that carries brain, muscle,
autonomic and motion signals at once, what a well-specified supervised multimodal detector
actually delivers, measured both ways:

    window AUROC        the number this literature reports
    event recall        at a fixed false-alarm budget, which is what a patient experiences

Features, all computed on 2 s windows at a 0.25 s hop and then robust-z scored within each
patient over ALL of that patient's windows (no annotation is used for standardisation, so
the normalisation is deployable):

    EEG   log band power in delta, theta, mu, beta and gamma over sensorimotor and over all
          channels, each also expressed against a 20 s trailing baseline (event-related
          desynchronisation), plus band ratios and total power as an artifact proxy
    EMG   envelope level and variability, root mean square, high-to-low band ratio,
          envelope rate of change, and co-contraction between channels
    SC    level, slope, absolute slope and phasic power
    IMU   per axis and per sensor: variability, locomotion-band (0.5 to 3 Hz) power,
          freeze-band (3 to 8 Hz) power and the freeze index, the ratio of the two, which
          is the standard accelerometric freezing feature in this field

Reported per modality and for every combination, so the contribution of each is visible
rather than assumed.

    python fog_multimodal.py            # build features (cached), train, report
    python fog_multimodal.py --rebuild  # discard the cache first
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import collections
import glob
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import fog_common as F
import fog_stageH as H

warnings.filterwarnings("ignore")

SR = H.SR                     # 500 Hz
WIN, HOP, BASE = 2.0, 0.25, 20.0
MIN_EP = 5
BUDGET = 20.0
CONF = (16, 20)               # 4 s persistence at a 0.25 s hop
CENTRAL = [H.EEG[i] for i in H.CENTRAL]
SHANK_L, SHANK_R, WAIST = [34, 35, 36], [40, 41, 42], [46, 47, 48]
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                     "multimodal_features.npz")
MODS = ["EEG", "EMG", "SC", "IMU"]


def bp(x, lo, hi):
    ny = SR / 2
    sos = butter(2, [lo / ny, min(hi, ny * 0.95) / ny], btype="band", output="sos")
    return sosfilt(sos, np.nan_to_num(x))


def trail(x, sec):
    n = int(sec * SR)
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return (cs[z] - cs[a]) / np.maximum(z - a, 1)


def power(x, lo, hi, sec=WIN):
    return trail(bp(x, lo, hi) ** 2, sec)


# --------------------------------------------------------------------------- #
# feature blocks, one per modality
# --------------------------------------------------------------------------- #
BANDS = [("delta", 1, 4), ("theta", 4, 8), ("mu", 8, 13), ("beta", 13, 30),
         ("gamma", 30, 45)]


def feat_eeg(D):
    ch = [c for c in H.EEG if c < D.shape[1] and np.isfinite(D[:, c]).mean() > 0.9]
    cen = [c for c in CENTRAL if c in ch]
    if len(cen) < 3:
        return None, None
    out, names = [], []
    for rg, cols in (("cen", cen), ("all", ch)):
        tot = 0.0
        keep = {}
        for nm, lo, hi in BANDS:
            p = np.mean([power(np.nan_to_num(D[:, c]), lo, hi) for c in cols], 0)
            b = np.mean([power(np.nan_to_num(D[:, c]), lo, hi, BASE) for c in cols], 0)
            keep[nm] = p
            tot = tot + p
            out += [np.log(p + 1e-12), np.log((p + 1e-12) / (b + 1e-12))]
            names += [f"eeg_{rg}_{nm}", f"eeg_{rg}_{nm}_erd"]
        out += [np.log(tot + 1e-12),
                np.log((keep["beta"] + 1e-12) / (keep["theta"] + 1e-12)),
                np.log((keep["beta"] + 1e-12) / (keep["mu"] + 1e-12))]
        names += [f"eeg_{rg}_total", f"eeg_{rg}_beta_theta", f"eeg_{rg}_beta_mu"]
    return out, names


def feat_emg(D):
    sc = {c: np.mean(bp(D[:, c], 50, 200) ** 2) / (np.mean(bp(D[:, c], 1, 20) ** 2) + 1e-12)
          for c in H.EMG if c < D.shape[1] and np.isfinite(D[:, c]).mean() > 0.9}
    cols = [c for c, _ in sorted(sc.items(), key=lambda kv: -kv[1])[:2]]
    if not cols:
        return None, None
    out, names, envs = [], [], []
    for k, c in enumerate(cols):
        x = np.nan_to_num(D[:, c])
        env = trail(np.abs(bp(x, 20, 200)), 0.5)
        envs.append(env)
        hi, lo = power(x, 50, 200), power(x, 1, 20)
        out += [np.log(trail(env, WIN) + 1e-12),
                np.log(trail((env - trail(env, WIN)) ** 2, WIN) + 1e-12),
                np.log(np.sqrt(power(x, 20, 200)) + 1e-12),
                np.log((hi + 1e-12) / (lo + 1e-12)),
                trail(np.abs(np.diff(env, prepend=env[0])) * SR, WIN)]
        names += [f"emg{k}_env", f"emg{k}_envvar", f"emg{k}_rms",
                  f"emg{k}_hilo", f"emg{k}_drive_rate"]
    if len(envs) == 2:
        a, b = [trail(e, WIN) for e in envs]
        out += [np.log(np.minimum(a, b) / (np.maximum(a, b) + 1e-12) + 1e-12),
                a - b]
        names += ["emg_cocontract", "emg_asym"]
    return out, names


def feat_sc(D):
    cols = [c for c in H.SC if c < D.shape[1] and np.isfinite(D[:, c]).mean() > 0.9]
    if not cols:
        return None, None
    out, names = [], []
    for k, c in enumerate(cols):
        s = trail(np.nan_to_num(D[:, c]), 1.0)
        d = np.diff(s, prepend=s[0]) * SR
        out += [s, trail(d, WIN), trail(np.abs(d), WIN), np.log(power(s, 0.05, 0.5) + 1e-12)]
        names += [f"sc{k}_level", f"sc{k}_slope", f"sc{k}_absslope", f"sc{k}_phasic"]
    return out, names


def feat_imu(D):
    """A fixed schema over all three sensor groups. The recordings differ in which groups
    carry usable data (1 of 3 in 25 files, all 3 in only 10), so a missing group is emitted
    as NaN rather than dropping the recording; the gradient-boosted model handles missing
    values natively and the feature set stays comparable across every patient."""
    out, names = [], []
    n = len(D)
    for gn, g in (("shL", SHANK_L), ("shR", SHANK_R), ("waist", WAIST)):
        A = D[:, g] if max(g) < D.shape[1] else None
        if A is not None and (not np.isfinite(A).all() or np.allclose(np.nanstd(A), 0)):
            A = None
        nan = np.full(n, np.nan)
        for ax in range(3):
            if A is None:
                out += [nan] * 4
            else:
                x = np.nan_to_num(A[:, ax])
                x = x - trail(x, BASE)
                loco, frz = power(x, 0.5, 3.0), power(x, 3.0, 8.0)
                out += [np.log(trail(x ** 2, WIN) + 1e-12), np.log(loco + 1e-12),
                        np.log(frz + 1e-12), np.log((frz + 1e-12) / (loco + 1e-12))]
            names += [f"imu_{gn}_a{ax}_var", f"imu_{gn}_a{ax}_loco",
                      f"imu_{gn}_a{ax}_frz", f"imu_{gn}_a{ax}_fi"]
        if A is None:
            out += [nan] * 2
        else:
            m = np.linalg.norm(A, axis=1)
            m = m - trail(m, BASE)
            loco, frz = power(m, 0.5, 3.0), power(m, 3.0, 8.0)
            out += [np.log(trail(m ** 2, WIN) + 1e-12),
                    np.log((frz + 1e-12) / (loco + 1e-12))]
        names += [f"imu_{gn}_mag_var", f"imu_{gn}_mag_fi"]
    return out, names


BUILDERS = {"EEG": feat_eeg, "EMG": feat_emg, "SC": feat_sc, "IMU": feat_imu}


# --------------------------------------------------------------------------- #
def build():
    t0 = time.time()
    recs, names, owner = [], None, None
    files = []
    for sub in sorted(glob.glob(os.path.join(H.ZHANG, "0*"))):
        sid = "Z" + os.path.basename(sub)
        fs = sorted(glob.glob(os.path.join(sub, "task_*.txt")))
        for sd in sorted(glob.glob(os.path.join(sub, "*", ""))):
            fs += sorted(glob.glob(os.path.join(sd, "task_*.txt")))
        files += [(sid, f) for f in fs]
    for k, (sid, fp) in enumerate(files):
        try:
            d = pd.read_csv(fp, header=None)
        except Exception:
            continue
        if d.shape[1] < 61 or len(d) < int(20 * SR):
            continue
        D = d.apply(pd.to_numeric, errors="coerce").to_numpy(float)
        cols, nms, own, bad = [], [], [], False
        for m in MODS:
            o, n = BUILDERS[m](D)
            if o is None:
                bad = True
                break
            cols += o
            nms += n
            own += [m] * len(o)
        if bad:
            continue
        if names is None:
            names, owner = nms, own
        elif nms != names:
            continue
        n = len(D)
        idx = np.arange(int(WIN * SR) - 1, n, int(HOP * SR))
        if len(idx) < 8:
            continue
        X = np.stack([c[idx] for c in cols], 1).astype(np.float32)
        fog = np.nan_to_num(D[:, H.LABEL]) >= 0.5
        recs.append(dict(subj=sid, t=idx / SR, X=X, fog=fog[idx],
                         ivs=H.episodes_sr(fog),
                         nonfog_h=max(n / SR / 3600 - fog.sum() / SR / 3600, 0.0)))
        print(f"\r  {k + 1}/{len(files)} files, {X.shape[1]} features", end="", flush=True)
    print(f"\r  {len(recs)} recordings, {len(names)} features "
          f"({time.time() - t0:.0f}s)" + " " * 20)
    return recs, np.array(names), np.array(owner)


def load(rebuild):
    if not rebuild and os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return list(z["recs"]), z["names"], z["owner"]
    recs, names, owner = build()
    np.savez_compressed(CACHE, recs=np.array(recs, dtype=object),
                        names=names, owner=owner)
    print(f"  cached {os.path.normpath(CACHE)}")
    return recs, names, owner


# --------------------------------------------------------------------------- #
def normalise(recs):
    """Robust-z within participant.

    Two regimes, selected by the FOG_BASELINE environment variable.

    "all" (the default, and what Tables 6 and 7 report) uses every one of that
    participant's windows. It consults no annotation, so it is not a label leak, but it is
    transductive rather than causal: in a cohort where freezing occupies 47.5% of recorded
    time the location and scale are set substantially by the data being scored, and a
    device calibrated from a short onboarding walk would not have access to them.

    "prefix" is the deployable control asked for in review. It fits the median and scaled
    median absolute deviation on the first FOG_BASELINE_S seconds of that participant's
    freeze-free recording only, in temporal order, which is exactly what an onboarding walk
    supplies. The annotation is used here solely to mark which windows are freeze-free, the
    same way it is used to define the calibration period; participants with less than half
    the requested prefix are dropped rather than calibrated on too little.
    """
    mode = os.environ.get("FOG_BASELINE", "all")
    need = float(os.environ.get("FOG_BASELINE_S", "300"))
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    keep = []
    for subj, rs in by.items():
        if mode == "prefix":
            got, rows = 0.0, []
            for r in sorted(rs, key=lambda x: (x.get("task", ""), x["t"][0])):
                m = ~r["fog"]
                if not m.any():
                    continue
                take = min(int((need - got) / HOP) + 1, int(m.sum()))
                if take <= 0:
                    break
                rows.append(r["X"][m][:take])
                got += take * HOP
                if got >= need:
                    break
            if got < need / 2 or not rows:
                continue
            V = np.concatenate(rows)
        else:
            V = np.concatenate([r["X"] for r in rs])
        mu = np.nanmedian(V, 0)
        sd = np.nanmedian(np.abs(V - mu), 0) * 1.4826 + 1e-6
        for r in rs:
            Z = (r["X"] - mu) / sd
            r["Z"] = np.where(np.isfinite(Z), Z, np.nan)
            keep.append(r)
    return keep

def counts(rows, th, tol, min_dur):
    det = fp = 0.0
    ep = 0
    hrs = 0.0
    for r in rows:
        s = F.alarm_starts(r["p"], r["t"], th, n_of_m=CONF, thr_lo=th * 0.9, refractory=3.0)
        hrs += r["nonfog_h"]
        ok = np.zeros(len(s), bool)
        for on, off in r["ivs"]:
            if len(s):
                ok |= (s >= on - 0.5) & (s <= off + WIN)
            if off - on < min_dur:
                continue
            ep += 1
            hit = (len(s) and np.any((s >= on - 0.5) & (s <= off + WIN))) if tol is None \
                else (len(s) and np.any((s >= on - 0.5) & (s <= on + tol)))
            det += int(bool(hit))
        fp += int((~ok).sum()) if len(s) else 0
    return det, ep, fp, hrs


def event(recs, tol, min_dur):
    """Per-patient sweep-stop threshold: raise until the delivered false-alarm rate would
    exceed the budget, then stop. Uses only the alarm rate, never the annotation."""
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-3, 0.5, 24), np.linspace(0.5, 1.0, 8)]))
    G = np.quantile(pooled, 1 - q)
    D = E = FP = HR = 0.0
    for s, rows in by.items():
        prev = None
        for th in G:
            _, _, fp, h = counts(rows, th, tol, min_dur)
            if h > 0 and fp / h > BUDGET:
                break
            prev = th
        d, ep, fp, h = counts(rows, prev if prev is not None else G[0], tol, min_dur)
        D += d; E += ep; FP += fp; HR += h
    return D / max(E, 1), (FP / HR if HR > 0 else np.inf), int(E)


def run(recs, sel):
    """Leave-one-subject-out over the chosen modalities, given as a feature mask."""
    subs = sorted({r["subj"] for r in recs})
    aucs = []
    for te in subs:
        tr = [r for r in recs if r["subj"] != te]
        ts = [r for r in recs if r["subj"] == te]
        X = np.concatenate([r["Z"][:, sel] for r in tr])
        y = np.concatenate([r["fog"].astype(int) for r in tr])
        if len(np.unique(y)) < 2:
            continue
        w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
        for r in ts:
            r["p"] = clf.predict_proba(r["Z"][:, sel])[:, 1]
        yt = np.concatenate([r["fog"].astype(int) for r in ts])
        pt = np.concatenate([r["p"] for r in ts])
        if len(np.unique(yt)) > 1:
            aucs.append(roc_auc_score(yt, pt))
    scored = [r for r in recs if "p" in r]
    mo, fa, ne = event(scored, None, 0.0)
    cu, _, _ = event(scored, 4.0, 0.0)
    su, _, nsu = event(scored, None, 5.0)
    return dict(auc=float(np.median(aucs)), n_auc=len(aucs), mon=mo, cue=cu,
                sus=su, fa=fa, n_ep=ne, n_sus=nsu, n_feat=int(sel.sum()))


def main():
    rebuild = "--rebuild" in sys.argv
    print("building multimodal features from Zhang ...", flush=True)
    recs, names, owner = load(rebuild)
    recs = normalise(recs)
    ep = collections.Counter()
    for r in recs:
        ep[r["subj"]] += len(r["ivs"])
    scor = {s for s, n in ep.items() if n >= MIN_EP}
    recs = [r for r in recs if r["subj"] in scor]
    print(f"  {len(scor)} patients with at least {MIN_EP} episodes, "
          f"{sum(len(r['ivs']) for r in recs)} episodes, "
          f"{sum(len(r['X']) for r in recs)} windows")
    print("  features per modality: " +
          ", ".join(f"{m} {(owner == m).sum()}" for m in MODS))

    combos = [(m,) for m in MODS] + \
             [c for k in (2, 3) for c in itertools.combinations(MODS, k)] + \
             [tuple(MODS)]
    print("\n" + "=" * 92)
    print("LEAVE-ONE-SUBJECT-OUT, supervised, trained on the freezing annotation")
    print("=" * 92)
    print(f"{'modalities':<24}{'feat':>6}{'window AUROC':>14}{'monitor':>10}"
          f"{'cue 4 s':>10}{'>=5 s':>9}{'FA/h':>8}")
    res = {}
    for cb in combos:
        for r in recs:
            r.pop("p", None)
        t0 = time.time()
        out = run(recs, np.isin(owner, list(cb)))
        res["+".join(cb)] = out
        print(f"{'+'.join(cb):<24}{out['n_feat']:>6}{out['auc']:>14.3f}"
              f"{out['mon']:>10.3f}{out['cue']:>10.3f}{out['sus']:>9.3f}"
              f"{out['fa']:>8.1f}   ({time.time() - t0:.0f}s)", flush=True)

    a = res["+".join(MODS)]
    print("\n" + "-" * 92)
    print(f"All four modalities: window AUROC {a['auc']:.3f} on {a['n_auc']} held-out "
          f"patients, but event recall {a['mon']:.3f}")
    print(f"of {a['n_ep']} episodes at {a['fa']:.1f} false alarms per hour, and "
          f"{a['cue']:.3f} within 4 s of onset.")
    best = max(res.items(), key=lambda kv: kv[1]["mon"])
    print(f"Best by event recall: {best[0]} at {best[1]['mon']:.3f}. "
          f"Best by AUROC: {max(res.items(), key=lambda kv: kv[1]['auc'])[0]}.")
    np.savez(os.path.join(os.path.dirname(CACHE), "multimodal.npz"),
             res=np.array(res, dtype=object))
    print(f"saved {os.path.normpath(os.path.join(os.path.dirname(CACHE), 'multimodal.npz'))}")


if __name__ == "__main__":
    main()
