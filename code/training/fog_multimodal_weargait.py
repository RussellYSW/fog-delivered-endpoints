"""The same supervised multimodal experiment on WearGait: 32 pressure points against a
thirteen-sensor inertial array.

WearGait is the mirror image of Zhang. It carries no brain or muscle signal, but it
instruments the body far more heavily: sixteen pressure points under each foot, and
thirteen inertial units reporting acceleration, angular velocity, gravity-free
acceleration and orientation. It also carries far fewer freezing episodes, from far fewer
patients, and one patient contributes 29 of them.

The question this cohort can answer, and Zhang cannot, is whether the plantar pressure
insole adds anything once a model already has a complete inertial array. Every other
result in this project says the insole is where freezing becomes visible; this is the
version of that claim with the annotation used, a well-specified model, and the inertial
array given every advantage.

Features, on 2 s windows at a 0.25 s hop, robust-z within patient over ALL windows so the
normalisation needs no annotation:

    PRESSURE  per foot: total load, active-point count, peak point, the load centroid and
              spread across the sensor array, and the rate of change of each; across feet:
              load asymmetry, its rate of change, and the residual load under the foot
              that should be unloaded. The sensor layout is not assumed: the centroid is
              taken over sensor index, so nothing depends on knowing which point is toe
              and which is heel.
    IMU       per location: acceleration and angular-velocity magnitude, vertical
              gravity-free acceleration, and orientation change; each as variability,
              locomotion-band (0.5 to 3 Hz) power, freeze-band (3 to 8 Hz) power and the
              freeze index, the ratio of the two.

    python fog_multimodal_weargait.py [--rebuild]
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import collections
import glob
import itertools
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import fog_common as F
import fog_two_device_weargait as WG

warnings.filterwarnings("ignore")

SR = 100.0
WIN, HOP, BASE = 2.0, 0.25, 20.0
MIN_EP = 3
BUDGET = 20.0
CONF = (16, 20)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                     "weargait_multimodal.npz")
LOWER = ["L_Ankle", "R_Ankle", "L_DorsalFoot", "R_DorsalFoot", "L_LatShank", "R_LatShank",
         "L_MidLatThigh", "R_MidLatThigh", "LowerBack"]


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


def rhythm(x, tag):
    """Variability, locomotion band, freeze band and the freeze index."""
    x = np.nan_to_num(x)
    x = x - trail(x, BASE)
    loco = trail(bp(x, 0.5, 3.0) ** 2, WIN)
    frz = trail(bp(x, 3.0, 8.0) ** 2, WIN)
    return ([np.log(trail(x ** 2, WIN) + 1e-12), np.log(loco + 1e-12),
             np.log(frz + 1e-12), np.log((frz + 1e-12) / (loco + 1e-12))],
            [f"{tag}_var", f"{tag}_loco", f"{tag}_frz", f"{tag}_fi"])


def d_dt(x):
    return np.diff(np.nan_to_num(x), prepend=np.nan_to_num(x)[0]) * SR


def feat_pressure(d, cols):
    out, names = [], []
    tot = {}
    for side in "LR":
        pts = sorted([c for c in cols if re.fullmatch(rf"{side}Pressure\d+", c)],
                     key=lambda s: int(re.findall(r"\d+", s)[0]))
        if not pts:
            return None, None
        P = np.nan_to_num(np.stack([d[c].to_numpy(float) for c in pts], 1))
        P = np.clip(P, 0, None)
        s = P.sum(1) + 1e-9
        tot[side] = s
        i = np.arange(P.shape[1])[None, :]
        cen = (P * i).sum(1) / s
        spr = np.sqrt(np.maximum((P * (i - cen[:, None]) ** 2).sum(1) / s, 0))
        act = (P > 0.05 * (P.max(1, keepdims=True) + 1e-9)).sum(1).astype(float)
        for nm, v in (("load", np.log1p(s)), ("peak", np.log1p(P.max(1))),
                      ("centroid", cen), ("spread", spr), ("active", act)):
            out += [trail(v, WIN), trail(np.abs(d_dt(v)), WIN)]
            names += [f"pr_{side}_{nm}", f"pr_{side}_{nm}_rate"]
    asym = (tot["L"] - tot["R"]) / (tot["L"] + tot["R"] + 1e-9)
    unloaded = np.minimum(tot["L"], tot["R"]) / (np.maximum(tot["L"], tot["R"]) + 1e-9)
    out += [trail(asym, WIN), trail(np.abs(d_dt(asym)), WIN), trail(unloaded, WIN),
            trail(np.abs(d_dt(unloaded)), WIN),
            np.log1p(trail(tot["L"] + tot["R"], WIN))]
    names += ["pr_asym", "pr_shift_rate", "pr_unloaded", "pr_unloaded_rate", "pr_support"]
    o, n = rhythm(asym, "pr_asym")
    return out + o, names + n


def feat_imu(d, cols, locs):
    out, names = [], []
    for L in locs:
        for kind in ("Acc", "Gyr"):
            c = [f"{L}_{kind}_{a}" for a in "XYZ"]
            if not set(c) <= cols:
                out += [np.full(len(d), np.nan)] * 4
                names += [f"imu_{L}_{kind}_{k}" for k in ("var", "loco", "frz", "fi")]
                continue
            m = np.linalg.norm(np.nan_to_num(
                np.stack([d[x].to_numpy(float) for x in c], 1)), axis=1)
            o, n = rhythm(m, f"imu_{L}_{kind}")
            out += o
            names += n
        fu = f"{L}_FreeAcc_U"
        if fu in cols:
            o, n = rhythm(d[fu].to_numpy(float), f"imu_{L}_vert")
        else:
            o = [np.full(len(d), np.nan)] * 4
            n = [f"imu_{L}_vert_{k}" for k in ("var", "loco", "frz", "fi")]
        out += o
        names += n
        pi = f"{L}_Pitch"
        if pi in cols:
            v = np.nan_to_num(d[pi].to_numpy(float))
            out += [trail(np.abs(d_dt(v)), WIN)]
        else:
            out += [np.full(len(d), np.nan)]
        names += [f"imu_{L}_pitch_rate"]
    return out, names


def build():
    t0 = time.time()
    files = [f for f in sorted(glob.glob(os.path.join(WG.ROOT, "*.csv")))
             if "_mat" not in os.path.basename(f) and "Demographic" not in os.path.basename(f)]
    with_fog = collections.Counter()
    for fp in files:
        try:
            m = pd.read_csv(fp, usecols=["ClinicalEvent"])["ClinicalEvent"]
        except Exception:
            continue
        if m.astype(str).str.fullmatch("FoG", case=False).fillna(False).any():
            with_fog[os.path.basename(fp).split("_")[0]] += 1
    subs = set(with_fog)
    files = [f for f in files if os.path.basename(f).split("_")[0] in subs]
    print(f"  {len(subs)} patients with freezing, {len(files)} recordings from them")

    head = set(pd.read_csv(files[0], nrows=0).columns)
    locs = sorted({m.group(1) for x in head
                   if (m := re.match(r"(.+?)_(Acc|Gyr)_[XYZ]$", x))})
    keep = [c for c in head if re.fullmatch(r"[LR]Pressure\d+", c)
            or re.match(r".+_(Acc|Gyr)_[XYZ]$", c)
            or re.match(r".+_FreeAcc_U$", c) or re.match(r".+_Pitch$", c)] \
        + ["ClinicalEvent", "GeneralEvent"]
    recs, names, owner = [], None, None
    for k, fp in enumerate(files):
        sid = os.path.basename(fp).split("_")[0]
        try:
            d = pd.read_csv(fp, usecols=lambda c: c in set(keep))
        except Exception:
            continue
        if len(d) < int(20 * SR):
            continue
        cols = set(d.columns)
        po, pn = feat_pressure(d, cols)
        if po is None:
            continue
        io, iname = feat_imu(d, cols, locs)
        nms = pn + iname
        own = ["PRESSURE"] * len(pn) + ["IMU"] * len(io)
        if names is None:
            names, owner = nms, own
        elif nms != names:
            continue
        n = len(d)
        idx = np.arange(int(WIN * SR) - 1, n, int(HOP * SR))
        if len(idx) < 8:
            continue
        X = np.stack([c[idx] for c in po + io], 1).astype(np.float32)
        fog = d["ClinicalEvent"].astype(str).str.fullmatch("FoG", case=False)\
                .fillna(False).to_numpy()
        recs.append(dict(subj=sid, t=idx / SR, X=X, fog=fog[idx],
                         ivs=WG.episodes_at(fog, SR),
                         nonfog_h=max(n / SR / 3600 - fog.sum() / SR / 3600, 0.0)))
        print(f"\r  {k + 1}/{len(files)} recordings, {X.shape[1]} features",
              end="", flush=True)
    print(f"\r  {len(recs)} recordings, {len(names)} features "
          f"({time.time() - t0:.0f}s)" + " " * 20)
    return recs, np.array(names), np.array(owner)


def load(rebuild):
    if not rebuild and os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return list(z["recs"]), z["names"], z["owner"]
    recs, names, owner = build()
    np.savez_compressed(CACHE, recs=np.array(recs, dtype=object), names=names, owner=owner)
    return recs, names, owner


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
    sc = [r for r in recs if "p" in r]
    mo, fa, ne = event(sc, None, 0.0)
    cu, _, _ = event(sc, 4.0, 0.0)
    su, _, _ = event(sc, None, 5.0)
    return dict(auc=float(np.median(aucs)), n_auc=len(aucs), mon=mo, cue=cu, sus=su,
                fa=fa, n_ep=ne, n_feat=int(sel.sum()))


def main():
    print("building WearGait multimodal features ...", flush=True)
    recs, names, owner = load("--rebuild" in sys.argv)
    recs = normalise(recs)
    ep = collections.Counter()
    for r in recs:
        ep[r["subj"]] += len(r["ivs"])
    scor = {s for s, n in ep.items() if n >= MIN_EP}
    recs = [r for r in recs if r["subj"] in scor]
    print(f"  {len(scor)} patients with at least {MIN_EP} episodes, "
          f"{sum(len(r['ivs']) for r in recs)} episodes, "
          f"{sum(len(r['X']) for r in recs)} windows")
    print(f"  PRESSURE {(owner == 'PRESSURE').sum()} features, "
          f"IMU {(owner == 'IMU').sum()} features across "
          f"{len({n.split('_')[1] for n in names if n.startswith('imu_')})} locations")

    lower = np.array([any(f"imu_{L}_" in n for L in LOWER) for n in names])
    arms = [("pressure insole only", owner == "PRESSURE"),
            ("all 13 inertial units", owner == "IMU"),
            ("lower-body inertial only", lower),
            ("lower-body IMU + insole", lower | (owner == "PRESSURE")),
            ("everything", np.ones(len(names), bool))]
    print("\n" + "=" * 90)
    print("LEAVE-ONE-SUBJECT-OUT, supervised, trained on the freezing annotation")
    print("=" * 90)
    print(f"{'sensors':<28}{'feat':>6}{'window AUROC':>14}{'monitor':>10}"
          f"{'cue 4 s':>10}{'>=5 s':>9}{'FA/h':>8}")
    res = {}
    for nm, sel in arms:
        for r in recs:
            r.pop("p", None)
        o = run(recs, sel)
        res[nm] = o
        print(f"{nm:<28}{o['n_feat']:>6}{o['auc']:>14.3f}{o['mon']:>10.3f}"
              f"{o['cue']:>10.3f}{o['sus']:>9.3f}{o['fa']:>8.1f}", flush=True)

    p, i, e = res["pressure insole only"], res["all 13 inertial units"], res["everything"]
    print("\n" + "-" * 90)
    print(f"The insole alone uses {p['n_feat']} features and reaches monitoring "
          f"{p['mon']:.3f}; the full inertial array uses {i['n_feat']} and reaches "
          f"{i['mon']:.3f}.")
    print(f"Adding the insole to every inertial unit moves monitoring "
          f"{i['mon']:.3f} to {e['mon']:.3f} and AUROC {i['auc']:.3f} to {e['auc']:.3f}.")
    np.savez(os.path.join(os.path.dirname(CACHE), "weargait_multimodal_res.npz"),
             res=np.array(res, dtype=object))


if __name__ == "__main__":
    main()
