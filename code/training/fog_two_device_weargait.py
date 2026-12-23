"""The two-device idea on WearGait-PD, with the instrument it always wanted.

FoG-STAR could only stand in for intention with an ankle IMU, which sees that a leg MOVED,
not that a step was attempted.  That is why it collapsed on akinesia, where the leg does
not move: P(trying) fell to 0.35 and the rule went silent on 34 of 81 episodes.

A sensorized insole measures the attempt directly.  The anticipatory postural adjustment
that precedes every step is a weight shift: load moves onto the stance foot so the swing
foot can unload.  During a freeze the classic observation is repeated APAs that never
produce a step -- one foot loading again and again while the other never comes off the
ground.  That is two scalars, in newtons:

    intention   the insoles      is load being shifted as if to step
    execution   lower-back IMU   is the body actually translating

Neither model is trained on a freeze.  Both learn the same ordinary question -- is this
person locomoting? -- from GeneralEvent (Walk / Turn / TandemWalk against Standing /
Sitting), with every FoG sample removed from training.  ClinicalEvent is used only to
build the episodes the alarm is scored against.

WearGait-PD is the external validation FoG-STAR could not be: 100 patients against 9
scorable ones, and the dataset's own FoG definition is the rule under test, verbatim --
"the moment when the foot of the participant is suddenly no longer producing an effective
step forward ... despite the participant's intention to continue walking."

Three claims from FoG-STAR are re-tested here, on data that can actually settle them:

  1. the truth table separates freezing from a voluntary stop
  2. the false alarms concentrate in normal walking, because ordinary gait is itself a
     train of intention-then-execution
  3. a was-walking gate plus a two-second persistence requirement recovers most of it

    python fog_two_device_weargait.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import glob
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import fog_common as F
import fog_personal_fa as PF

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

ROOT = os.environ.get("FOG_WEARGAIT",
                      os.path.expanduser("~/Downloads/FoG_data/weargait"))
SR = 100.0
WIN = 2.0
HOP = 0.25
BASE = 20.0
MIN_EP = 3

LOCOMOTING = {"Walk", "Turn", "TandemWalk"}
# Standing and Sitting, plus every Balance-task posture: those are labelled EO_/EC_
# (eyes open / eyes closed) with a foot position, and they are the cleanest "not
# locomoting" examples in the dataset -- a whole task of someone deliberately holding
# still.  Dropping them, as a first pass did, threw away all 99 Balance recordings.
STATIONARY_EXACT = {"Standing", "Sitting"}
STATIONARY_PREFIX = ("EO_", "EC_")
# TurnToSit is a transition: excluded from training, still scored at test time.


def is_stationary(labels):
    a = np.isin(labels, list(STATIONARY_EXACT))
    for p in STATIONARY_PREFIX:
        a |= np.char.startswith(labels.astype(str), p)
    return a

INSOLE = ["LTotalForce", "RTotalForce", "LCoP_X", "LCoP_Y", "RCoP_X", "RCoP_Y"]
BACK = [f"LowerBack_{s}_{a}" for s in ("Acc", "Gyr") for a in "XYZ"]


def bp(x, lo, hi, fs=SR):
    ny = fs / 2
    sos = butter(2, [lo / ny, min(hi, ny * 0.95) / ny], btype="band", output="sos")
    return sosfilt(sos, np.nan_to_num(x))


def trail(x, sec, fs=SR):
    n = int(sec * fs)
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return (cs[z] - cs[a]) / np.maximum(z - a, 1)


def band_feats(sig, tag):
    """The same small causal feature set used for every channel, so any difference
    between the two devices comes from where the sensor sits."""
    x = np.nan_to_num(sig, nan=0.0)
    x = x - np.mean(x[:min(len(x), int(2 * SR))])
    lo = trail(bp(x, 0.5, 3.0) ** 2, WIN)
    fz = trail(bp(x, 3.0, 8.0) ** 2, WIN)
    b = trail(bp(x, 0.5, 3.0) ** 2, BASE)
    v = trail((x - trail(x, 1.0)) ** 2, WIN)
    return ([np.log1p(lo), np.log1p(fz),
             np.log((fz + 1e-12) / (lo + 1e-12)),
             np.log((lo + 1e-12) / (b + 1e-12)),
             np.log1p(v)],
            [f"{tag}_loco", f"{tag}_freeze", f"{tag}_ratio",
             f"{tag}_vs_baseline", f"{tag}_var"])


def intention_features(d):
    """Insole only.  Beyond each channel's own band features, the quantities that make a
    weight shift visible: how unevenly load is split, and how fast that split is moving."""
    cols, names = [], []
    have = [c for c in INSOLE if c in d.columns]
    if not {"LTotalForce", "RTotalForce"} <= set(have):
        return None, None
    for c in have:
        f, n = band_feats(d[c].to_numpy(float), c)
        cols += f; names += n
    L = np.nan_to_num(d["LTotalForce"].to_numpy(float))
    R = np.nan_to_num(d["RTotalForce"].to_numpy(float))
    tot = L + R + 1e-6
    asym = (L - R) / tot                       # which foot carries the load, [-1, 1]
    cols += [asym,
             trail(np.abs(np.diff(asym, prepend=asym[0])) * SR, WIN),   # shift rate
             trail(np.abs(asym), WIN),                                  # how one-sided
             np.log1p(trail(tot, WIN)),                                 # total support
             np.log1p(trail(np.minimum(L, R), WIN))]                    # unloaded foot
    names += ["load_asymmetry", "load_shift_rate", "load_onesidedness",
              "total_support", "unloaded_foot_force"]
    for c in ("LCoP_X", "LCoP_Y", "RCoP_X", "RCoP_Y"):
        if c in d.columns:
            x = np.nan_to_num(d[c].to_numpy(float))
            cols += [trail(np.abs(np.diff(x, prepend=x[0])) * SR, WIN)]
            names += [f"{c}_speed"]
    return np.stack(cols, 1), names


def execution_features(d):
    """Lower back IMU only: is the body translating."""
    have = [c for c in BACK if c in d.columns]
    if len(have) < 6:
        return None, None
    cols, names = [], []
    for c in have:
        f, n = band_feats(d[c].to_numpy(float), c)
        cols += f; names += n
    acc = np.stack([np.nan_to_num(d[f"LowerBack_Acc_{a}"].to_numpy(float))
                    for a in "XYZ"], 1)
    mag = np.linalg.norm(acc, axis=1)
    f, n = band_feats(mag, "back_mag")
    cols += f; names += n
    return np.stack(cols, 1), names


def parse_time(s):
    """'0.01 sec' -> 0.01"""
    return pd.to_numeric(s.astype(str).str.replace(" sec", "", regex=False),
                         errors="coerce").to_numpy(float)


def build(limit=None):
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "*.csv"))
                   if "_mat" not in os.path.basename(f)
                   and "Demographic" not in os.path.basename(f))
    if limit:
        files = files[:limit]
    print(f"  {len(files)} task files under {ROOT}", flush=True)
    recs = []
    t0 = time.time()
    for fp in files:
        base = os.path.basename(fp)[:-4]
        subj, task = base.split("_", 1)
        # each file carries 347 columns; this needs about fifty of them, and reading
        # only those turns a 16 GB parse into a manageable one
        try:
            head = pd.read_csv(fp, nrows=0)
        except Exception:
            continue
        avail = set(head.columns)
        want = (["Time", "GeneralEvent", "ClinicalEvent"] + INSOLE + BACK
                + [f"LPressure{i}" for i in range(1, 17)]
                + [f"RPressure{i}" for i in range(1, 17)])
        use = [c for c in want if c in avail]
        if "ClinicalEvent" not in use or "GeneralEvent" not in use:
            continue
        try:
            d = pd.read_csv(fp, usecols=use)
        except Exception:
            continue
        Xi, ni = intention_features(d)
        Xe, ne = execution_features(d)
        if Xi is None or Xe is None:
            continue
        t = parse_time(d["Time"])
        if not np.isfinite(t).all():
            t = np.arange(len(d)) / SR
        ge = d["GeneralEvent"].astype(str).to_numpy()
        fog = d["ClinicalEvent"].astype(str).str.fullmatch("FoG", case=False).fillna(False).to_numpy()
        idx = np.arange(int(WIN * SR) - 1, len(d), int(HOP * SR))
        if len(idx) < 8:
            continue
        rec_h = len(d) / SR / 3600
        recs.append(dict(subj=subj, task=task, t=t[idx], Xi=Xi[idx], Xe=Xe[idx],
                         ge=ge[idx], fog=fog[idx],
                         ivs=episodes_at(fog, SR),
                         nonfog_h=max(rec_h - fog.sum() / SR / 3600, 0.0)))
    print(f"  {len(recs)} usable recordings, "
          f"{len({r['subj'] for r in recs})} participants, "
          f"{sum(len(r['ivs']) for r in recs)} episodes "
          f"({time.time() - t0:.0f}s)", flush=True)
    return recs


def episodes_at(mask, fs):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return [(a / fs, b / fs)
            for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def locomotion_target(r):
    y = np.full(len(r["ge"]), -1, np.int8)
    y[np.isin(r["ge"], list(LOCOMOTING))] = 1
    y[is_stationary(r["ge"])] = 0
    y[r["fog"]] = -1                      # never train on a freeze, in either direction
    return y


def fit(recs, subs, key, target):
    X = np.concatenate([r[key] for r in recs if r["subj"] in subs])
    y = np.concatenate([target(r) for r in recs if r["subj"] in subs])
    m = (y >= 0) & np.isfinite(X).all(1)
    if m.sum() < 500 or len(np.unique(y[m])) < 2:
        return None
    npos, nneg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
    w = np.where(y[m] > 0, 1.0 / max(npos, 1), 1.0 / max(nneg, 1)) * (npos + nneg) / 2
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                          max_leaf_nodes=15, l2_regularization=2.0,
                                          random_state=0).fit(X[m], y[m], sample_weight=w)


def fit_conventional(recs, subs):
    X = np.concatenate([np.concatenate([r["Xi"], r["Xe"]], 1)
                        for r in recs if r["subj"] in subs])
    y = np.concatenate([r["fog"].astype(int) for r in recs if r["subj"] in subs])
    m = np.isfinite(X).all(1)
    if m.sum() < 500 or len(np.unique(y[m])) < 2:
        return None
    npos, nneg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
    w = np.where(y[m] > 0, 1.0 / max(npos, 1), 1.0 / max(nneg, 1)) * (npos + nneg) / 2
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                          max_leaf_nodes=15, l2_regularization=2.0,
                                          random_state=0).fit(X[m], y[m], sample_weight=w)


def loso(recs):
    ep = {}
    for r in recs:
        ep[r["subj"]] = ep.get(r["subj"], 0) + len(r["ivs"])
    scorable = sorted(s for s, n in ep.items() if n >= MIN_EP)
    allsub = sorted({r["subj"] for r in recs})
    print(f"  {len(allsub)} participants, {len(scorable)} with at least "
          f"{MIN_EP} episodes (these are the test folds)")
    fold = {}
    for te in scorable:
        tr = set(allsub) - {te}
        mi = fit(recs, tr, "Xi", locomotion_target)
        me = fit(recs, tr, "Xe", locomotion_target)
        mc = fit_conventional(recs, tr)
        if mi is None or me is None:
            continue
        rows = []
        for r in recs:
            if r["subj"] != te:
                continue
            pi = mi.predict_proba(np.nan_to_num(r["Xi"]))[:, 1]
            pe = me.predict_proba(np.nan_to_num(r["Xe"]))[:, 1]
            pc = (mc.predict_proba(np.nan_to_num(np.concatenate([r["Xi"], r["Xe"]], 1)))[:, 1]
                  if mc is not None else np.zeros(len(pi)))
            rows.append(dict(r, p_intent=pi, p_exec=pe, p_conv=pc))
        if rows:
            fold[te] = rows
    return fold


def run_max(x, k):
    return np.array([x[max(0, i - k + 1):i + 1].max() for i in range(len(x))])


def main():
    print("building WearGait-PD, insole intention vs lower-back execution ...", flush=True)
    recs = build()
    if not recs:
        print("no usable recordings; is FOG_WEARGAIT pointing at the CSVs?")
        return
    fold = loso(recs)
    if not fold:
        print("no scorable folds yet -- more participants still downloading")
        return
    FLAT = [r for rows in fold.values() for r in rows]

    cat = lambda k: np.concatenate([r[k] for r in FLAT])
    pi, pe, pc = cat("p_intent"), cat("p_exec"), cat("p_conv")
    ge, fog = cat("ge"), cat("fog")
    tgt = np.concatenate([locomotion_target(r) for r in FLAT])

    m = tgt >= 0
    print("\nDo the two devices measure locomotion, on held-out participants?")
    print(f"  intention device (insoles)     AUROC : {roc_auc_score(tgt[m], pi[m]):.3f}")
    print(f"  execution device (lower back)  AUROC : {roc_auc_score(tgt[m], pe[m]):.3f}")

    print("\nThe truth table:")
    print(f"  {'state':<26}{'P(trying)':>12}{'P(moving)':>12}{'n':>10}")
    for nm, mm in [("walking / turning", np.isin(ge, list(LOCOMOTING)) & ~fog),
                   ("standing still", is_stationary(ge) & ~fog),
                   ("FREEZE", fog)]:
        if mm.sum():
            print(f"  {nm:<26}{pi[mm].mean():>12.3f}{pe[mm].mean():>12.3f}"
                  f"{int(mm.sum()):>10}")

    still = is_stationary(ge) & ~fog
    mism = pi * (1 - pe)
    if fog.sum() and still.sum():
        y = np.concatenate([np.ones(int(fog.sum())), np.zeros(int(still.sum()))])
        print("\nFreeze versus a voluntary stop:")
        print(f"  two-device mismatch (no FoG label) : "
              f"{roc_auc_score(y, np.concatenate([mism[fog], mism[still]])):.3f}")
        print(f"  conventional (FoG labels)          : "
              f"{roc_auc_score(y, np.concatenate([pc[fog], pc[still]])):.3f}")
        per = []
        for s, rows in fold.items():
            f_ = np.concatenate([r["fog"] for r in rows])
            g_ = np.concatenate([r["ge"] for r in rows])
            st = is_stationary(g_) & ~f_
            mi_ = np.concatenate([r["p_intent"] for r in rows])
            me_ = np.concatenate([r["p_exec"] for r in rows])
            mc_ = np.concatenate([r["p_conv"] for r in rows])
            if f_.sum() < 20 or st.sum() < 20:
                continue
            yy = np.concatenate([np.ones(int(f_.sum())), np.zeros(int(st.sum()))])
            mm_ = mi_ * (1 - me_)
            per.append((roc_auc_score(yy, np.concatenate([mm_[f_], mm_[st]])),
                        roc_auc_score(yy, np.concatenate([mc_[f_], mc_[st]]))))
        if per:
            p = np.array(per)
            print(f"  median per participant             : "
                  f"{np.median(p[:, 0]):.3f} vs {np.median(p[:, 1]):.3f} "
                  f"({len(p)} participants)")

    print("\nWhere the alarms land (each detector set so 2% of windows fire):")
    tm, tc = np.quantile(mism, 0.98), np.quantile(pc, 0.98)
    print(f"  {'state':<26}{'mismatch':>12}{'conventional':>15}{'n':>10}")
    for nm in ["FREEZE"] + sorted(set(ge[~fog])):
        mm = fog if nm == "FREEZE" else ((ge == nm) & ~fog)
        if mm.sum() < 200:
            continue
        print(f"  {nm:<26}{100 * (mism[mm] >= tm).mean():>11.1f}%"
              f"{100 * (pc[mm] >= tc).mean():>14.1f}%{int(mm.sum()):>10}")

    # ---------------- event level, with and without the fix ----------------- #
    for r in FLAT:
        r["mism"] = r["p_intent"] * (1 - r["p_exec"])
        r["was5"] = run_max(r["p_exec"], max(int(round(5.0 / HOP)), 1))

    def evaluate(key, th, gate, n_of_m):
        det = fp = 0.0; ep = 0; hrs = 0.0
        for r in FLAT:
            sc = np.where(r["was5"] >= 0.5, r[key], -1.0) if gate else r[key]
            st = F.alarm_starts(sc, r["t"], th, n_of_m=n_of_m,
                                thr_lo=th * 0.9, refractory=3.0)
            hrs += r["nonfog_h"]; ep += len(r["ivs"])
            ok = np.zeros(len(st), bool)
            for on, off in r["ivs"]:
                if len(st) and np.any((st >= on - 0.5) & (st <= off + WIN)):
                    det += 1
                if len(st):
                    ok |= (st >= on - 0.5) & (st <= off + WIN)
            fp += int((~ok).sum()) if len(st) else 0
        return det, ep, (fp / hrs if hrs > 0 else np.inf)

    def sweep(key, budget, gate, n_of_m):
        pooled = np.concatenate([r[key] for r in FLAT])
        q = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40),
                                      np.linspace(0.5, 1.0, 12)]))
        prev = None
        for th in np.quantile(pooled, 1 - q):
            _, _, fa = evaluate(key, th, gate, n_of_m)
            if fa > budget:
                break
            prev = th
        return evaluate(key, prev if prev is not None else np.quantile(pooled, 1 - q[0]),
                        gate, n_of_m)

    for BUD in (10.0, 20.0):
        print(f"\n{'=' * 92}\nBUDGET {int(BUD)} FALSE ALARMS / HOUR\n{'=' * 92}")
        print(f"{'configuration':<56}{'episodes':>12}{'recall':>9}{'FA/h':>8}")
        for nm, key, gate, nofm in [
                ("conventional (insole + back, FoG labels)", "p_conv", False, (1, 1)),
                ("two-device mismatch, as written", "mism", False, (1, 1)),
                ("  + was-walking gate (5 s)", "mism", True, (1, 1)),
                ("  + gate + outlast 1.0 s", "mism", True, (4, 6)),
                ("  + gate + outlast 2.0 s", "mism", True, (8, 12)),
                ("  + gate + outlast 3.0 s", "mism", True, (12, 16))]:
            d, ep, fa = sweep(key, BUD, gate, nofm)
            print(f"{nm:<56}{f'{int(d)}/{ep}':>12}{d / ep:>9.3f}{fa:>8.1f}")


if __name__ == "__main__":
    main()
