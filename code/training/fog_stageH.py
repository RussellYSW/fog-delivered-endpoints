"""STAGE H -- Zhang cohort, ALL modalities.  Does a precursor channel break the ceiling?

Every result so far used one 3-axis accelerometer.  The Zhang release actually carries
61 columns per sample at 500 Hz, of which the manuscript used exactly three:

    col 0        timestamp
    col 1        wall-clock string
    cols 2-26    25-channel EEG        (FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 P7 P8
                                        Fz Cz Pz FC1 FC2 CP1 CP2 FC5 FC6 CP5 CP6)
    cols 27,28,30,31   EMG / ECG       (tibialis anterior L+R, gastrocnemius, ECG;
                                        the slot->muscle mapping varies per patient)
    col 29       IO (electro-oculogram)
    cols 32,33   skin conductance
    cols 34-57   4 IMUs x (acc xyz + gyro xyz): L shank, R shank, waist L5, wrist
                 -> cols 46,47,48 are the waist accelerometer THE PAPER USED
    col 60       freezing label

Causal band-power / envelope features are computed at the native rate and then sampled on
the same 1 Hz decision grid as every other stage, so the event metric is directly
comparable.  Ablation arms are nested, so each row shows what the added modality buys.

Reported over a RANGE of false-alarm budgets (5,10,15,20,30,50 per hour), plus the budget
at which each arm would first reach the usability threshold.

CAVEAT that must travel with any result here: only ~5-6 Zhang subjects have enough
freezing to enter the analysis, and scalp EEG recorded during walking is motion-
contaminated.  The nested design is the control: H3 (IMU+EEG) vs H1 (IMU) asks whether
EEG adds anything BEYOND what the accelerometers already see.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import os, glob, sys, time
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
import fog_common as F

# The Zhang "Filtered Data" folder.  Set FOG_ZHANG to run outside the original
# workstation; the default keeps that machine working unchanged.
ZHANG = os.environ.get(
    "FOG_ZHANG",
    r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project"
    r"\r8gmbtv7w2-3\Filtered Data")
SR = 500.0                      # native rate of the filtered release
HOP = 1.0                       # 1 s decision grid
WIN = 8.0                       # same 8 s analysis window as everywhere else
BUDGETS = [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
TAU_LAB = 4.0
GUARD = 3.0
MIN_FOG_WIN = 15

EEG = list(range(2, 27))
EMG = [27, 28, 30, 31]
EOG = [29]
SC = [32, 33]
IMU = list(range(34, 58))       # 4 sensors x 6 channels
WAIST_ACC = [46, 47, 48]
LABEL = 60

FRONTAL = [0, 1, 2, 3, 10, 11, 14, 17, 18, 21, 22]     # indices into EEG list
CENTRAL = [4, 5, 15, 19, 20, 23, 24]
POSTER = [6, 7, 8, 9, 12, 13, 16]


def episodes_sr(mask, fs=SR):
    """Episode (onset, offset) in SECONDS at this file's native rate.

    NOTE: fog_common.episodes() divides by 64 Hz, the resampled rate used everywhere else.
    The Zhang release is 500 Hz, so it must not be used here -- doing so stretches every
    episode by 500/64 = 7.8x and silently destroys the event metric.
    """
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return [(a / fs, b / fs) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def bp(x, lo, hi, fs=SR):
    ny = fs / 2
    hi = min(hi, ny * 0.95)
    if lo >= hi:
        return np.zeros_like(x)
    sos = butter(2, [lo / ny, hi / ny], btype="band", output="sos")
    zi = sosfilt_zi(sos) * (x[0] if np.isfinite(x[0]) else 0.0)
    y, _ = sosfilt(sos, x, zi=zi)
    return y


def causal_pow(x, lo, hi, sec, fs=SR):
    """Causal mean power in [lo,hi] Hz over the trailing `sec` seconds."""
    b = bp(x, lo, hi, fs) ** 2
    n = int(sec * fs)
    cs = np.concatenate([[0.0], np.cumsum(b)])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return (cs[z] - cs[a]) / np.maximum(z - a, 1)


def causal_rms(x, sec, fs=SR):
    n = int(sec * fs)
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return np.sqrt((cs[z] - cs[a]) / np.maximum(z - a, 1))


def feats_eeg(D, idx):
    """Region-averaged EEG band powers + theta/beta ratio (causal, 2 s)."""
    bands = [(1, 4), (4, 8), (8, 13), (13, 21), (21, 35), (35, 45)]
    out, names = [], []
    for rname, reg in [("front", FRONTAL), ("centr", CENTRAL), ("poster", POSTER)]:
        cols = [EEG[i] for i in reg if EEG[i] < D.shape[1]]
        if not cols:
            continue
        sig = D[:, cols].mean(1)
        p = {}
        for lo, hi in bands:
            v = causal_pow(sig, lo, hi, 2.0)
            p[(lo, hi)] = v
            out.append(np.log1p(v)[idx]); names.append(f"eeg_{rname}_{lo}-{hi}")
        th = p[(4, 8)]; be = p[(13, 21)] + p[(21, 35)]
        out.append(np.log1p(th / (be + 1e-9))[idx]); names.append(f"eeg_{rname}_theta_beta")
        # short-window theta, for a fast precursor
        out.append(np.log1p(causal_pow(sig, 4, 8, 0.5))[idx]); names.append(f"eeg_{rname}_theta_fast")
    return out, names


def feats_emg(D, idx):
    out, names = [], []
    for j, c in enumerate(EMG):
        if c >= D.shape[1]:
            continue
        s = D[:, c]
        e = bp(s, 20, 200)
        r_s = causal_rms(e, 0.25); r_l = causal_rms(e, 2.0)
        out += [np.log1p(r_s)[idx], np.log1p(r_l)[idx],
                np.log1p(r_s / (r_l + 1e-9))[idx]]
        names += [f"emg{j}_rms_fast", f"emg{j}_rms_slow", f"emg{j}_burst"]
    return out, names


def feats_sc(D, idx):
    out, names = [], []
    for j, c in enumerate(SC):
        if c >= D.shape[1]:
            continue
        s = D[:, c]
        m = causal_rms(s - s.mean(), 5.0)
        out += [np.log1p(np.abs(s))[idx], np.log1p(m)[idx]]
        names += [f"sc{j}_level", f"sc{j}_var"]
    return out, names


def feats_imu(D, idx, cols):
    """Per inertial sensor: magnitude energy, locomotion band, freeze band, freeze index.

    FIXED WIDTH: several Zhang patients wore only two of the four inertial sensors, so an
    absent sensor emits NaN columns rather than being dropped -- otherwise the feature
    matrix width would vary between recordings.  HistGradientBoosting handles NaN natively.
    """
    out, names = [], []
    NF = 7
    for k in range(0, len(cols), 3):
        grp = [c for c in cols[k:k + 3] if c < D.shape[1]]
        blank = len(grp) < 3
        if not blank:
            mag = np.linalg.norm(D[:, grp], axis=1)
            blank = (not np.isfinite(mag).all()) or np.allclose(np.nanstd(mag), 0)
        if blank:
            out += [np.full(len(idx), np.nan)] * NF
            names += [f"s{k//3}_{t}" for t in ("loco", "frz", "frz1", "hi",
                                               "FI", "e1", "edrop")]
            continue
        mag = mag - np.nanmean(mag)
        loco = causal_pow(mag, 0.5, 3.0, 2.0)
        frz = causal_pow(mag, 3.0, 8.0, 2.0)
        frz1 = causal_pow(mag, 3.0, 8.0, 1.0)
        hi = causal_pow(mag, 8.0, 20.0, 2.0)
        e1 = causal_rms(mag, 1.0); e10 = causal_rms(mag, 10.0)
        out += [np.log1p(loco)[idx], np.log1p(frz)[idx], np.log1p(frz1)[idx],
                np.log1p(hi)[idx], np.log1p(frz / (loco + 1e-9))[idx],
                np.log1p(e1)[idx], np.log1p(e1 / (e10 + 1e-9))[idx]]
        names += [f"s{k//3}_loco", f"s{k//3}_frz", f"s{k//3}_frz1", f"s{k//3}_hi",
                  f"s{k//3}_FI", f"s{k//3}_e1", f"s{k//3}_edrop"]
    return out, names


ARMS = {
    "H0 waist accelerometer (= paper)": dict(imu=WAIST_ACC, emg=False, eeg=False, sc=False),
    "H1 + all 4 IMUs":                  dict(imu=IMU, emg=False, eeg=False, sc=False),
    "H2 + EMG/ECG":                     dict(imu=IMU, emg=True, eeg=False, sc=False),
    "H3 + EEG":                         dict(imu=IMU, emg=False, eeg=True, sc=False),
    "H4 ALL modalities":                dict(imu=IMU, emg=True, eeg=True, sc=True),
    "H5 EEG only (no inertial)":        dict(imu=[], emg=False, eeg=True, sc=False),
}


def build():
    recs = []
    for sub_dir in sorted(glob.glob(os.path.join(ZHANG, "0*"))):
        sid = "Z" + os.path.basename(sub_dir)
        files = sorted(glob.glob(os.path.join(sub_dir, "task_*.txt")))
        for sd in sorted(glob.glob(os.path.join(sub_dir, "*", ""))):
            files += sorted(glob.glob(os.path.join(sd, "task_*.txt")))
        for fp in files:
            try:
                d = pd.read_csv(fp, header=None)
            except Exception:
                continue
            if d.shape[1] < 61 or len(d) < int(20 * SR):
                continue
            D = d.apply(pd.to_numeric, errors="coerce").to_numpy(float)
            lab = np.nan_to_num(D[:, LABEL]) >= 0.5
            n = len(D)
            step = int(HOP * SR)
            idx = np.arange(int(WIN * SR) - 1, n, step)
            if len(idx) < 8:
                continue
            t = idx / SR
            ivs = episodes_sr(lab)
            Lw = int(WIN * SR)
            y_maj = np.array([1 if lab[max(e - Lw + 1, 0):e + 1].mean() >= 0.5 else 0
                              for e in idx], np.int8)
            y_on = np.zeros(len(idx), np.int8)
            drop = np.zeros(len(idx), bool)
            infog = np.zeros(len(idx), bool)
            for a, b in ivs:
                y_on[(t >= a) & (t <= a + TAU_LAB)] = 1
                drop |= (t > a + TAU_LAB) & (t <= a + TAU_LAB + GUARD)
                drop |= (t >= a - GUARD) & (t < a)
                infog |= (t >= a) & (t <= b)
            drop |= infog & (y_on == 0)
            blocks = {}
            for nm, fn, arg in [("eeg", feats_eeg, None), ("emg", feats_emg, None),
                                ("sc", feats_sc, None)]:
                try:
                    v, names = fn(D, idx)
                except Exception:
                    v, names = [], []
                blocks[nm] = (np.stack(v, 1) if v else np.zeros((len(idx), 0)), names)
            for nm, cols in [("imu_all", IMU), ("imu_waist", WAIST_ACC)]:
                v, names = feats_imu(D, idx, cols)
                blocks[nm] = (np.stack(v, 1) if v else np.zeros((len(idx), 0)), names)
            rec_h = n / SR / 3600
            fog_h = sum(b - a for a, b in ivs) / 3600
            recs.append(dict(subj=sid, t=t, blocks=blocks, y_on=y_on, y_maj=y_maj,
                             drop=drop, ivs=ivs, nonfog_h=max(rec_h - fog_h, 0.0)))
            print(f"    {sid} {os.path.basename(fp):22} steps={len(idx):5d} "
                  f"episodes={len(ivs):3d} " +
                  " ".join(f"{k}:{v[0].shape[1]}" for k, v in blocks.items()), flush=True)
    return recs


def assemble(recs, cfg):
    for r in recs:
        parts = []
        if cfg["imu"] == IMU:
            parts.append(r["blocks"]["imu_all"][0])
        elif cfg["imu"]:
            parts.append(r["blocks"]["imu_waist"][0])
        if cfg["emg"]:
            parts.append(r["blocks"]["emg"][0])
        if cfg["eeg"]:
            parts.append(r["blocks"]["eeg"][0])
        if cfg["sc"]:
            parts.append(r["blocks"]["sc"][0])
        r["X"] = (np.concatenate(parts, 1) if parts
                  else np.zeros((len(r["t"]), 1), np.float32)).astype(np.float32)
        # a recording is usable for an arm only if that arm's sensors were actually worn
        r["valid"] = bool(r["X"].shape[1]) and bool(np.isfinite(r["X"]).any())
    return recs


def loso(recs, target="y_on"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    recs = [r for r in recs if r.get("valid", True)]
    cnt = {}
    for r in recs:
        cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= MIN_FOG_WIN]
    bundles = []
    for te in subs:
        tr = [r for r in recs if r["subj"] != te and r["subj"] in subs]
        ts = [r for r in recs if r["subj"] == te]
        if not tr or not ts:
            continue
        X = np.concatenate([r["X"] for r in tr])
        y = np.concatenate([r[target] for r in tr])
        k = ~np.concatenate([r["drop"] for r in tr])
        X, y = X[k], y[k]
        if y.sum() < 5 or X.shape[1] == 0:
            continue
        w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                             max_leaf_nodes=15, l2_regularization=2.0,
                                             random_state=0)
        clf.fit(X, y, sample_weight=w)
        bundles.append([dict(t=r["t"], sc=clf.predict_proba(r["X"])[:, 1], ivs=r["ivs"],
                             nonfog_h=r["nonfog_h"]) for r in ts])
    return bundles


def calibrate(bundles, mode="rank"):
    if mode == "none":
        return bundles
    out = []
    for recl in bundles:
        pooled = np.sort(np.concatenate([r["sc"] for r in recl]))
        out.append([dict(r, sc=np.searchsorted(pooled, r["sc"], "left") /
                         max(len(pooled) - 1, 1)) for r in recl])
    return out


def froc(bundles, tol):
    pooled = np.sort(np.concatenate([r["sc"] for recl in bundles for r in recl]))
    alphas = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 220),
                                       np.linspace(0.5, 1.0, 20)]))
    grid = [float(np.quantile(pooled, 1 - min(a, 1.0))) for a in alphas]
    rows = [F.score_bundle(bundles, th, tol=tol, guard_post=F.WIN_S) for th in grid]
    return {k: np.array([r[k] for r in rows]) for k in
            ("recall", "timely", "fa", "burden", "lat")}


def best_at(fr, key, budget):
    ok = (fr["fa"] <= budget) & (fr["burden"] <= 0.5) & np.isfinite(fr[key])
    return float(np.nanmax(fr[key][ok])) if ok.any() else np.nan


def fa_needed(fr, key, target=0.5):
    ok = (fr[key] >= target) & (fr["burden"] <= 0.5) & np.isfinite(fr["fa"])
    return float(np.nanmin(fr["fa"][ok])) if ok.any() else np.nan


def main():
    t0 = time.time()
    print("building Zhang multimodal features ...", flush=True)
    recs = build()
    print(f"  {len(recs)} recordings, {len({r['subj'] for r in recs})} subjects "
          f"({time.time()-t0:.0f}s)\n", flush=True)
    res = {}
    for nm, cfg in ARMS.items():
        assemble(recs, cfg)
        d = recs[0]["X"].shape[1]
        b = loso(recs)
        if not b:
            print(f"{nm}: no folds"); continue
        bc = calibrate(b)
        r = {}
        for tol, tl in [(2.0, "timely2"), (4.0, "timely4")]:
            for src, tag in [(b, "raw"), (bc, "cal")]:
                fr = froc(src, tol)
                for bud in BUDGETS:
                    k = (tl, bud)
                    r[k] = max(r.get(k, -1), best_at(fr, "timely", bud))
                if tol == 2.0:
                    for bud in BUDGETS:
                        k = ("monitor", bud)
                        r[k] = max(r.get(k, -1), best_at(fr, "recall", bud))
                    r[("fa_for_R50", tag)] = fa_needed(fr, "recall", 0.5)
                r[(f"fa_for_T50_{int(tol)}s", tag)] = fa_needed(fr, "timely", 0.5)
        res[nm] = dict(r=r, dim=d, n_subj=len(b))
        print(f"{nm:36} dim={d:3d} n={len(b)}", flush=True)
        print(f"   monitoring recall : " +
              "  ".join(f"@{int(x)}={r[('monitor',x)]:.3f}" for x in BUDGETS), flush=True)
        print(f"   timely@4s         : " +
              "  ".join(f"@{int(x)}={r[('timely4',x)]:.3f}" for x in BUDGETS), flush=True)
        print(f"   timely@2s         : " +
              "  ".join(f"@{int(x)}={r[('timely2',x)]:.3f}" for x in BUDGETS), flush=True)
        np.savez(os.path.join(F.CODE, "stageH_results.npz"), res=np.array(res, dtype=object))

    print(f"\n{'='*118}\nSTAGE H -- Zhang, modality ablation, across false-alarm budgets"
          f"\n{'='*118}")
    for tl, lbl in [("monitor", "MONITORING episode recall"),
                    ("timely4", "CUEING timely recall, 4 s tolerance"),
                    ("timely2", "CUEING timely recall, 2 s tolerance")]:
        print(f"\n--- {lbl} ---")
        hdr = f"{'arm':<36}{'dim':>5}" + "".join(f"{'@'+str(int(x))+'/h':>10}" for x in BUDGETS)
        print(hdr); print("-" * len(hdr))
        for nm in res:
            print(f"{nm:<36}{res[nm]['dim']:>5}" +
                  "".join(f"{res[nm]['r'][(tl,x)]:>10.3f}" for x in BUDGETS))
    print("\nsaved stageH_results.npz")


if __name__ == "__main__":
    main()
