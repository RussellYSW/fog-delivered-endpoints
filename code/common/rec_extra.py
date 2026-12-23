"""
Clean single-sensor recording loaders for the three cohorts whose anticipation caches had
unusable per-sample labels (Daphnet, turning-in-place, FoG-STAR). Labels are taken directly
from the ORIGINAL public files (correct per-sample freeze annotation). Each cohort is reduced
to one trunk / lower-back accelerometer at 64 Hz, matching the single-sensor deployment scenario
and the other three cohorts. Interface mirrors extract_anticip_multi.LOADERS: each loader
yields dict(subj, acc[N,3] @64Hz, lab[N] in {0,1}).
"""
import os, glob, numpy as np
from scipy.signal import resample_poly

FS = 64
# Cohort locations.  Set FOG_DAPHNET / FOG_TURNING / FOG_FOGSTAR to run outside the
# original workstation; the defaults leave that machine working unchanged.
DAPH = os.environ.get(
    "FOG_DAPHNET",
    r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project"
    r"\code\samples\daphnet_raw\dataset_fog_release\dataset")
TURN = os.environ.get("FOG_TURNING", r"C:\Users\yxw1259\Downloads\14984667\IMU\IMU")
FOG = os.environ.get("FOG_FOGSTAR",
                     r"C:\Users\yxw1259\Downloads\FoG-STAR\sensor_data.csv")


def rec_daphnet():
    # cols: 0 time, 1-3 ankle, 4-6 thigh, 7-9 trunk, 10 annotation (0 not-in-expt, 1 no-freeze, 2 freeze)
    for fp in sorted(glob.glob(os.path.join(DAPH, "*.txt"))):
        subj = "D" + os.path.basename(fp)[:3]
        d = np.loadtxt(fp)
        if d.ndim != 2 or d.shape[1] < 11:
            continue
        trunk = d[:, [7, 8, 9]].astype(np.float32)     # 64 Hz native
        ann = d[:, 10].astype(int)
        valid = ann != 0
        # split into contiguous valid segments so non-experiment gaps do not form episodes
        idx = np.where(valid)[0]
        if len(idx) == 0:
            continue
        breaks = np.where(np.diff(idx) > 1)[0]
        segs = np.split(idx, breaks + 1)
        for seg in segs:
            if len(seg) < 9 * FS:
                continue
            yield dict(subj=subj, acc=trunk[seg], lab=(ann[seg] == 2).astype(int))


def rec_turning():
    for fp in sorted(glob.glob(os.path.join(TURN, "SUB*_*.txt"))):
        if "standing" in fp.lower():
            continue
        subj = "T" + os.path.basename(fp).split("_")[0]
        d = np.genfromtxt(fp, delimiter="\t", skip_header=1)
        if d.ndim != 2 or d.shape[1] < 9:
            continue
        acc = resample_poly(d[:, 2:5].astype(float), 1, 2, axis=0)   # 128 -> 64 Hz
        lab = d[:, 8].astype(int)[::2][:len(acc)]
        if len(lab) < len(acc):
            lab = np.pad(lab, (0, len(acc) - len(lab)))
        if len(lab) < 9 * FS:
            continue
        yield dict(subj=subj, acc=acc.astype(np.float32), lab=(lab == 1).astype(int))


def rec_fogstar():
    import pandas as pd
    cols = [f"back_acc_{a}" for a in "xyz"]
    df = pd.read_csv(FOG, usecols=cols + ["fog", "subjectID", "sessionID", "taskID"])
    for (sid, ses, task), g in df.groupby(["subjectID", "sessionID", "taskID"], sort=True):
        acc = g[cols].to_numpy(float); fog = g["fog"].to_numpy().astype(int)
        if len(fog) < 9 * 60:
            continue
        acc = resample_poly(acc, 16, 15, axis=0)                     # 60 -> 64 Hz
        idx = np.clip(np.round(np.arange(len(acc)) * len(fog) / len(acc)).astype(int), 0, len(fog) - 1)
        fog = fog[idx]
        if len(fog) < 9 * FS:
            continue
        yield dict(subj=f"F{int(sid):02d}", acc=acc.astype(np.float32), lab=(fog == 1).astype(int))


LOADERS3 = {"daphnet": rec_daphnet, "turning": rec_turning, "fogstar": rec_fogstar}


if __name__ == "__main__":
    for c, ld in LOADERS3.items():
        ne = nw = 0; subs = set(); durs = []
        for R in ld():
            subs.add(R["subj"]); nw += len(R["lab"])
            lab = R["lab"]; dd = np.diff(np.concatenate([[0], lab, [0]]))
            on = np.where(dd == 1)[0]; off = np.where(dd == -1)[0]
            ne += len(on); durs += list((off - on) / FS)
        durs = np.array(durs) if durs else np.array([0])
        print(f"{c}: subjects {len(subs)}, samples {nw}, episodes {ne}, "
              f"median episode {np.median(durs):.1f}s, max {durs.max():.1f}s, frac>30s {np.mean(durs>30):.2f}")
