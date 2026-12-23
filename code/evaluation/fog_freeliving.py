"""Free-living vs protocol ambulation: a threshold SENSITIVITY analysis, not one cut.

Two earlier attempts both failed by picking a single hand-set rule:
  * 0.5-3 Hz band power above the 5th percentile of deFOG on-task  -> 88 % of free-living
    time called ambulation.  Implausible: these are eight-day 24/7 recordings.
  * ENMO > 50 mg AND step-band peak/median > 4                     -> only 14.8 % of deFOG
    on-task epochs pass, and deFOG on-task IS walking, so the rule is far too strict.

The quantity that actually matters is the RATIO of at-risk time between a provoked protocol
and real life, and that ratio should not depend much on where the cut is placed.  So here
the rule is swept over a grid and, at each setting, two things are reported together:

    capture  fraction of deFOG on-task epochs (known walking protocol) flagged ambulatory
    free     fraction of 24/7 free-living epochs flagged ambulatory

Reading the table along a row of roughly constant `capture` gives the exposure ratio at a
matched operating point, which is the honest way to state it.
"""
import os, glob, sys, time
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

KAGGLE = os.environ.get("FOG_KAGGLE", r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project"
          r"\tlvmc-parkinsons-freezing-gait-prediction")
FS = 100
EPOCH = 5
N_SUBJ = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ENMOS = [0.005, 0.010, 0.020, 0.030, 0.050]
RATIOS = [2.0, 3.0, 4.0, 6.0]


def epoch_stats(acc, fs=FS, epoch=EPOCH):
    n = epoch * fs
    k = len(acc) // n
    if k == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    a = acc[:k * n].reshape(k, n, 3)
    mag = np.linalg.norm(a, axis=2)
    enmo = np.maximum(mag - 1.0, 0.0).mean(1)
    x = mag - mag.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(x * np.hanning(n), axis=1)) ** 2
    fr = np.fft.rfftfreq(n, 1 / fs)
    band = (fr >= 0.5) & (fr <= 3.0)
    Pb = P[:, band]
    return enmo.astype(np.float32), (Pb.max(1) / (np.median(Pb, 1) + 1e-12)).astype(np.float32)


def defog_stats():
    E, R = [], []
    n = 0
    for fp in sorted(glob.glob(os.path.join(KAGGLE, "**", "defog", "*.csv"), recursive=True)):
        df = pd.read_csv(fp)
        if not {"AccV", "AccML", "AccAP"}.issubset(df.columns):
            continue
        acc = df[["AccV", "AccML", "AccAP"]].to_numpy(float)
        if "Valid" in df.columns and "Task" in df.columns:
            m = (df["Valid"].astype(str).str.lower().eq("true").to_numpy() &
                 df["Task"].astype(str).str.lower().eq("true").to_numpy())
            acc = acc[m]
        if len(acc) < 30 * FS:
            continue
        e, r = epoch_stats(acc)
        E.append(e); R.append(r); n += 1
        if n >= 90:
            break
    return np.concatenate(E), np.concatenate(R), n


def main():
    t0 = time.time()
    dE, dR, nrec = defog_stats()
    print(f"deFOG on-task reference: {nrec} recordings, {len(dE)*EPOCH/3600:.2f} h "
          f"({time.time()-t0:.0f}s)", flush=True)

    fE, fR, hrs = [], [], 0.0
    for fp in sorted(glob.glob(os.path.join(KAGGLE, "unlabeled", "*.parquet")))[:N_SUBJ]:
        acc = pq.read_table(fp, columns=["AccV", "AccML", "AccAP"]).to_pandas().to_numpy(np.float32)
        e, r = epoch_stats(acc)
        del acc
        fE.append(e); fR.append(r); hrs += len(e) * EPOCH / 3600
        print(f"  read {os.path.basename(fp)}  ({time.time()-t0:.0f}s)", flush=True)
    fE = np.concatenate(fE); fR = np.concatenate(fR)
    print(f"free-living: {N_SUBJ} subjects, {hrs:.0f} h\n", flush=True)

    print(f"{'='*104}")
    print("ambulation rule sweep -- 'capture' = fraction of KNOWN-WALKING deFOG on-task "
          "epochs flagged;\n'free' = fraction of 24/7 free-living time flagged; "
          "'ratio' = capture / free = exposure reduction")
    print(f"{'='*104}")
    print(f"{'ENMO >':>8}{'peak/med >':>12}{'capture (deFOG)':>18}{'free-living':>14}"
          f"{'ratio':>9}{'h walked /24h':>16}")
    print("-" * 104)
    best = []
    for em in ENMOS:
        for ra in RATIOS:
            cap = float(((dE > em) & (dR > ra)).mean())
            fre = float(((fE > em) & (fR > ra)).mean())
            if fre <= 0:
                continue
            print(f"{em:>8.3f}{ra:>12.1f}{100*cap:>17.1f}%{100*fre:>13.1f}%"
                  f"{cap/fre:>9.1f}{24*fre:>16.1f}")
            best.append((cap, fre, em, ra))
    print()
    # matched operating points: rules that flag most of the known-walking data
    good = [b for b in best if b[0] >= 0.60]
    if good:
        r = np.array([b[0] / b[1] for b in good])
        f = np.array([b[1] for b in good])
        print(f"across the {len(good)} rules that capture >=60% of known-walking deFOG epochs:")
        print(f"  free-living ambulation  {100*f.min():.1f} - {100*f.max():.1f} %  "
              f"(median {100*np.median(f):.1f} %)")
        print(f"  exposure ratio          {r.min():.1f} - {r.max():.1f}x  "
              f"(median {np.median(r):.1f}x)")
        fm = float(np.median(f))
        print(f"\n  {'operating point (per at-risk hour)':<40}{'alarms / 24 h':>15}"
              f"{'per clock hour':>16}")
        for lbl, fa in [("50 FA/h  (paper monitoring point)", 50.0),
                        ("25 FA/h  (multimodal, recall 0.50)", 25.3),
                        ("20 FA/h", 20.0), ("10 FA/h", 10.0)]:
            pd_ = fa * 24 * fm
            print(f"  {lbl:<40}{pd_:>15.0f}{pd_/24:>16.1f}")
    print("\n  These free-living recordings carry NO freezing labels, so recall cannot be"
          "\n  verified on them; only the exposure denominator is measured here.  And"
          "\n  free-living walking is probably easier than the turn/dual-task provocations,"
          "\n  so the true false-alarm benefit is at least this large.")


if __name__ == "__main__":
    main()
