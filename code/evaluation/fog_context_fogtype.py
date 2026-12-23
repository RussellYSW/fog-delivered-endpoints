"""Detection by freezing type (start hesitation, turning, walking) in tdcsFOG and deFOG.

The two tlvmc cohorts label every freezing episode with the activity it interrupted, but carry no
activity label outside freezing. The per-axis detector is refitted exactly as in the six-cohort
analysis (one threshold per cohort, best recall within budget, alarms credited from 0.5 s before
onset to 8 s after offset) and every episode is attributed to its type.

    python fog_context_fogtype.py
-> data/context_fogtype.txt, data/context_fogtype.npz
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import glob, os, time, warnings, collections
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6
import fog_predict_common as P
import extract_anticip_multi as X

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
TYPES = {1: "start hesitation", 2: "turning", 3: "walking"}
BUDGETS = (10.0, 20.0)


def episode_types(cohort):
    """{(subj, tuple(ivs)): [type per episode]} following rec_kaggle's resampling exactly."""
    meta = pd.read_csv(os.path.join(X.KAGGLE, f"{cohort}_metadata.csv"))
    id2s = dict(zip(meta["Id"].astype(str), meta["Subject"].astype(str)))
    native = 128 if cohort == "tdcsfog" else 100
    up, dn = (1, 2) if native == 128 else (16, 25)
    out = {}
    for fp in sorted(glob.glob(os.path.join(X.KAGGLE, "**", cohort, "*.csv"), recursive=True)):
        df = pd.read_csv(fp)
        if not all(c in df.columns for c in ["AccV", "AccML", "AccAP", "StartHesitation", "Turn", "Walking"]):
            continue
        L = df[["StartHesitation", "Turn", "Walking"]].to_numpy() >= 1
        fr = L.any(1).astype(int)
        typ_raw = np.where(fr > 0, L.argmax(1) + 1, 0)
        n_acc = int(np.ceil(len(df) * up / dn)) if False else len(np.arange(0, len(df) * up // dn))
        # resample_poly output length is ceil(len * up / dn); reproduce it
        from scipy.signal import resample_poly
        n_acc = len(resample_poly(np.zeros(len(df)), up, dn))
        idx = np.clip(np.round(np.arange(n_acc) * len(fr) / n_acc).astype(int), 0, len(fr) - 1)
        lab, typ = fr[idx], typ_raw[idx]
        ivs = F.episodes(lab)
        types = []
        for on, off in ivs:
            a, b = int(round(on * F.FS)), int(round(off * F.FS))
            seg = typ[a:b]; seg = seg[seg > 0]
            types.append(int(np.bincount(seg).argmax()) if len(seg) else 0)
        subj = id2s.get(os.path.splitext(os.path.basename(fp))[0], "F" + os.path.splitext(os.path.basename(fp))[0])
        out[(subj, tuple(np.round(ivs, 3).ravel()))] = types
    return out


def main():
    lines, res = [], {}
    for c in ("tdcsfog", "defog"):
        t0 = time.time()
        recs = K6.build(c)
        cnt = {}
        for r in recs: cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
        subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
        recs = [r for r in recs if r["subj"] in subs]
        ET = episode_types(c)
        matched = 0
        for r in recs:
            key = (r["subj"], tuple(np.round(r["ivs"], 3).ravel()))
            r["types"] = ET.get(key)
            matched += r["types"] is not None
        f = lambda r: np.concatenate([r[k] for k in ("X_mag", "X_ax")], 1)
        for te in subs:
            tr = [r for r in recs if r["subj"] != te]
            Xtr = np.concatenate([f(r)[~r["drop"]] for r in tr]); y = np.concatenate([r["y_on"][~r["drop"]] for r in tr])
            w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
            clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                                 l2_regularization=2.0, random_state=0).fit(Xtr, y, sample_weight=w)
            for r in recs:
                if r["subj"] == te: r["p"] = clf.predict_proba(f(r))[:, 1]
        rows = [r for r in recs if "p" in r and r["types"] is not None]
        types = np.concatenate([r["types"] for r in rows])
        pooled = np.sort(np.concatenate([r["p"] for r in rows]))
        al = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 160), np.linspace(0.5, 1.0, 20)]))
        grid = [float(np.quantile(pooled, 1 - min(a, 1.0))) for a in al]
        sw = [(th, P.score(rows, th, (1, 1), credit=0.5, post=F.WIN_S, refractory=0.0, hyst=1.0)) for th in grid]
        lines.append(f"{F.NAME[c]}: {len(subs)} participants, {len(types)} episodes with a type "
                     f"({matched}/{len(recs)} recordings matched); episodes by type: "
                     + ", ".join(f"{TYPES[k]} {int((types == k).sum())}" for k in TYPES) + f"  ({time.time() - t0:.0f}s)")
        for bud in BUDGETS:
            ok = [(th, sc) for th, sc in sw if sc["hrs"] > 0 and sc["fp"] / sc["hrs"] <= bud and sc["burden"] <= 0.5]
            th, sc = max(ok, key=lambda x: np.isfinite(x[1]["lat"]).mean())
            lat, dur = sc["lat"], sc["dur"]
            lines.append(f"  budget {bud:g} false alarms per non-freezing hour, delivered {sc['fp'] / sc['hrs']:.1f}")
            lines.append(f"  {'type':<18}{'episodes':>9}{'median dur':>11}{'recall':>8}{'cue<=4 s':>9}{'cue<end':>8}{'med lat':>8}")
            for k, name in list(TYPES.items()) + [(None, "all")]:
                m = np.ones(len(lat), bool) if k is None else (types == k)
                if m.sum() == 0: continue
                e = P.endpoints(lat[m], dur[m])
                lines.append(f"  {name:<18}{int(m.sum()):>9}{np.median(dur[m]):>11.1f}{e['recall']:>8.3f}{e['cue4']:>9.3f}"
                             f"{np.mean(lat[m] <= dur[m]):>8.3f}{e['lat_med']:>8.1f}")
                res[(c, bud, name)] = dict(e, n=int(m.sum()), med_dur=float(np.median(dur[m])), cue_end=float(np.mean(lat[m] <= dur[m])))
            lines.append("")
        print("\n".join(lines[-14:]), flush=True)
    txt = "\n".join(lines)
    open(os.path.join(DATA, "context_fogtype.txt"), "w").write(txt + "\n")
    np.savez(os.path.join(DATA, "context_fogtype.npz"), results=np.array(res, dtype=object))
    print("saved context_fogtype.txt")


if __name__ == "__main__":
    main()
