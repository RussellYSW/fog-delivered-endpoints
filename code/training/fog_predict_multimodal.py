"""Prediction target against detection target, multimodal cohorts (all features).

    python fog_predict_multimodal.py zhang|weargait
Writes data/predict_<cohort>.txt and .npz.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import collections, os, sys, time, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import fog_predict_common as P

warnings.filterwarnings("ignore")
name = sys.argv[1]
M = __import__("fog_multimodal" if name == "zhang" else "fog_multimodal_weargait")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
CAPS = (8.0, 20.0)
q = np.unique(np.concatenate([np.geomspace(1e-4, .5, 40), np.linspace(.5, 1., 10)]))


def sweep_stop(by, cap):
    """Per-participant threshold: most sensitive value whose delivered rate stays within cap."""
    pooled = np.concatenate([r["p"] for rows in by.values() for r in rows])
    G = np.quantile(pooled, 1 - q)
    thr = {}
    for s, rows in by.items():
        chosen = None
        for th in G:
            sc = P.score(rows, th, M.CONF)
            if sc["hrs"] > 0 and sc["fp"] / sc["hrs"] > cap:
                chosen = chosen if chosen is not None else th
                break
            chosen = th
        thr[s] = chosen
    return thr


def main():
    t0 = time.time()
    recs, names, owner = M.load(False)
    recs = M.normalise(recs)
    e = collections.Counter()
    for r in recs: e[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if e[r["subj"]] >= M.MIN_EP]
    subs = sorted({r["subj"] for r in recs})
    for r in recs:
        r["T"] = P.targets(r["t"], r["ivs"], r["fog"])
    arms = list(recs[0]["T"])
    lines = [f"{M.__name__}: {len(subs)} participants, {sum(len(r['ivs']) for r in recs)} episodes, "
             f"{recs[0]['Z'].shape[1]} features; alarm rule {M.CONF[0]}-of-{M.CONF[1]}, credit window "
             f"[onset-{P.CREDIT:g} s, offset+2 s] for every arm", ""]
    print(lines[0], flush=True)
    results = {}
    for arm in arms:
        for r in recs:
            r["y"], r["keep"] = r["T"][arm]
        for te in subs:
            tr = [r for r in recs if r["subj"] != te]
            X = np.concatenate([r["Z"][r["keep"]] for r in tr])
            y = np.concatenate([r["y"][r["keep"]] for r in tr])
            w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
            clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                                 l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
            for r in recs:
                if r["subj"] == te:
                    r["p"] = clf.predict_proba(r["Z"])[:, 1]
        aucs = []
        for s in subs:
            rows = [r for r in recs if r["subj"] == s]
            try: aucs.append(P.window_auc(rows))
            except Exception: pass
        by = collections.defaultdict(list)
        for r in recs: by[r["subj"]].append(r)
        for cap in CAPS:
            thr = sweep_stop(by, cap)
            lat, dur, fp, hrs = [], [], 0, 0.0
            for s, rows in by.items():
                sc = P.score(rows, thr[s], M.CONF)
                lat.append(sc["lat"]); dur.append(sc["dur"]); fp += sc["fp"]; hrs += sc["hrs"]
            lat = np.concatenate(lat); dur = np.concatenate(dur)
            ep = P.endpoints(lat, dur)
            results[(arm, cap)] = dict(ep, fa=fp / hrs, auc=float(np.nanmedian(aucs)), lat=lat, dur=dur)
        print(f"  {arm:<14} done ({time.time() - t0:.0f}s)", flush=True)
    for cap in CAPS:
        lines += [f"--- cap {cap:g} false alarms per non-freezing hour (per-participant sweep-stop) ---", P.HEADER]
        for arm in arms:
            R = results[(arm, cap)]
            lines.append(P.fmt_row(arm, R, R["fa"], R["auc"]))
        lines.append("")
    lines.append("winAUC: median over held-out participants of the AUROC for that arm's own training target "
                 "(target windows against freeze-free windows outside the excluded guards).")
    txt = "\n".join(lines)
    open(os.path.join(DATA, f"predict_{name}.txt"), "w").write(txt + "\n")
    np.savez(os.path.join(DATA, f"predict_{name}.npz"), results=np.array(results, dtype=object))
    print(txt)


if __name__ == "__main__":
    main()
