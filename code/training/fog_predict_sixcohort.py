"""Prediction target against detection target, six single-accelerometer cohorts (per-axis features).

    python fog_predict_sixcohort.py daphnet turning ...
Writes data/predict_six_<cohort>.txt and .npz per cohort. One threshold per cohort, chosen as
the best value on the grid whose pooled false-alarm rate is within budget, as in the published
six-cohort analysis.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import os, sys, time, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6
import fog_predict_common as P

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
BUDGETS = (10.0, 20.0)
KEYS = ["X_mag", "X_ax"]                     # K1 per-axis features, the published detector
CONF = (1, 1)                                # the six-cohort pipeline fires on a single window


def grid(rows, n=160):
    pooled = np.sort(np.concatenate([r["p"] for r in rows]))
    al = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, n), np.linspace(0.5, 1.0, 20)]))
    return np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in al])


def main(c):
    t0 = time.time()
    recs = K6.build(c)
    cnt = {}
    for r in recs: cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
    recs = [r for r in recs if r["subj"] in subs]
    f = lambda r: np.concatenate([r[k] for k in KEYS], 1)
    for r in recs:
        r["T"] = P.targets(r["t"], r["ivs"], r["y_on"])
        r["T"]["detect"] = (r["y_on"], ~r["drop"])           # published onset target with its guards
    arms = list(recs[0]["T"])
    lines = [f"{F.NAME[c]}: {len(subs)} participants, {sum(len(r['ivs']) for r in recs)} episodes, per-axis "
             f"features, 1 s decision grid; credit window [onset-{P.CREDIT:g} s, offset+{F.WIN_S:g} s] for every arm", ""]
    print(lines[0], flush=True)
    results = {}
    for arm in arms:
        for r in recs: r["y"], r["keep"] = r["T"][arm]
        for te in subs:
            tr = [r for r in recs if r["subj"] != te]
            X = np.concatenate([f(r)[r["keep"]] for r in tr]); y = np.concatenate([r["y"][r["keep"]] for r in tr])
            if y.sum() < 5: continue
            w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
            clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                                 l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
            for r in recs:
                if r["subj"] == te: r["p"] = clf.predict_proba(f(r))[:, 1]
        rows = [r for r in recs if "p" in r]
        aucs = []
        for s in subs:
            try: aucs.append(P.window_auc([r for r in rows if r["subj"] == s]))
            except Exception: pass
        sw = []
        for th in grid(rows):
            sc = P.score(rows, th, CONF, post=F.WIN_S, refractory=0.0, hyst=1.0)
            sw.append((th, sc))
        for bud in BUDGETS:
            ok = [(th, sc) for th, sc in sw if sc["hrs"] > 0 and sc["fp"] / sc["hrs"] <= bud and sc["burden"] <= 0.5]
            if not ok: continue
            th, sc = max(ok, key=lambda x: np.isfinite(x[1]["lat"]).mean())     # best recall within budget
            ep = P.endpoints(sc["lat"], sc["dur"])
            results[(arm, bud)] = dict(ep, fa=sc["fp"] / sc["hrs"], auc=float(np.nanmedian(aucs)), lat=sc["lat"], dur=sc["dur"])
        print(f"  {arm:<14} done ({time.time() - t0:.0f}s)", flush=True)
        for r in recs: r.pop("p", None)
    for bud in BUDGETS:
        lines += [f"--- budget {bud:g} false alarms per non-freezing hour (one threshold per cohort, best recall within budget) ---", P.HEADER]
        for arm in arms:
            if (arm, bud) in results:
                R = results[(arm, bud)]; lines.append(P.fmt_row(arm, R, R["fa"], R["auc"]))
        lines.append("")
    txt = "\n".join(lines)
    open(os.path.join(DATA, f"predict_six_{c}.txt"), "w").write(txt + "\n")
    np.savez(os.path.join(DATA, f"predict_six_{c}.npz"), results=np.array(results, dtype=object))
    print(txt, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
