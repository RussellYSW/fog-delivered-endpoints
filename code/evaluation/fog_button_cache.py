"""Per-episode first-alarm latency of the published per-axis detector, six development cohorts.

Same build, features, folds, model and scoring as the six-cohort analysis (Table 2): one threshold
per cohort, the best episode recall whose pooled false-alarm rate is within budget, alarms credited
from 0.5 s before onset to 8 s after offset. Saved per episode so that Figure 6 can combine the
detector with a simulated patient-triggered cue without refitting.

    python fog_button_cache.py
-> data/button_cache.npz : episodes (cohort, budget, subject, duration_s, latency_s), hours (cohort, recorded_h, nonfog_h)
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os, time, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6
import fog_predict_common as P

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
BUDGETS = (10.0, 20.0)
KEYS = ["X_mag", "X_ax"]


def grid(rows, n=160):
    pooled = np.sort(np.concatenate([r["p"] for r in rows]))
    al = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, n), np.linspace(0.5, 1.0, 20)]))
    return np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in al])


def main():
    episodes, hours = [], []
    for c in F.COHORTS:
        t0 = time.time()
        recs = K6.build(c)
        cnt = {}
        for r in recs: cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
        subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
        recs = [r for r in recs if r["subj"] in subs]
        f = lambda r: np.concatenate([r[k] for k in KEYS], 1)
        for te in subs:
            tr = [r for r in recs if r["subj"] != te]
            X = np.concatenate([f(r)[~r["drop"]] for r in tr]); y = np.concatenate([r["y_on"][~r["drop"]] for r in tr])
            if y.sum() < 5: continue
            w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
            clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                                 l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
            for r in recs:
                if r["subj"] == te: r["p"] = clf.predict_proba(f(r))[:, 1]
        rows = [r for r in recs if "p" in r]
        rec_h = sum(len(r["t"]) for r in rows) / 3600; nonfog = sum(r["nonfog_h"] for r in rows)
        hours.append((c, rec_h, nonfog))
        sw = [(th, P.score(rows, th, (1, 1), credit=0.5, post=F.WIN_S, refractory=0.0, hyst=1.0)) for th in grid(rows)]
        for bud in BUDGETS:
            ok = [(th, sc) for th, sc in sw if sc["hrs"] > 0 and sc["fp"] / sc["hrs"] <= bud and sc["burden"] <= 0.5]
            th, sc = max(ok, key=lambda x: np.isfinite(x[1]["lat"]).mean())
            subj = np.concatenate([[r["subj"]] * len(r["ivs"]) for r in rows])
            for s, d, l in zip(subj, sc["dur"], sc["lat"]):
                episodes.append((c, bud, s, float(d), float(l)))
            print(f"{F.NAME[c]:<9} budget {bud:>4.0f}: {len(sc['lat'])} episodes, recall {np.isfinite(sc['lat']).mean():.3f}, "
                  f"cue4 {(sc['lat'] <= 4).mean():.3f}, FA/h {sc['fp'] / sc['hrs']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
    np.savez(os.path.join(DATA, "button_cache.npz"), episodes=np.array(episodes, dtype=object),
             episode_cols=np.array(["cohort", "budget", "subject", "duration_s", "latency_s"]),
             hours=np.array(hours, dtype=object))
    print("saved button_cache.npz")


if __name__ == "__main__":
    main()
