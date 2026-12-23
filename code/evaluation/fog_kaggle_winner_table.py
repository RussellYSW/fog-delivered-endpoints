"""Appendix table: the contest winner against the per-axis detector on the contest's held-out test participants.

Same recordings, decision grid, alarm rule, credit window and budgets for both detectors (fog_kaggle_winner.py).
The operating point is the Table 2 rule: one threshold per cohort, the best value within the false-alarm budget,
raw or rank-calibrated scores, whichever is higher. Intervals are 95% percentile intervals from a subject-level
bootstrap (4000 replicates) with the threshold held at the full-sample operating point.

    python fog_kaggle_winner_table.py   -> data/kaggle_winner_table.txt, data/kaggle_winner_table.npz
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.argv = sys.argv[:1]
import fog_kaggle_winner as W
F, H = W.F, W.H
PRED = os.path.join(W.DATA, "kaggle_winner_predictions.npz")
RNG = np.random.default_rng(0); NB = 4000


def bundles(test, scores):
    subj = sorted({r["subj"] for r in test})
    return subj, [[dict(t=r["t"], sc=scores[r["Id"]], ivs=r["ivs"], nonfog_h=r["nonfog_h"]) for r in test if r["subj"] == s] for s in subj]


def operating_point(b, key, tol, budget):
    """(bundle variant, threshold) that H.best_at would report, so episode outcomes can be recovered."""
    best = (-1, None, None)
    for src in (b, H.calibrate(b)):
        pooled = np.sort(np.concatenate([r["sc"] for recl in src for r in recl]))
        alphas = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, 220), np.linspace(0.5, 1.0, 20)]))
        for th in (float(np.quantile(pooled, 1 - min(a, 1.0))) for a in alphas):
            r = F.score_bundle(src, th, tol=tol, guard_post=F.WIN_S)
            if r["fa"] <= budget and r["burden"] <= 0.5 and np.isfinite(r[key]) and r[key] > best[0]: best = (r[key], src, th)
    return best


def outcomes(src, th, tol):
    """Per participant: (episodes, detected, cued within tol, false alarms, non-freezing hours)."""
    out = []
    for recl in src:
        n = det = tim = fp = 0; h = 0.0
        for r in recl:
            st = F.alarm_starts(r["sc"], r["t"], th); h += r["nonfog_h"]; ok = np.zeros(len(st), bool)
            for on, off in r["ivs"]:
                n += 1; ins = (st >= on - 0.5) & (st <= off + F.WIN_S); ok |= ins
                det += bool(ins.any()); tim += bool(((st >= on - 0.5) & (st <= on + tol)).any())
            fp += int((~ok).sum())
        out.append((n, det, tim, fp, h))
    return np.array(out, float)


def ci(o, col):
    idx = RNG.integers(0, len(o), (NB, len(o))); v = o[idx][:, :, col].sum(1) / np.maximum(o[idx][:, :, 0].sum(1), 1)
    return np.percentile(v, [2.5, 97.5]), idx


def main():
    pred = np.load(PRED, allow_pickle=True)["pred"].item(); sol = W.solution(); L = []; res = {}
    for c in ("tdcsfog", "defog"):
        test = W.build(c, "test"); dur = np.array([b - a for r in test for a, b in r["ivs"]])
        Y, Pm = [], []
        for s in W.test_series(c):
            lab3, use = sol[s["Id"]]; m = use == 1; Y.append((lab3[m] >= 1).any(1)); Pm.append(pred[s["Id"]][m].max(1))
        Y, Pm = np.concatenate(Y), np.concatenate(Pm)
        L += [f"{F.NAME[c]}: {len({r['subj'] for r in test})} held-out participants, {len(test)} recordings, {sum(r['nonfog_h'] for r in test):.2f} non-freezing h, "
              f"{len(dur)} episodes ({(dur < 4).mean() * 100:.0f}% shorter than 4 s)",
              f"   winner, per sample on scored samples: AUROC {roc_auc_score(Y, Pm):.3f}, sensitivity {((Pm >= .5) & Y).sum() / Y.sum():.3f}, specificity {((Pm < .5) & ~Y).sum() / (~Y).sum():.3f} at 0.5"]
        arms = {"per-axis": W.per_axis(c, test)[0], "winner": W.winner_scores(c, test, PRED)}
        for bud in W.BUDGETS:
            L.append(f"   --- {bud:g} false alarms per non-freezing hour ---")
            keep = {}
            for name, sc in arms.items():
                subj, b = bundles(test, sc)
                y = np.concatenate([r["y_maj"] for r in test]); p = np.concatenate([sc[r["Id"]] for r in test]); auc = roc_auc_score(y, p)
                row = f"   {name:<10} window AUROC {auc:.3f}"
                for key, tol, col, lab in (("recall", 2.0, 1, "episode recall"), ("timely", 4.0, 2, "cue within 4 s"), ("timely", 2.0, 2, "cue within 2 s")):
                    val, src, th = operating_point(b, key, tol, bud); o = outcomes(src, th, tol); (lo, hi), _ = ci(o, col)
                    assert abs(o[:, col].sum() / o[:, 0].sum() - val) < 1e-9
                    keep[(name, lab)] = o[:, [0, col]]; res[(c, bud, name, lab)] = (val, lo, hi, o[:, 3].sum() / o[:, 4].sum())
                    row += f" | {lab} {val:.3f} ({lo:.3f} to {hi:.3f}), {int(o[:, col].sum())}/{int(o[:, 0].sum())}, FA/h {o[:, 3].sum() / o[:, 4].sum():.1f}"
                L.append(row)
            for lab in ("episode recall", "cue within 4 s", "cue within 2 s"):
                a, w = keep[("per-axis", lab)], keep[("winner", lab)]; idx = RNG.integers(0, len(a), (NB, len(a)))
                dd = w[idx][:, :, 1].sum(1) / w[idx][:, :, 0].sum(1) - a[idx][:, :, 1].sum(1) / a[idx][:, :, 0].sum(1)
                d0 = w[:, 1].sum() / w[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum(); lo, hi = np.percentile(dd, [2.5, 97.5])
                L.append(f"      winner minus per-axis, {lab}: {d0:+.3f} ({lo:+.3f} to {hi:+.3f})"); res[(c, bud, "diff", lab)] = (d0, lo, hi)
        L.append("")
    txt = "\n".join(L); print(txt)
    open(os.path.join(W.DATA, "kaggle_winner_table.txt"), "w").write(txt + "\n"); np.savez(os.path.join(W.DATA, "kaggle_winner_table.npz"), res=np.array(res, dtype=object))


if __name__ == "__main__":
    main()
