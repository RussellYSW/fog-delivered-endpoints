"""The contest-winning detector scored as alarms, on the contest's own held-out test recordings.

The Kaggle FoG contest (Salomon et al., Nat Commun 2024) released its public and private test sets with labels
("official solution.csv"). Its README lists the test files of subjects who also appear in the training data; those
are removed here, so every participant scored below was unseen by any model trained on the contest training set.

Two detectors are scored on exactly the same recordings, on the same 1 s decision grid, with the same alarm rule,
credit window and false-alarm budgets as Table 2 (fog_stageK / fog_stageH):

    per-axis     the paper's per-axis gradient-boosted detector, trained on the contest training participants
    winner       the 1st-place model as released, read from a file of per-sample probabilities (see --winner)

    python fog_kaggle_winner.py                       # per-axis detector only; writes data/kaggle_test_*.txt
    python fog_kaggle_winner.py --winner ../../data/kaggle_winner_predictions.npz    # adds the winner (file written by run_kaggle_winner.py)
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FOG_CODE", HERE)
os.environ.setdefault("FOG_KAGGLE", os.path.expanduser("~/Downloads/FoG_data/competition/Competition Dataset"))
import fog_common as F
import fog_stageK as K
import fog_stageH as H

KAGGLE = os.environ["FOG_KAGGLE"]
DATA = os.path.join(HERE, "..", "..", "data")
BUDGETS = (10.0, 20.0)
NATIVE = {"tdcsfog": 128, "defog": 100}
RESAMPLE = {"tdcsfog": (1, 2), "defog": (16, 25)}
_SOL = None


def solution():
    """official solution.csv as {series id: (n x 3 labels, n usage codes)}; usage 0 = Ignored."""
    global _SOL
    if _SOL is None:
        cache = os.path.join(DATA, "_kaggle_solution_cache.npz")
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True); _SOL = z["sol"].item()
        else:
            df = pd.read_csv(os.path.join(KAGGLE, "official solution.csv"))
            sid = df["Id"].str.rsplit("_", n=1).str[0].to_numpy(); tix = df["Id"].str.rsplit("_", n=1).str[1].astype(int).to_numpy()
            lab = df[["StartHesitation", "Turn", "Walking"]].to_numpy(np.int8); use = (df["Usage"] != "Ignored").to_numpy(np.int8)
            _SOL = {}
            order = np.argsort(sid, kind="stable"); sid, tix, lab, use = sid[order], tix[order], lab[order], use[order]
            cut = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
            for a, b in zip(cut[:-1], cut[1:]):
                o = np.argsort(tix[a:b]); assert (tix[a:b][o] == np.arange(b - a)).all(), sid[a]
                _SOL[sid[a]] = (lab[a:b][o], use[a:b][o])
            np.savez_compressed(cache, sol=np.array(_SOL, dtype=object))
    return _SOL


def leak_free_ids():
    drop = set()
    for f in ("overlapping public test files.txt", "overlapping private test files.txt"):
        drop |= {l.strip() for l in open(os.path.join(KAGGLE, f)) if l.strip()}
    return drop


def test_series(cohort):
    """Every held-out test recording of subjects absent from the contest training set."""
    meta = pd.read_csv(os.path.join(KAGGLE, f"{cohort}_metadata.csv")); id2s = dict(zip(meta["Id"].astype(str), meta["Subject"].astype(str)))
    train_subj = {id2s[os.path.basename(f)[:-4]] for f in glob.glob(os.path.join(KAGGLE, "train", cohort, "*.csv"))}
    drop, sol = leak_free_ids(), solution()
    for split in ("public", "private"):
        for fp in sorted(glob.glob(os.path.join(KAGGLE, split, cohort, "*.csv"))):
            Id = os.path.basename(fp)[:-4]
            if Id in drop or Id not in sol: continue
            assert id2s[Id] not in train_subj, Id
            acc = pd.read_csv(fp)[["AccV", "AccML", "AccAP"]].to_numpy(float)
            lab3, use = sol[Id]; assert len(lab3) == len(acc), Id
            yield dict(Id=Id, subj=id2s[Id], split=split, acc_native=acc, lab_native=(lab3 >= 1).any(1).astype(int), use_native=use)


def to64(cohort, x):
    up, dn = RESAMPLE[cohort]
    return resample_poly(x, up, dn, axis=0)


def records(cohort, which):
    """The loader interface fog_stageK.build expects: dict(subj, acc at 64 Hz, lab at 64 Hz)."""
    if which == "train":
        from extract_anticip_multi import rec_kaggle
        yield from rec_kaggle(cohort)
    else:
        for s in test_series(cohort):
            acc = to64(cohort, s["acc_native"]); n = len(s["lab_native"])
            idx = np.clip(np.round(np.arange(len(acc)) * n / len(acc)).astype(int), 0, n - 1)
            yield dict(subj="T:" + s["subj"] + "|" + s["Id"], acc=acc, lab=s["lab_native"][idx])


def build(cohort, which):
    """fog_stageK.build on a chosen set of recordings (same features, grid, labels and episode definition)."""
    old = K.SC.loaders
    K.SC.loaders = lambda: {cohort: (lambda: records(cohort, which))}
    try: recs = K.build(cohort)
    finally: K.SC.loaders = old
    for r in recs:
        if which == "test": r["Id"] = r["subj"].split("|")[1]; r["subj"] = r["subj"].split("|")[0][2:]
    return recs


def per_axis(cohort, test):
    """The paper's K1 per-axis detector, trained once on the contest training participants."""
    tr = build(cohort, "train")
    cnt = {}
    for r in tr: cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    tr = [r for r in tr if cnt[r["subj"]] >= K.MIN_FOG_WIN]
    f = lambda r: np.concatenate([r[k] for k in ("X_mag", "X_ax")], 1)
    X = np.concatenate([f(r) for r in tr]); y = np.concatenate([r["y_on"] for r in tr]); m = ~np.concatenate([r["drop"] for r in tr])
    X, y = X[m], y[m]; w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=2.0, random_state=0).fit(X, y, sample_weight=w)
    return {r["Id"]: clf.predict_proba(f(r))[:, 1] for r in test}, len({r["subj"] for r in tr})


def winner_scores(cohort, test, path):
    """Per-sample winner probabilities -> one score per decision time: the mean over the preceding 1 s."""
    by = np.load(path, allow_pickle=True)["pred"].item()
    out = {}
    for r in test:
        if r["Id"] not in by: continue
        full = by[r["Id"]].max(1).astype(float)                                 # any type of freezing
        fs = NATIVE[cohort]; c = np.concatenate([[0.0], np.cumsum(full)])
        e = np.clip(np.round(r["t"] * fs).astype(int), 1, len(full)); s = np.clip(e - fs, 0, None)
        out[r["Id"]] = (c[e] - c[s]) / np.maximum(e - s, 1)
    return out


def evaluate(test, scores):
    """Table 2 scoring: one threshold for the cohort, best value within the false-alarm budget (fog_stageK.main)."""
    subj = sorted({r["subj"] for r in test})
    b = [[dict(t=r["t"], sc=scores[r["Id"]], ivs=r["ivs"], nonfog_h=r["nonfog_h"]) for r in test if r["subj"] == s and r["Id"] in scores] for s in subj]
    b = [x for x in b if x]; bc = H.calibrate(b)
    res = {}
    for tol, tl in ((2.0, "cue2"), (4.0, "cue4")):
        for src in (b, bc):
            fr = H.froc(src, tol)
            for bu in BUDGETS:
                res[(tl, bu)] = np.nanmax([res.get((tl, bu), np.nan), H.best_at(fr, "timely", bu)])
                if tol == 2.0: res[("recall", bu)] = np.nanmax([res.get(("recall", bu), np.nan), H.best_at(fr, "recall", bu)])
    rows = [r for r in test if r["Id"] in scores]
    y = np.concatenate([r["y_maj"] for r in rows]); p = np.concatenate([scores[r["Id"]] for r in rows])
    res["auc_window"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    return res


def main():
    win = sys.argv[sys.argv.index("--winner") + 1] if "--winner" in sys.argv else None
    L = []
    for c in ("tdcsfog", "defog"):
        t0 = time.time(); test = build(c, "test")
        ep = sum(len(r["ivs"]) for r in test); dur = np.array([b - a for r in test for a, b in r["ivs"]])
        L.append(f"{F.NAME[c]} held-out test set, subjects not in the contest training data: {len({r['subj'] for r in test})} participants, "
                 f"{len(test)} recordings, {sum(r['nonfog_h'] for r in test):.2f} non-freezing hours, {ep} episodes "
                 f"({(dur < 4).mean() * 100:.0f}% shorter than 4 s, median {np.median(dur):.1f} s)")
        arms = {}
        sc, ntr = per_axis(c, test); arms[f"per-axis detector (trained on {ntr} contest training participants)"] = sc
        if win:
            ws = winner_scores(c, test, win)
            if ws: arms[f"contest winner, as released ({len(ws)} of {len(test)} recordings)"] = ws
        L.append(f"{'detector':<62}{'window AUROC':>13}" + "".join(f"{'recall@%g' % b:>11}{'cue<=4s@%g' % b:>12}{'cue<=2s@%g' % b:>12}" for b in BUDGETS))
        for name, s in arms.items():
            R = evaluate(test, s)
            L.append(f"{name:<62}{R['auc_window']:>13.3f}" + "".join(f"{R[('recall', b)]:>11.3f}{R[('cue4', b)]:>12.3f}{R[('cue2', b)]:>12.3f}" for b in BUDGETS))
        L.append(f"   ({time.time() - t0:.0f}s)\n"); print("\n".join(L[-len(arms) - 3:]), flush=True)
    open(os.path.join(DATA, ("kaggle_test_winner" + ("_tdcsfog" if win and "tdcsfog" in win else "") + ".txt") if win else "kaggle_test_peraxis.txt"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
