"""Run the contest-winning models exactly as released, on the held-out test recordings.

The winner's own submission notebook (Zenodo 10.5281/zenodo.10959560, "Competition Code/1st place") is executed
unchanged apart from three things: the Kaggle input paths are pointed at local folders, the plotting cell is
dropped, and the final table is saved per recording instead of as one CSV. The eight released weight files are
used as they are (four models for tdcsFOG, four for deFOG, averaged, as in the winning submission).

    .venv_tf/bin/python run_kaggle_winner.py
-> data/kaggle_winner_predictions.npz   {recording id: n x 3 probabilities (StartHesitation, Turn, Walking)}
"""
import os, re, sys, time
os.environ.setdefault("MPLBACKEND", "Agg"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FOG_KAGGLE", os.path.expanduser("~/Downloads/FoG_data/competition/Competition Dataset"))
KAGGLE = os.environ["FOG_KAGGLE"]
WIN = os.path.expanduser("~/Downloads/FoG_data/competition/zenodo_10959560/Competition Code/1st place")
ONLY = os.environ.get("WINNER_ONLY", "")                      # "tdcsfog" runs the four tdcsFOG models only
STAGE = os.path.join(HERE, "..", "..", "data", "_kaggle_stage" + ("_" + ONLY if ONLY else ""), "test")
OUT = os.path.join(HERE, "..", "..", "data", "kaggle_winner_predictions" + ("_" + ONLY if ONLY else "") + ".npz")


def stage():
    """Symlinks to the test recordings of subjects who are not in the contest training data."""
    drop = set()
    for f in ("overlapping public test files.txt", "overlapping private test files.txt"):
        drop |= {l.strip() for l in open(os.path.join(KAGGLE, f)) if l.strip()}
    n = {}
    for c in ("tdcsfog", "defog"):
        d = os.path.join(STAGE, c); os.makedirs(d, exist_ok=True)
        for old in os.listdir(d): os.remove(os.path.join(d, old))
        for split in ("public", "private"):
            for f in sorted(os.listdir(os.path.join(KAGGLE, split, c))):
                if f.endswith(".csv") and f[:-4] not in drop:
                    os.symlink(os.path.join(KAGGLE, split, c, f), os.path.join(d, f))
        n[c] = len(os.listdir(d))
    return n


def _progress(ids, name):
    t0 = time.time()
    for k, i in enumerate(ids):
        if k % 10 == 0: print(f"   [{name}] recording {k + 1}/{len(ids)}  ({time.time() - t0:.0f}s)", flush=True)
        yield i


def main():
    print("staged", stage(), flush=True)
    src = open(os.path.join(WIN, "submission_code.py")).read()
    cells = src.split("\n\n# ---- cell ----\n")
    cells = [c for c in cells if "plt.figure" not in c]                                        # the plotting cell
    if ONLY == "tdcsfog":                                                                      # models 1-4; the deFOG cells use 12096-sample blocks
        first = next(i for i, c in enumerate(cells) if "'block_size': 12096" in c)
        cells = cells[:first] + [c for c in cells[first:] if "pd.concat(all_submissions)" in c]
    src = "\n\n".join(cells)
    src = src.replace("/kaggle/input/tlvmc-parkinsons-freezing-gait-prediction/test", os.path.abspath(STAGE))
    src, k = re.subn(r"/kaggle/input/parkinsons-free[a-z]*-models-\d+/", os.path.join(WIN, "submission_model_weights") + "/", src)
    assert k == (4 if ONLY else 8), k                                                                           # the eight weight files
    assert "/kaggle/" not in src
    src = src.replace("submission.to_csv('submission.csv', index=False)", "pass")
    n_model = 0
    def tag(m):
        nonlocal n_model; n_model += 1
        which = m.group(1)
        return f"for Id in _progress({which}, 'model {n_model} of 8, {which}'):"
    src = re.sub(r"for Id in (tsfog_ids|defog_ids):", tag, src)
    ns = {"_progress": _progress, "__name__": "winner"}
    t0 = time.time()
    exec(compile(src, "submission_code.py", "exec"), ns)
    sub = ns["submission"]
    sid = sub["Id"].str.rsplit("_", n=1).str[0].to_numpy(); tix = sub["Id"].str.rsplit("_", n=1).str[1].astype(int).to_numpy()
    P = sub[["StartHesitation", "Turn", "Walking"]].to_numpy(np.float32)
    out = {}
    order = np.argsort(sid, kind="stable"); sid, tix, P = sid[order], tix[order], P[order]
    cut = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        o = np.argsort(tix[a:b]); assert (tix[a:b][o] == np.arange(b - a)).all()
        out[sid[a]] = P[a:b][o]
    np.savez_compressed(OUT, pred=np.array(out, dtype=object))
    print(f"saved {len(out)} recordings, {sum(len(v) for v in out.values())} samples -> {os.path.abspath(OUT)}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
