"""Per-participant AUROC, episode recall and cueing within 4 s for the arms shown in Table 3, saved for the figures.
Same fits and the same sweep-stop rule as fog_multimodal_stats.py (cap 8 false alarms per non-freezing hour).

    python fog_multimodal_perpart.py  -> data/multimodal_perpart.npz
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections, os, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
import fog_multimodal_stats as MS

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "multimodal_perpart.npz")
KEEP = {"zhang": ["IMU", "EEG+EMG+SC", "EMG+SC+IMU", "EEG+EMG+SC+IMU"],
        "weargait": ["insole only", "13 inertial units", "insole + 13 inertial"]}


def run(tag):
    if tag == "zhang":
        import fog_multimodal as M; arms = MS.zhang_arms
    else:
        import fog_multimodal_weargait as M; arms = MS.weargait_arms
    recs, names, owner = M.load(False); recs = M.normalise(recs)
    ep = collections.Counter()
    for r in recs: ep[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if ep[r["subj"]] >= M.MIN_EP]
    subs = sorted({r["subj"] for r in recs}); out = {}
    for nm, sel in arms(names, owner):
        if nm not in KEEP[tag]: continue
        for r in recs: r.pop("p", None)
        M.run(recs, sel)
        auc = {}
        for s in subs:
            rows = [r for r in recs if r["subj"] == s]
            y = np.concatenate([r["fog"].astype(int) for r in rows]); p = np.concatenate([r["p"] for r in rows])
            auc[s] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        Cm, Cc = MS.curve(M, recs, None, 0.0), MS.curve(M, recs, 4.0, 0.0)
        mon, cue = MS.at_rate(Cm, MS.MATCH_FA), MS.at_rate(Cc, MS.MATCH_FA)
        out[nm] = dict(subs=subs, auc=[auc[s] for s in subs], recall=[mon[s][0] / max(mon[s][1], 1) for s in subs],
                       cue=[cue[s][0] / max(cue[s][1], 1) for s in subs], n_ep=[mon[s][1] for s in subs])
        print(tag, nm, "median AUROC %.3f, pooled recall %.3f, cue %.3f" % (np.nanmedian(out[nm]["auc"]),
              sum(mon[s][0] for s in subs) / sum(mon[s][1] for s in subs), sum(cue[s][0] for s in subs) / sum(cue[s][1] for s in subs)), flush=True)
    return out


if __name__ == "__main__":
    res = {t: run(t) for t in ("weargait", "zhang")}
    np.savez(OUT, results=np.array(res, dtype=object)); print("saved", os.path.normpath(OUT))
