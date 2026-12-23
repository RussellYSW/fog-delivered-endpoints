"""Shared pieces for the prediction-target experiment.

Question: does training the detector to fire in the seconds BEFORE an annotated onset, rather
than after it, deliver earlier cues at the same false-alarm rate?

Targets (all trained with the same model, features, folds and alarm rule):
  detect      the published target (window label or onset label, per pipeline)
  predict L   positive when the window ends within L s before onset; windows inside the
              episode and 3 s after its end are excluded from training, as is 1 s before
              the positive block, so the model is never asked to separate a pre-onset
              window from an adjacent one
  both L      positive from L s before onset to the end of the episode

Scoring is identical for every arm: an alarm is credited to an episode if it starts between
CREDIT s before onset and WIN s after offset, so an anticipatory alarm counts for every arm and
is never a false alarm for any arm. Latency is measured from the annotated onset and can be
negative.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('training', 'evaluation')]
import numpy as np
import fog_common as F

CREDIT = 3.0        # seconds before onset in which an alarm is credited, all arms


def targets(t, ivs, base, L_list=(1.0, 2.0, 3.0)):
    """-> {arm: (y, keep)} for one recording. `base` is the published target for 'detect'."""
    out = {"detect": (base.astype(np.int8), np.ones(len(t), bool))}
    for L in L_list:
        for kind in ("predict", "both"):
            y = np.zeros(len(t), np.int8); keep = np.ones(len(t), bool)
            for on, off in ivs:
                pre = (t >= on - L) & (t < on)
                infog = (t >= on) & (t <= off)
                y[pre] = 1
                if kind == "both":
                    y[infog] = 1
                else:
                    keep &= ~infog
                keep &= ~((t > off) & (t <= off + 3.0))
                keep &= ~((t >= on - L - 1.0) & (t < on - L))
            out[f"{kind} {L:g} s"] = (y, keep)
    return out


def score(rows, th, conf, credit=CREDIT, post=2.0, refractory=3.0, hyst=0.9):
    """Pooled counts for a list of recordings at one threshold.

    rows: dicts with p (score), t (s), ivs, nonfog_h.
    Returns episode-level outcomes so that any endpoint can be derived afterwards.
    """
    lat, dur = [], []
    fp = 0; hrs = 0.0; w_al = 0; w_tot = 0
    for r in rows:
        a = F.alarm_starts(r["p"], r["t"], th, n_of_m=conf, thr_lo=th * hyst, refractory=refractory)
        hrs += r["nonfog_h"]; w_al += int((r["p"] >= th).sum()); w_tot += len(r["p"])
        ok = np.zeros(len(a), bool)
        for on, off in r["ivs"]:
            hit = ((a >= on - credit) & (a <= off + post)) if len(a) else np.zeros(0, bool)
            if len(a):
                ok |= hit
            lat.append(float(a[hit].min() - on) if hit.any() else np.nan)
            dur.append(float(off - on))
        fp += int((~ok).sum()) if len(a) else 0
    return dict(lat=np.array(lat), dur=np.array(dur), fp=fp, hrs=hrs,
                burden=w_al / max(w_tot, 1))


def endpoints(lat, dur):
    n = len(lat); det = np.isfinite(lat)
    e = dict(n=n, recall=det.mean() if n else np.nan,
             cue_pre=(lat <= 0).mean() if n else np.nan,
             cue2=(lat <= 2).mean() if n else np.nan,
             cue4=(lat <= 4).mean() if n else np.nan,
             cue_end=(lat <= np.minimum(4.0, dur)).mean() if n else np.nan,
             lat_med=float(np.nanmedian(lat)) if det.any() else np.nan)
    for tag, m in (("short", dur < 4), ("long", dur >= 4)):
        e[f"recall_{tag}"] = det[m].mean() if m.any() else np.nan
        e[f"cue4_{tag}"] = (lat[m] <= 4).mean() if m.any() else np.nan
        e[f"n_{tag}"] = int(m.sum())
    return e


def window_auc(rows, key_y="y", key_keep="keep"):
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([r[key_y][r[key_keep]] for r in rows])
    p = np.concatenate([r["p"][r[key_keep]] for r in rows])
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def fmt_row(name, e, fa, auc=np.nan):
    return (f"{name:<14}{e['recall']:>8.3f}{e['cue_pre']:>9.3f}{e['cue2']:>8.3f}{e['cue4']:>8.3f}"
            f"{e['cue_end']:>9.3f}{e['lat_med']:>9.2f}{fa:>7.1f}{auc:>8.3f}   "
            f"short {e['recall_short']:.2f}/{e['cue4_short']:.2f} (n={e['n_short']})  "
            f"long {e['recall_long']:.2f}/{e['cue4_long']:.2f} (n={e['n_long']})")


HEADER = (f"{'arm':<14}{'recall':>8}{'cue<=0':>9}{'cue<=2':>8}{'cue<=4':>8}{'cue<end':>9}"
          f"{'med lat':>9}{'FA/h':>7}{'winAUC':>8}   by duration: recall/cue<=4")
