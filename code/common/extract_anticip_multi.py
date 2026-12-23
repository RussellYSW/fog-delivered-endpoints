"""
Build ANTICIPATION feature caches (with onset metadata) for the three new cohorts
(zhang, tdcsfog, defog), in the same format as daph/turning/fogstar_anticip_emb_small.npz,
so temporal_anticipate.py runs on them unchanged. Single lower-back / waist accelerometer ->
one mean-pooled 512-d MOMENT token per 8s window. Resample to 64 Hz.

Cache -> {cohort}_anticip_emb_small.npz : feat [N,512] + meta(subj, fidx, endsamp,
contains, det, dist, rec, file_lab, file_onsets, file_subj).
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('training', 'evaluation')]
import os, glob, sys, numpy as np, pandas as pd
from scipy.signal import resample_poly

try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
except ImportError:
    # Only the MOMENT embedding extractor below needs torch.  The raw cohort loaders
    # (LOADERS) do not, so keep this module importable without a GPU stack.
    from fog_common import torch
    DEV = "cpu"
FS = 64; L = 512; STRIDE = 64; REC = 3.0
MODEL = "AutonLab/MOMENT-1-small"
np.random.seed(0)

# Set FOG_ZHANG / FOG_KAGGLE to run outside the original workstation.
ZHANG = os.environ.get(
    "FOG_ZHANG",
    r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project\r8gmbtv7w2-3\Filtered Data")
KAGGLE = os.environ.get(
    "FOG_KAGGLE",
    r"C:\Users\yxw1259\Downloads\SAFE-FoG_project\SAFE-FoG_project\tlvmc-parkinsons-freezing-gait-prediction")


def get_moment():
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(MODEL, model_kwargs={"task_name": "embedding"})
    m.init(); m.eval(); m.to(DEV); return m


@torch.no_grad()
def embed(model, wins, B=256):     # wins [N,3,L] -> [N,512]
    out = np.zeros((len(wins), 512), np.float32)
    for i in range(0, len(wins), B):
        x = torch.tensor(wins[i:i + B], dtype=torch.float32).to(DEV)
        out[i:i + len(x)] = model(x_enc=x).embeddings.cpu().numpy()
        if (i // B) % 20 == 0: print(f"  emb {i+len(x)}/{len(wins)}", flush=True)
    return out


# ---------- per-cohort recording loaders: yield dict(subj, acc[N,3]@64, lab[N]0/1) ----------
def rec_zhang():
    for subj_dir in sorted(glob.glob(os.path.join(ZHANG, "0*"))):
        sid = "Z" + os.path.basename(subj_dir)
        files = sorted(glob.glob(os.path.join(subj_dir, "task_*.txt")))
        for sub in sorted(glob.glob(os.path.join(subj_dir, "*", ""))):
            files += sorted(glob.glob(os.path.join(sub, "task_*.txt")))
        for fp in files:
            try:
                d = pd.read_csv(fp, header=None, usecols=[46, 47, 48, 60]).to_numpy(float)
            except Exception:
                continue
            acc, lab = d[:, :3], d[:, 3]
            if np.allclose(acc, 0) or len(acc) < 500 * 9:
                continue
            acc = resample_poly(acc, 16, 125, axis=0)
            idx = np.clip(np.round(np.arange(len(acc)) * len(lab) / len(acc)).astype(int), 0, len(lab) - 1)
            yield dict(subj=sid, acc=acc, lab=(lab[idx] >= 0.5).astype(int))


def rec_kaggle(cohort):
    meta = pd.read_csv(os.path.join(KAGGLE, f"{cohort}_metadata.csv"))
    id2s = dict(zip(meta["Id"].astype(str), meta["Subject"].astype(str)))
    native = 128 if cohort == "tdcsfog" else 100
    up, dn = (1, 2) if native == 128 else (16, 25)
    for fp in sorted(glob.glob(os.path.join(KAGGLE, "**", cohort, "*.csv"), recursive=True)):
        Id = os.path.splitext(os.path.basename(fp))[0]
        df = pd.read_csv(fp)
        if not all(c in df.columns for c in ["AccV", "AccML", "AccAP", "StartHesitation", "Turn", "Walking"]):
            continue
        acc = df[["AccV", "AccML", "AccAP"]].to_numpy(float)
        fr = (df[["StartHesitation", "Turn", "Walking"]].to_numpy() >= 1).any(1).astype(int)
        # The published six-cohort analyses (Tables 1, 2, S6, S7, Figures 1, 3) use the deFOG
        # labels as released: 28 participants with enough freezing, 1191 episodes. Setting the
        # Valid/Task mask (FOG_DEFOG_MASK=1) treats out-of-task or invalid samples as freeze-free
        # and shrinks the sample to 24 participants and 763 episodes; it is off by default so
        # that every table and figure describes the same sample.
        if cohort == "defog" and "Valid" in df.columns and os.environ.get("FOG_DEFOG_MASK", "0") == "1":
            valid = (df["Valid"].astype(str).str.lower().eq("true").to_numpy() &
                     df["Task"].astype(str).str.lower().eq("true").to_numpy())
            fr = np.where(valid, fr, 0)          # non-valid -> treat as no-freeze
        acc = resample_poly(acc, up, dn, axis=0)
        idx = np.clip(np.round(np.arange(len(acc)) * len(fr) / len(acc)).astype(int), 0, len(fr) - 1)
        yield dict(subj=id2s.get(Id, "F" + Id), acc=acc, lab=fr[idx])


LOADERS = {"zhang": rec_zhang, "tdcsfog": lambda: rec_kaggle("tdcsfog"),
           "defog": lambda: rec_kaggle("defog")}


def build(cohort, model):
    cache = f"{cohort}_anticip_emb_small.npz"
    if os.path.exists(cache): print("exists", cache); return
    subj, fidx, endsamp, contains, det, dist, rec = [], [], [], [], [], [], []
    file_lab, file_onsets, file_subj = [], [], []
    wins = []
    fi = 0
    for R in LOADERS[cohort]():
        acc, lab = R["acc"], R["lab"]
        ons = np.where((lab[1:] == 1) & (lab[:-1] == 0))[0] + 1
        offs = np.where((lab[:-1] == 1) & (lab[1:] == 0))[0] + 1
        file_lab.append(lab); file_onsets.append(ons); file_subj.append(R["subj"])
        n = len(lab)
        for st in range(0, n - L + 1, STRIDE):
            en = st + L; seg = lab[st:en]
            wins.append(acc[st:en].T.astype(np.float32))
            cf = bool((seg == 1).any()); dl = 1 if (seg == 1).mean() >= 0.5 else 0
            nxt = ons[ons >= en]; ds = (nxt[0] - (en - 1)) / FS if len(nxt) else np.inf
            prevoff = offs[offs <= en - 1]
            inrec = bool(len(prevoff) and ((en - 1) - prevoff[-1]) / FS < REC)
            subj.append(R["subj"]); fidx.append(fi); endsamp.append(en - 1)
            contains.append(cf); det.append(dl); dist.append(ds); rec.append(inrec)
        fi += 1
    wins = np.stack(wins)
    print(f"[{cohort}] {len(wins)} windows, {fi} recordings, "
          f"onsets {sum(len(o) for o in file_onsets)}, subjects {len(set(subj))}")
    feat = embed(model, wins)
    meta = dict(subj=np.array(subj), fidx=np.array(fidx), endsamp=np.array(endsamp),
                contains=np.array(contains), det=np.array(det),
                dist=np.array(dist, dtype=float), rec=np.array(rec),
                file_lab=np.array(file_lab, dtype=object),
                file_onsets=np.array(file_onsets, dtype=object),
                file_subj=np.array(file_subj))
    np.savez(cache, feat=feat, meta=meta)
    print("cached", cache, feat.shape)


if __name__ == "__main__":
    cohorts = sys.argv[1:] or ["zhang", "tdcsfog", "defog"]
    model = get_moment()
    for c in cohorts:
        build(c, model)
