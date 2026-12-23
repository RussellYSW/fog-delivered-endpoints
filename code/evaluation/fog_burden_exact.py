"""Per-participant device episode counts under exactly the fog_endpoints.py definition.

fog_endpoints.py merges alarm starts within 10 s before counting false alarms, so its threshold
sweep can stop one grid step away from a sweep on unmerged alarms. The manuscript quotes that
definition (235 events against 323 in Zhang, 23 against 77 in WearGait-PD). This script repeats
it with participant identifiers attached, so the figure shows the same counts as the text.

    python fog_burden_exact.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections, os, warnings
import numpy as np
import fog_common as F
import fog_endpoints as E

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "burden_exact.txt")


def main():
    lines = ["cohort       subject  annotated  device"]
    for name, mod in (("Zhang", "fog_multimodal"), ("WearGait-PD", "fog_multimodal_weargait")):
        M = __import__(mod)
        recs, names, owner = M.load(False)
        recs = M.normalise(recs)
        e = collections.Counter()
        for r in recs: e[r["subj"]] += len(r["ivs"])
        recs = [r for r in recs if e[r["subj"]] >= M.MIN_EP]
        for r in recs: r.pop("p", None)
        M.run(recs, np.ones(len(names), bool))
        # score() builds its threshold grid from all recordings pooled and walks participants in
        # order of first appearance, so it is called once and its rows are matched to that order
        subjects = list(dict.fromkeys(r["subj"] for r in recs))
        T, lat, burden = E.score(M, recs, 8.0, (8, 12))
        assert len(burden) == len(subjects), (len(burden), len(subjects))
        tot_d = tot_t = 0
        for s, (dev_n, tru_n) in zip(subjects, burden):
            lines.append(f"{name:<12} {s:<8} {tru_n:>9} {dev_n:>7}")
            tot_d += dev_n; tot_t += tru_n
        lines.append(f"{name:<12} total    {tot_t:>9} {tot_d:>7}")
        print(lines[-1], flush=True)
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("saved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
