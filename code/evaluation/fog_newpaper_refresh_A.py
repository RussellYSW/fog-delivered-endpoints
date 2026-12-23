"""Recompute only section A of fog_newpaper_results.py (reported against delivered, six cohorts)
from the current stats_axis.npz and auroc_ci.npz, and update that key in data/newpaper.npz.

    python fog_newpaper_refresh_A.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os
import numpy as np
import fog_newpaper_results as NP

NP.section_A()
z = dict(np.load(NP.OUT, allow_pickle=True))
z["A_auc_illusion"] = np.array(NP.R["A_auc_illusion"], dtype=object)
np.savez(NP.OUT, **z)
print("updated A_auc_illusion in", os.path.normpath(NP.OUT))
