"""Explicit allowlist of tests with no model fitting, optimizer steps, or downloads."""
import argparse,sys,unittest
from pathlib import Path
MODULES=['test_v5','test_v6','test_v10_no_training','test_v11_no_training','test_v12_no_training','test_v13_no_training','test_v14_no_training','test_v15_no_training','test_v16_no_training','test_v17_no_training','test_v18_no_training','test_v19_no_training','test_alignment_v19_no_training','test_v20_no_training','test_r0_safety','test_acoustic_similarity_v40','test_ne_brain_v11_no_training']
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base-only',action='store_true',help='Skip test modules requiring torch');a=p.parse_args()
    root=Path(__file__).resolve().parent;sys.path.insert(0,str(root/'tests'))
    import os
    os.chdir(root)
    mods=['test_v5','test_v6','test_v12_no_training','test_v13_no_training','test_v14_no_training','test_v15_no_training','test_v16_no_training','test_v18_no_training','test_v19_no_training.GraphChecks','test_v20_no_training','test_r0_safety','test_acoustic_similarity_v40','test_ne_brain_v11_no_training'] if a.base_only else MODULES
    suite=unittest.TestLoader().loadTestsFromNames(mods)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
