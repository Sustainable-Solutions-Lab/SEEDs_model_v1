"""Independent preparation entrypoint. Does not change CFG or invoke a solver.

From new_clear: python S0_56_prepare_pasture_feed_inputs.py
The default data directory is input/Land/Feed_pasture/candidates_20261019.
Use --root to point to an extracted package. Source downloads are separate.
"""
from config_paths import get_data_path
from pathlib import Path
import argparse,subprocess,sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--skip-raster',action='store_true');p.add_argument('--contract-only',action='store_true');a=p.parse_args()
    if a.root is None:
        from config_paths import get_input_base
        a.root=Path(get_data_path('candidates_20261019'))
    scripts=Path(__file__).resolve().parent/'pasture_feed_preprocessing'
    if not scripts.exists():scripts=Path(__file__).resolve().parent
    for name in ([] if a.contract_only else ['prepare_pasture_feed.py','prepare_piipponen.py','prepare_residue.py']):
        cmd=[sys.executable,str(scripts/name),'--root',str(a.root)]
        if name=='prepare_pasture_feed.py' and a.skip_raster:cmd.append('--skip-raster')
        subprocess.run(cmd,check=True)
    print('Prepared candidate CSV/JSON inputs. Read coverage and missing-data reports before model integration.')
    print('The main model reads the versioned CSV contract in verified_20261020. Old Excel exports are diagnostic only.')
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'S0_57_prepare_verified_pasture_luc.py'),'--root',str(a.root)],check=True)

if __name__=='__main__':main()
