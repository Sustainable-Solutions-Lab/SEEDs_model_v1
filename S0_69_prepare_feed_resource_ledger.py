"""Build source-backed and explicitly history-fixed resource ledgers."""
from pathlib import Path
import argparse,json
from feed_resource_ledger import prepare

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','qcl-zip','sandstrom-zip','sources','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--spatial',type=Path)
    p.add_argument('--forage-yields',type=Path);p.add_argument('--forage-trade',type=Path)
    p.add_argument('--commodity-feed',type=Path)
    p.add_argument('--historical-supply',type=Path,help='Frozen 2020 supplements/waste; defaults to bundle/supplemental/historical_fixed_supply_2020.csv, creating the reference once if absent')
    p.add_argument('--residue-parameter-policy',choices=['strict','ipcc2019_with_declared_feed_fraction'],default='strict',help='Optional explicit physical-parameter completion for observed crops; does not invent missing production or treat all residue as feed')
    a=p.parse_args();print(json.dumps(prepare(a.bundle,a.qcl_zip,a.sandstrom_zip,a.sources,a.output,a.spatial,a.forage_yields,a.forage_trade,a.commodity_feed,a.historical_supply,residue_parameter_policy=a.residue_parameter_policy),indent=2))
