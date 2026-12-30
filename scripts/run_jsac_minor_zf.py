"""Regenerate unchanged ZF cells in the self-contained minor-revision root."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from semantic_otfs.studies import jsac_multi_image as study
from jsac_minor_receiver import archive_partial_cell
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
c=study.load_config(ROOT/'configs/paper/jsac_minor.yaml')
cells=[(snr,'ZF',scs,ch) for snr in (10,0,20) for scs in (15,30,60) for ch in range(8)]
for i,cell in enumerate(cells):
 if i%a.workers!=a.worker:continue
 print('START',cell,flush=True)
 archive_partial_cell(study,c,ROOT,cell)
 out=study.run_cell(c,ROOT,*cell)
 print('COMPLETE',out,flush=True)
(ROOT/c['run_root']/f'status/zf_worker_{a.worker}.complete').write_text('complete\n')
