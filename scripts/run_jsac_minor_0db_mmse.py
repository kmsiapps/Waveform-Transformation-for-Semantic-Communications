"""Rerun only the calibrated 0-dB MMSE cells, retaining all original trial seeds."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from jsac_minor_receiver import install,archive_partial_cell
install()
from semantic_otfs.studies import jsac_multi_image as study
p=argparse.ArgumentParser();p.add_argument('--channel',type=int,required=True);a=p.parse_args()
c=study.load_config(ROOT/'configs/paper/jsac_minor.yaml')
assert c['snr_db']['0']['MMSE']==[0.,16.]
for scs in (15,30,60):
 cell=(0,'MMSE',scs,a.channel)
 print('START',cell,flush=True)
 archive_partial_cell(study,c,ROOT,cell);study.run_cell(c,ROOT,*cell)
 print('DONE',cell,flush=True)
(ROOT/f'results/studies/jsac_minor/status/mmse_0db_channel_{a.channel}.complete').write_text('complete\n')
