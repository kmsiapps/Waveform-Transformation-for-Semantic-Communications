"""Resume-safe main benchmark stages; invoked by the inline queue controller."""
import sys,argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'results/studies/jsac_minor'
sys.path.insert(0,str(ROOT))
from jsac_minor_receiver import install,archive_partial_cell
install()
from semantic_otfs.studies import jsac_multi_image as s
p=argparse.ArgumentParser();p.add_argument('stage',choices=['mmse','awgn','merge','analyze']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--model-snr',type=int,default=10);a=p.parse_args()
c=s.load_config(ROOT/'configs/paper/jsac_minor.yaml')
if a.stage=='mmse':
 cells=[(snr,'MMSE',scs,ch) for snr in (10,0,20) for scs in (15,30,60) for ch in range(8)]
 for i,cell in enumerate(cells):
  if i%a.workers==a.worker:
   print('START',cell,flush=True);archive_partial_cell(s,c,ROOT,cell);s.run_cell(c,ROOT,*cell);print('DONE',cell,flush=True)
 (RUN/f'status/mmse_worker_{a.worker}.complete').write_text('complete\n')
elif a.stage=='awgn':s.run_awgn(c,ROOT,a.model_snr)
elif a.stage=='merge':s.merge(c,ROOT)
else:
 # Statistics/plots use only the new root. OTA is an explicitly retained artifact.
 from semantic_otfs.studies.jsac_multi_image_analysis import analyze
 analyze(c,ROOT,device='cuda:0')
