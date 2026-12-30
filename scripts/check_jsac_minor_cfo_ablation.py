"""Validate the explicit CFO-refinement switch on current source."""
import sys,argparse,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'results/studies/jsac_minor'
p=argparse.ArgumentParser();p.add_argument('mode',choices=['current','cfo_restored']);a=p.parse_args()
sys.path.insert(0,str(ROOT))
from semantic_otfs.studies import jsac_multi_image as s
from semantic_otfs.studies.jsac_new import build_channel,_receiver_config
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.transports import SimulationTransport
from semantic_otfs.receiver import Receiver
from semantic_otfs.runner import run_study
from semantic_otfs.store import JsonlRunStore
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.tasks import ImageReconstructionTask
c=s.load_config(ROOT/'configs/paper/jsac_minor.yaml');c['cfo_refinement']=a.mode=='cfo_restored'
for scs,ci in [(15,0),(15,4),(30,6)]:
 name=s.CHANNELS[ci];channel=build_channel(name,'cuda:0','cuda:0',512,c.get('legacy_phy'),300);conditions=[]
 for wn in ('raw','UP','DUP'):
  wf=FramedMIMOWaveform(wn,10,scs);trials=s._trials(c,s._images(c,ROOT),10,'ZF',scs,name,ci,wn)[:32]
  conditions.append((trials,wf,SimulationTransport(channel),Receiver(config=_receiver_config(c),layout=wf.layout,equalizer='ZF',device='cuda:0')))
 out=ROOT/f'results/studies/stale/jsac_minor_checks_20261102/analysis/cfo_flag_validation/{a.mode}/{scs}_{name}';store=JsonlRunStore(out)
 run_study(conditions,task=ImageReconstructionTask(ROOT),model=SemanticImageCodec(10,ROOT/'logs'),store=store,device='cuda:0',batch_size=32)
 print(a.mode,scs,name,'complete',flush=True)
