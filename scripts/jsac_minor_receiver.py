"""Explicit minor-revision receiver policy; ZF unchanged; simulations explicitly enable CFO refinement."""
import numpy as np

def install():
 from semantic_otfs.receiver import Receiver
 from semantic_otfs.equalization import apply_equalizer,apply_equalizer_batch
 if getattr(Receiver,'_minor_installed',False):return
 single,batch=Receiver.detect,Receiver.detect_batch
 def correct(meta,h):
  meta=dict(meta);g=meta['matrices'];gain=np.diagonal(g@h,axis1=-2,axis2=-1).real
  meta.update(matrices=g/np.maximum(gain,1e-6)[..., :,None],gain_correction='diagonal_GH',gain_floor=1e-6)
  return meta
 def detect(self,grid,h,**kw):
  result=single(self,grid,h,**kw)
  if self.equalizer!='MMSE':return result
  _,m=result;m=correct(m,h)
  return apply_equalizer(grid,m['matrices'],device=self.device),m
 def detect_batch(self,grids,h,**kw):
  result=batch(self,grids,h,**kw)
  if self.equalizer!='MMSE':return result
  _,metadata=result;metadata=[correct(m,x) for m,x in zip(metadata,h)]
  return apply_equalizer_batch(grids,np.stack([m['matrices'] for m in metadata]),device=self.device),metadata
 Receiver.detect=detect;Receiver.detect_batch=detect_batch;Receiver._minor_installed=True


def archive_partial_cell(study, config, root, cell):
 """Restart interrupted cells to preserve the original encoder batch boundaries."""
 import json, shutil, time
 from pathlib import Path
 output=study._cell_root(config,Path(root),*cell)
 manifest=output/'manifest.json'
 if not output.exists():return
 if manifest.exists() and json.loads(manifest.read_text()).get('status')=='completed':return
 if not (output/'records.jsonl').exists():return
 destination=Path(root)/'results/studies/stale/jsac_minor_checks_20261102/interrupted_cells'/str(time.time_ns())/output.relative_to(Path(root)/config['run_root'])
 destination.parent.mkdir(parents=True,exist_ok=True)
 shutil.move(str(output),str(destination))
 print('Restarting incomplete cell from original batch boundary:',cell,flush=True)
