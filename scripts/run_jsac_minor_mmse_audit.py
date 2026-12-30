"""Compare receiver gain corrections on exactly the same noisy resource grid."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'results/studies/jsac_minor'
sys.path.insert(0,str(ROOT))
from semantic_otfs.studies.jsac_new import build_channel,_receiver_config
from semantic_otfs.studies.jsac_multi_image import load_config
from semantic_otfs.studies.jsac_diagnostics import _grid
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.receiver import Receiver
from semantic_otfs.equalization import equalize,apply_equalizer
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.types import TrialContext
from semantic_otfs.metrics import compute_psnr,compute_ssim,compute_esnr
from PIL import Image
out=RUN/'analysis/mmse_audit';out.mkdir(parents=True,exist_ok=True)
cfg=load_config(ROOT/'configs/paper/jsac_minor.yaml');model=SemanticImageCodec(10,ROOT/'logs');model.load('cuda:0')
records=[]
for image_id in (1,7,13,19):
 image=np.asarray(Image.open(ROOT/f'kodak_images/{image_id:02d}.png').convert('RGB'));payload=model.encode(image)
 for ci,name in enumerate(('TDL-A','TDL-E','UMa')):
  channel=build_channel(name,'cuda:0','cuda:0',512,cfg.get('legacy_phy'),300)
  for snr in (10.,20.,30.):
   for trial in range(3):
    seed=np.random.SeedSequence([20261102,image_id,ci,trial]).generate_state(2)
    for wn in ('raw','UP','DUP'):
     wf=FramedMIMOWaveform(wn,10,15);rx=Receiver(config=_receiver_config(cfg),layout=wf.layout,equalizer='MMSE',device='cuda:0')
     ctx=TrialContext(trial,str(image_id),name,20261102,int(seed[0]),int(seed[1]),cfg['seed'],{'snr_db':snr})
     frame=wf.transmit(payload,ctx);h=channel.realize(frame,ctx,np.random.default_rng(ctx.channel_seed))
     samples=channel.propagate(frame,h,ctx,np.random.default_rng(ctx.noise_seed));grid=_grid(rx,wf,samples);grid=rx.add_resource_grid_noise(grid,frame.resource_grid,ctx)
     estimate=rx.estimate_channel(grid,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
     eq,meta=equalize(grid,estimate,wf.dmrs,wf.dmrs_symbol,wf.layout,mode='MMSE',device='cuda:0')
     G=meta['matrices'];gain=np.diagonal(G@estimate,axis1=-2,axis2=-1).real
     for mode in ('MMSE','MMSE_scalar_gain','MMSE_diagonal_gain','ZF'):
      if mode=='ZF':z,mm=equalize(grid,estimate,wf.dmrs,wf.dmrs_symbol,wf.layout,mode='ZF',device='cuda:0')
      else:
       mm=dict(meta); gg=G if mode=='MMSE' else G/(max(float(gain.mean()),1e-6) if mode=='MMSE_scalar_gain' else np.maximum(gain,1e-6)[..., :,None]);mm['matrices']=gg;z=apply_equalizer(grid,gg,device='cuda:0')
      rec=wf.recover_equalized_grid(z,frame,ctx,mm);decoded=model.decode(rec,payload.metadata)
      records.append(dict(image_id=image_id,channel=name,input_snr_db=snr,trial=trial,waveform=wn,receiver=mode,psnr=compute_psnr(image,decoded),ssim=compute_ssim(image,decoded),esnr=compute_esnr(payload.symbols,rec.symbols),latent_mse=float(np.mean(abs(rec.symbols-payload.symbols)**2)),gain_mean=float(gain.mean()),gain_min=float(gain.min()),estimated_noise_variance=meta['noise_variance'],tx_payload_power=float(np.mean(abs(frame.resource_grid[wf.data_mask])**2)) if wf.data_mask.shape==frame.resource_grid.shape else None))
    import pandas as pd
    pd.DataFrame(records).to_csv(out/'records.csv',index=False)
   print(image_id,name,snr,len(records),flush=True)
pd.DataFrame(records).groupby(['receiver','waveform'])[['psnr','ssim','esnr','latent_mse']].mean().to_csv(out/'summary.csv')
(out/'manifest.json').write_text(json.dumps({'status':'completed','records':len(records),'design':'paired same noisy grid; no ESNR selection; diagonal correction floor 1e-6','selection':'audit only; does not automatically select a receiver based on PSNR'},indent=2))
