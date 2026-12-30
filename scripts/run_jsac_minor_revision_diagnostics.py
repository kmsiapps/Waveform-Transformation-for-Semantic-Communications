"""Fixed receiver-noise comparisons, independent fixed D seeds, conditional means and JVP traces."""
import sys,argparse,json,dataclasses
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'results/studies/jsac_minor'
sys.path.insert(0,str(ROOT))
from jsac_minor_receiver import install
install()
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.types import TrialContext
from semantic_otfs.receiver import Receiver
from semantic_otfs.studies.jsac_new import build_channel
from semantic_otfs.studies.jsac_multi_image import load_config
from semantic_otfs.studies.jsac_diagnostics import _grid,_qforms
from semantic_otfs.metrics import compute_psnr,compute_ssim
from semantic_otfs.waveforms import transforms
from semantic_otfs.channels.impairments import frequency_selective_profile
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('stage',choices=['fixed_noise','dither_seeds','conditional_mean']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--limit',type=int,default=0);p.add_argument('--check',action='store_true');a=p.parse_args()
out=(ROOT/'results/studies/stale/jsac_minor_checks_20261102/analysis/checks'/a.stage if a.check else RUN/'analysis'/a.stage);out.mkdir(parents=True,exist_ok=True)
c=load_config(ROOT/'configs/paper/jsac_minor.yaml');model=SemanticImageCodec(10,ROOT/'logs');model.load('cuda:0')
# D seed override affects only dither_seed, never the permutation seed.
original_dither=transforms.dither_seed
selected_seed=None
def dseed(config,base):return original_dither(config,base) if selected_seed is None else selected_seed
transforms.dither_seed=dseed
images=list(range(1,25)) if a.stage=='fixed_noise' else [1,7,13,19]
channel_names=['TDL-A','TDL-E','UMa'];realizations=4 if a.stage=='fixed_noise' else 2
blocks=[(im,ci,tr) for im in images for ci in range(3) for tr in range(realizations)]
completed=0
for block_id,(im,ci,tr) in enumerate(blocks):
 if block_id%a.workers!=a.worker:continue
 dest=out/f'block_{block_id:04d}'
 if (dest/'COMPLETE').exists():continue
 dest.mkdir(exist_ok=True)
 image=np.asarray(Image.open(ROOT/f'kodak_images/{im:02d}.png').convert('RGB'));payload=model.encode(image);shape=tuple(payload.metadata['latent_shape']);z=payload.symbols.reshape(shape)
 import torch
 with torch.inference_mode():clean_raw=model.decoder(torch.as_tensor(z[None],device='cuda:0')).cpu().numpy()[0]
 clean_dec=model.decode_batch([__import__('semantic_otfs.types',fromlist=['RecoveredSymbols']).RecoveredSymbols(payload.symbols)], [payload.metadata])[0]
 channel=build_channel(channel_names[ci],'cuda:0','cuda:0',512,c.get('legacy_phy'),300)
 seeds=np.random.SeedSequence([20261102,im,ci,tr]).generate_state(2)
 ctx=TrialContext(tr,str(im),channel_names[ci],20261102,int(seeds[0]),int(seeds[1]),c['seed'],{'snr_db':20.})
 raw=FramedMIMOWaveform('raw',10,15);raw_frame=raw.transmit(payload,ctx)
 target_tx_power=float(np.mean(abs(raw_frame.samples)**2))
 # Same realization for all waveform and D variants in this block.
 realization=channel.realize(raw_frame,ctx,np.random.default_rng(ctx.channel_seed))
 rx0=Receiver(config={'cfo_refinement':c['cfo_refinement']},layout=raw.layout,device='cuda:0')
 ref_grid=_grid(rx0,raw,channel.propagate_clean(raw_frame,realization,ctx))
 # Unit-channel reference: variance tied to transmit/reference grid, never realized received power.
 from semantic_otfs.waveforms.framing import demodulate,POWER,POWER_NORMS
 # The canonical framing rescales IFFT samples by this known constant.
 reference_variance=target_tx_power*raw.layout.numerology.fft_size
 records=[];means=[]
 variants=[('raw',None),('UP',None),('DUP',None)]
 if a.stage=='fixed_noise':variants.append(('DFT-S-OFDM',None))
 if a.stage=='dither_seeds':variants=[('UP',None)]+[('DUP',int(s)) for s in np.random.SeedSequence(20261102).generate_state(20)]
 repetitions=(4 if a.check else 64) if a.stage=='conditional_mean' else 1
 for wn,ds in variants:
  selected_seed=ds;wf=FramedMIMOWaveform(wn,10,15);frame=wf.transmit(payload,ctx)
  frame.samples*=np.sqrt(target_tx_power/max(float(np.mean(abs(frame.samples)**2)),1e-30))
  rx=Receiver(config={'cfo_refinement':c['cfo_refinement']},layout=wf.layout,device='cuda:0')
  base=_grid(rx,wf,channel.propagate_clean(frame,realization,ctx))
  profile=frequency_selective_profile(.9,1.,base.shape[-1])
  for level in (10.,20.,30.):
   variance=reference_variance/10**(level/10)
   for eq in ('ZF','MMSE'):
    rx.equalizer=eq;errors=[];outputs=[]
    for rep in range(repetitions):
     rng=np.random.default_rng(np.random.SeedSequence([20261102,im,ci,tr,rep]))
     noise=(rng.normal(size=base.shape)+1j*rng.normal(size=base.shape)).astype(np.complex64)
     noisy=base+noise*np.sqrt(variance*profile/2).astype(np.float32).reshape(1,1,1,1,-1)
     h=rx.estimate_channel(noisy,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
     grid,meta=rx.detect(noisy,h,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
     rec=wf.recover_equalized_grid(grid,frame,ctx,meta);decoded=model.decode(rec,payload.metadata)
     err=rec.symbols-payload.symbols;errors.append(err);outputs.append(decoded)
     if a.stage=='conditional_mean':
      with torch.inference_mode():raw_dec=model.decoder(torch.as_tensor(rec.symbols.reshape((1,)+shape),device='cuda:0')).cpu().numpy()[0]
     else:raw_dec=decoded
     records.append(dict(block=block_id,image=im,channel=channel_names[ci],realization=tr,noise_level_db=level,noise_variance=variance,tx_power=target_tx_power,waveform=wn,d_seed=-1 if ds is None else ds,equalizer=eq,repeat=rep,psnr=compute_psnr(image,decoded),ssim=compute_ssim(image,decoded),latent_mse=float(np.mean(abs(err)**2)),decoder_displacement_mse=float(np.mean((raw_dec-(clean_raw if a.stage=='conditional_mean' else clean_dec))**2)),reconstruction_mse=float(np.mean((decoded-image/255.)**2))))
    if a.stage=='conditional_mean':
     errors=np.asarray(errors);mu=errors.mean(0);energy=float(np.mean(np.sum(abs(errors)**2,axis=1)));bias=float(np.sum(abs(mu)**2));cov_trace=float(np.mean(np.sum(abs(errors-mu)**2,axis=1)))
     q=_qforms(z,errors,model.decoder,'cuda:0');qmu=float(_qforms(z,mu[None],model.decoder,'cuda:0')[0]);prefix=f'{wn}_{eq}_{int(level)}'
     np.savez_compressed(dest/f'{prefix}.npz',errors=errors,mean=mu,q_error=q,latent=z)
     for row,value in zip(records[-repetitions:],q):row['q_error']=float(value)
     means.append(dict(block=block_id,image=im,channel=channel_names[ci],realization=tr,noise_level_db=level,waveform=wn,equalizer=eq,repetitions=repetitions,error_energy=energy,mean_energy=bias,covariance_trace=cov_trace,bias_fraction=bias/max(energy,1e-30),bias_energy_unbiased=bias-cov_trace/(repetitions-1),q_mean=qmu,q_covariance=float(q.mean())-qmu,q_second_moment=float(q.mean()),clean_reconstruction_mse=float(np.mean((clean_dec-image/255.)**2))))
 pd.DataFrame(records).to_csv(dest/'records.csv',index=False)
 if means:pd.DataFrame(means).to_csv(dest/'conditional_mean.csv',index=False)
 (dest/'COMPLETE').write_text('complete\n');print(a.stage,block_id,'COMPLETE',flush=True)
 completed+=1
 if a.limit and completed>=a.limit:break
if not a.limit:(out/f'worker_{a.worker}.complete').write_text('complete\n')
