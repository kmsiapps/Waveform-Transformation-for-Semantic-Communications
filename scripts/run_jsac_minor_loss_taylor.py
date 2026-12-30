"""Exact loss Taylor terms on the same channel/noise draws as the mean test.
Equal-weight eight-environment mixture, fixed operating levels, fixed P/D.
Stores independent batch means and squared norms, never subtracts observed means
from receiver errors. Existing revision results are not modified.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from jsac_minor_loss_taylor import PiecewiseAffineLossTaylor
from jsac_minor_receiver import install
install()
from semantic_otfs.models import SemanticImageCodec
from semantic_otfs.waveforms import FramedMIMOWaveform
from semantic_otfs.waveforms.framing import demodulate_batch
from semantic_otfs.receiver import Receiver
from semantic_otfs.types import TrialContext
from semantic_otfs.studies.jsac_new import build_channel,CHANNELS
from semantic_otfs.studies.jsac_multi_image import load_config
from semantic_otfs.channels.impairments import frequency_selective_profile
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--image',type=int,required=True);p.add_argument('--draws',type=int,default=256);p.add_argument('--block-size',type=int,default=16);p.add_argument('--ofdm-only',action='store_true');a=p.parse_args()
assert a.draws%a.block_size==0 and a.draws//a.block_size>=4
R=ROOT/'results/studies/jsac_minor/analysis'/('loss_taylor_ofdm_kodak' if a.ofdm_only else 'loss_taylor');R.mkdir(parents=True,exist_ok=True);dest=R/f'image_{a.image:02d}';dest.mkdir(exist_ok=True);start=time.monotonic()
c=load_config(ROOT/'configs/paper/jsac_minor.yaml');codec=SemanticImageCodec(10,ROOT/'logs');codec.load('cuda:0');image=np.asarray(Image.open(ROOT/f'kodak_images/{a.image:02d}.png').convert('RGB'));payload=codec.encode(image)
loss_taylor=PiecewiseAffineLossTaylor(codec,payload.symbols.reshape(tuple(payload.metadata['latent_shape'])),image)
metrics=['linear_raw','quadratic_raw','delta_raw','linear_clipped','quadratic_clipped','delta_clipped']
waveforms={name:FramedMIMOWaveform(name,10,15) for name in (('raw',) if a.ofdm_only else ('raw','UP','DUP'))}
ctx0=TrialContext(0,str(a.image),'reference',20261104,1,2,c['seed'],{})
frames={name:wf.transmit(payload,ctx0) for name,wf in waveforms.items()}
power=float(np.mean(abs(frames['raw'].samples)**2))
for frame in frames.values():frame.samples*=np.sqrt(power/float(np.mean(abs(frame.samples)**2)))
reference_variance=power*waveforms['raw'].layout.numerology.fft_size
levels=[10.,20.,30.];conditions=[(w,eq,l) for w in waveforms for l in levels for eq in ('ZF','MMSE')];ci_map={v:i for i,v in enumerate(conditions)}
protocol=dict(image=a.image,model_snr_db=10,scs_khz=15,channels=list(CHANNELS),draws_per_channel=a.draws,block_size=a.block_size,conditions=conditions,transform_seed=c['seed'],seed=20261104,noise_power='Fixed transmit-reference variance / 10^(level/10); colored mean-one profile; independent of realized H and no ESNR selection.',receiver='Current CFO refinement enabled, original ZF, diagonal-GH-corrected MMSE. CSI re-estimated every draw.',averaging='Same image; equal-weight eight channel environments. Independent fading, Wiener phase paths and receiver noise per draw. CFO=500Hz and timing offset=1234 samples remain fixed configuration parameters.',paired='All waveform/equalizer/level cases use the same H, phase-noise path, and unit receiver-noise draw for a trial.',latent_coordinates=len(payload.symbols),reference_variance=reference_variance)
protocol.update(loss='MSE against original normalized image; raw decoder and deployed clipped decoder separately.',Q='Exact local loss Hessian; 1/2 factor included. Verified piecewise-affine Conv/ReLU decoder, exact forward AD equals Hessian quadratic form.',clean_mse=loss_taylor.clean,metrics=metrics)
path=dest/'protocol.json'
if path.exists():
 prior=json.loads(path.read_text());current=json.loads(json.dumps(protocol))
 for key in ('reference_variance','clean_mse'):
  v=prior.pop(key);w=current.pop(key)
  np.testing.assert_allclose(list(v.values()) if isinstance(v,dict) else v,list(w.values()) if isinstance(w,dict) else w,rtol=1e-5,atol=1e-10)
 assert prior==current,'Protocol mismatch'
else:path.write_text(json.dumps(protocol,indent=2))
np.save(dest/'latent.npy',payload.symbols)
for channel_index,name in enumerate(CHANNELS):
 output=dest/f'channel_{channel_index}.npz'
 if output.exists():continue
 channel=build_channel(name,'cuda:0','cuda:0',a.draws,c['legacy_phy'],300)
 contexts=[]
 for k in range(a.draws):
  seed=np.random.SeedSequence([20261104,a.image,channel_index,k]).generate_state(2)
  contexts.append(TrialContext(k,str(a.image),name,20261104,int(seed[0]),int(seed[1]),c['seed'],{}))
 realizations=channel.realize_batch([frames['raw']]*a.draws,contexts,[None]*a.draws)
 taylor_values=np.empty((len(conditions),a.draws,len(metrics)),np.float64)
 reference_path=ROOT/f'results/studies/jsac_minor/analysis/mean_over_channels/image_{a.image:02d}/channel_{channel_index}.npz'
 reference=np.load(reference_path) if reference_path.exists() else None
 if reference is None and not a.ofdm_only:raise FileNotFoundError(reference_path)
 max_mean_relative_difference=0.
 for begin in range(0,a.draws,a.block_size):
  cs=contexts[begin:begin+a.block_size];rs=realizations[begin:begin+a.block_size];block=begin//a.block_size
  unit_noise=None
  for wn,wf in waveforms.items():
   rx=Receiver(config={'cfo_refinement':True},layout=wf.layout,device='cuda:0')
   received=channel.propagate_batch([frames[wn]]*len(cs),rs,cs,[None]*len(cs))
   samples=np.stack([np.asarray(v).T for v in received])
   sync=rx.synchronize_batch(samples,sync_reference=wf.reference,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
   base=sync[0] if isinstance(sync,tuple) else demodulate_batch(sync,wf.layout)
   if unit_noise is None:
    values=[]
    for context in cs:
     rng=np.random.default_rng(context.noise_seed);values.append((rng.normal(size=base.shape[1:])+1j*rng.normal(size=base.shape[1:])).astype(np.complex64))
    unit_noise=np.stack(values)
   profile=frequency_selective_profile(.9,1.,base.shape[-1])
   for level in levels:
    variance=reference_variance/10**(level/10)
    noisy=base+unit_noise*np.sqrt(variance*profile/2).astype(np.float32).reshape(1,1,1,1,1,-1)
    h=rx.estimate_channel_batch(noisy,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
    for eq in ('ZF','MMSE'):
     rx.equalizer=eq;grids,metadata=rx.detect_batch(noisy,h,dmrs=wf.dmrs,dmrs_symbol=wf.dmrs_symbol)
     errors=np.stack([wf.recover_equalized_grid(grid,frames[wn],context,meta).symbols-payload.symbols for grid,context,meta in zip(grids,cs,metadata)])
     assert np.isfinite(errors).all()
     idx=ci_map[(wn,eq,level)]
     if reference is not None:
      mean=errors.mean(0,dtype=np.complex128);difference=float(np.linalg.norm(mean-reference['means'][idx,block])/max(np.sqrt(reference['energies'][idx,block]),1e-20));max_mean_relative_difference=max(max_mean_relative_difference,difference)
      assert difference<1e-4,('Replayed errors differ',difference)
     terms=loss_taylor.evaluate(errors)
     for mi,metric in enumerate(metrics):taylor_values[idx,begin:begin+len(cs),mi]=terms[metric]
  status=dict(image=a.image,channel=name,channel_index=channel_index,completed_draws=begin+len(cs),draws_per_channel=a.draws,completed_channels=channel_index,elapsed_seconds=time.monotonic()-start)
  (dest/'progress.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
 tmp=dest/f'channel_{channel_index}.tmp.npz';np.savez(tmp,values=taylor_values,max_mean_relative_difference=max_mean_relative_difference);tmp.replace(output)
(dest/'COMPLETE').write_text('complete\n');(dest/'progress.json').write_text(json.dumps(dict(status='complete',image=a.image,channels=8,draws_per_channel=a.draws,elapsed_seconds=time.monotonic()-start),indent=2))
