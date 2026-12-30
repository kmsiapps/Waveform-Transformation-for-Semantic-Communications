"""Vector-mean diagnostics, finite-sample correction and held-out mean-direction test.
No loss-Hessian approximation, no mean subtraction from received symbols.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import t
R=Path(__file__).resolve().parents[1]/'results/studies/jsac_minor/analysis/mean_over_channels'
rows=[];curves=[]
for image in [1,7,13,19]:
 d=R/f'image_{image:02d}';assert (d/'COMPLETE').exists(),f'image {image} incomplete'
 protocol=json.loads((d/'protocol.json').read_text());blocksize=protocol['block_size'];conditions=protocol['conditions'];channels=protocol['channels']
 allmeans=[];allenergies=[]
 for ci in range(8):
  f=np.load(d/f'channel_{ci}.npz');allmeans.append(f['means']);allenergies.append(f['energies'])
 # [channel, condition, independent block, latent coordinate]
 allmeans=np.asarray(allmeans);allenergies=np.asarray(allenergies);vectors={};latent=np.load(d/'latent.npy').astype(np.complex128)
 for cond,(waveform,eq,level) in enumerate(conditions):
  all_b=allmeans[:,cond].astype(np.complex128);all_en=allenergies[:,cond]
  for count in (4,8,all_b.shape[1]):
   b=all_b[:,:count];en=all_en[:,:count];n=count*blocksize;c=len(channels)
   means_c=b.mean(1);mu=means_c.mean(0);energy=float(en.mean());plugin=float(np.vdot(mu,mu).real)
   vartrace_c=n/(n-1)*(en.mean(1)-np.sum(abs(means_c)**2,axis=1))
   floor=float(vartrace_c.sum()/(c*c*n));corrected=plugin-floor
   curves.append(dict(image=image,waveform=waveform,equalizer=eq,noise_level_db=level,draws_per_channel=n,draws_total=n*c,mean_energy=plugin,mean_energy_sampling_floor=floor,mean_energy_unbiased=corrected,error_energy=energy,bias_fraction_plugin=plugin/energy,bias_fraction_unbiased=corrected/energy))
  vectors[f'{waveform}_{eq}_{int(level)}']=mu.astype(np.complex64)
  for scope,sel in [('mixture',list(range(8)))]+[(name,[ci]) for ci,name in enumerate(channels)]:
   b=all_b[sel];en=all_en[sel];c=len(sel);B=b.shape[1];half=B//2;n=B*blocksize
   means_c=b.mean(1);mu=means_c.mean(0);energy=float(en.mean());plugin=float(np.vdot(mu,mu).real)
   vartrace_c=n/(n-1)*(en.mean(1)-np.sum(abs(means_c)**2,axis=1));floor=float(vartrace_c.sum()/(c*c*n))
   train=b[:,:half].mean((0,1));norm=float(np.linalg.norm(train));u=train/max(norm,1e-30)
   test=b[:,half:];proj=np.real(np.einsum('cbk,k->cb',test,u.conj()))
   value=float(proj.mean());within_var=proj.var(1,ddof=1);terms=within_var/(c*c*proj.shape[1]);se=float(np.sqrt(terms.sum()));df=float(terms.sum()**2/max(np.sum(terms**2/(proj.shape[1]-1)),1e-300))
   pv=float(2*t.sf(abs(value)/max(se,1e-30),df))
   rng=np.random.default_rng(20261104);boot=np.zeros(5000)
   for group in proj:
    ix=rng.integers(0,len(group),size=(5000,len(group)));boot+=group[ix].mean(1)/c
   lo,hi=np.quantile(boot,[.025,.975]);alignment=np.vdot(train,test.mean((0,1))).real
   alpha=np.vdot(latent,mu)/np.vdot(latent,latent)
   rows.append(dict(image=image,waveform=waveform,equalizer=eq,noise_level_db=level,scope=scope,draws=n*c,mean_energy=plugin,mean_energy_sampling_floor=floor,error_energy=energy,bias_fraction_plugin=plugin/energy,bias_fraction_unbiased=(plugin-floor)/energy,cross_split_mean_energy_fraction=float(alignment/energy),heldout_projection=value,heldout_projection_ci_low=lo,heldout_projection_ci_high=hi,heldout_projection_pvalue=pv,heldout_projection_t_df=df,mean_latent_gain_real=float(alpha.real),mean_latent_gain_imag=float(alpha.imag)))
 np.savez_compressed(d/'mixture_mean_vectors.npz',**vectors)
table=pd.DataFrame(rows);table['holm_pvalue_mixture']=np.nan
idx=table.index[table.scope=='mixture'];ordered=table.loc[idx,'heldout_projection_pvalue'].sort_values();adjusted=np.minimum(1,np.maximum.accumulate(ordered.to_numpy()*np.arange(len(ordered),0,-1)));table.loc[ordered.index,'holm_pvalue_mixture']=adjusted
assert np.isfinite(table.bias_fraction_unbiased).all()
table.to_csv(R/'summary.csv',index=False);pd.DataFrame(curves).to_csv(R/'convergence.csv',index=False)
mix=table[table.scope=='mixture'];report=dict(images=[1,7,13,19],channels=channels,draws_per_image=protocol['draws_per_channel']*8,conditions_per_image=len(conditions),estimand='E[real-stacked decoder error | fixed image, fixed operating level/waveform/receiver], averaging equal-weight 8 environments, fading, phase-noise paths, receiver noise. Fixed P/D and configuration CFO/timing.',mean_energy_correction='||stratified mean||^2 - sum_c(sample trace covariance_c)/(C^2*n_c); retains negative estimates.',validation='First half of draws defines mean-vector direction; independent second half tests its projection. 5000 stratified block-bootstrap resamples (16 independent draws/block); pointwise 95% CIs. Two-sided block t p-values with Satterthwaite df and Holm adjustment across 72 mixture tests.',limitations='Representative 4 images at model SNR10/SCS15 and reference-noise10/20/30. Cannot prove exact zero; intervals conditional on the specified channel model and receiver. ZF inverse-noise tails can slow convergence. No mean subtraction/correction applied to received errors.',status='complete',nonzero_heldout_directions_after_holm=int((mix.holm_pvalue_mixture<.05).sum()),mixture_conditions=len(mix))
(R/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(mix.groupby(['equalizer','noise_level_db']).bias_fraction_unbiased.agg(['min','median','max']).to_string())
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,4))
for eq,ax in zip(['ZF','MMSE'],axes):
 for level,part in pd.DataFrame(curves).query('equalizer==@eq').groupby('noise_level_db'):
  values=part.groupby('draws_total').bias_fraction_unbiased.median();ax.plot(values.index,100*values.values,marker='o',label=f'{level:g} dB reference')
 ax.axhline(0,color='gray',linewidth=.8);ax.set(title=eq,xlabel='Channel/noise draws per image',ylabel='Median corrected mean-energy fraction (%)');ax.legend()
fig.tight_layout();fig.savefig(R/'convergence.pdf');fig.savefig(R/'convergence.png',dpi=150);plt.close(fig)
