"""Signed first/second order loss contributions and actual finite-error remainder."""
from pathlib import Path
import json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results/studies/jsac_minor/analysis/loss_taylor'
rows=[];blockrows=[];maxdiff=0.
for image in [1,7,13,19]:
 d=R/f'image_{image:02d}';assert (d/'COMPLETE').exists(),f'image {image} incomplete'
 protocol=json.loads((d/'protocol.json').read_text());B=protocol['block_size'];channels=protocol['channels'];conditions=protocol['conditions'];metric_names=protocol['metrics'];allvalues=[]
 for ci in range(len(channels)):
  data=np.load(d/f'channel_{ci}.npz');allvalues.append(data['values']);maxdiff=max(maxdiff,float(data['max_mean_relative_difference']))
 values=np.asarray(allvalues);assert np.isfinite(values).all(),f'Non-finite Taylor terms for image {image}';blocks=values.reshape(len(channels),len(conditions),-1,B,len(metric_names)).mean(3)
 for cond,(waveform,eq,level) in enumerate(conditions):
  for loss in ('raw','clipped'):
   inds=[metric_names.index(k+'_'+loss) for k in ['linear','quadratic','delta']]
   v=np.take(blocks[:,cond],inds,axis=-1)
   for ci,cn in enumerate(channels):
    for bi,row in enumerate(v[ci]):blockrows.append(dict(image=image,waveform=waveform,equalizer=eq,noise_level_db=level,loss=loss,channel=cn,block=bi,linear=row[0],quadratic=row[1],actual_delta=row[2]))
   for scope,selection in [('mixture',list(range(8)))]+[(name,[ci]) for ci,name in enumerate(channels)]:
    part=v[selection];m=part.mean((0,1));rng=np.random.default_rng(20261104);boot=np.zeros((2000,3))
    for g in part:
     ix=rng.integers(0,len(g),size=(2000,len(g)));boot+=g[ix].mean(1)/len(part)
    row=dict(image=image,waveform=waveform,equalizer=eq,noise_level_db=level,loss=loss,scope=scope,draws=len(selection)*protocol['draws_per_channel'],clean_mse=protocol['clean_mse'][loss],linear=m[0],quadratic=m[1],actual_delta=m[2],taylor_delta=m[0]+m[1],remainder=m[2]-m[0]-m[1],linear_over_quadratic=m[0]/m[1],absolute_linear_fraction=abs(m[0])/(abs(m[0])+abs(m[1])),linear_over_actual=m[0]/m[2],quadratic_over_actual=m[1]/m[2],remainder_over_actual=(m[2]-m[0]-m[1])/m[2])
    estimates={'linear':boot[:,0],'quadratic':boot[:,1],'actual_delta':boot[:,2],'linear_over_quadratic':boot[:,0]/boot[:,1], 'remainder':boot[:,2]-boot[:,0]-boot[:,1]}
    for key,est in estimates.items():row[key+'_ci_low'],row[key+'_ci_high']=np.quantile(est,[.025,.975])
    rows.append(row)
t=pd.DataFrame(rows);t.to_csv(R/'summary.csv',index=False);pd.DataFrame(blockrows).to_csv(R/'block_terms.csv',index=False)
report=dict(status='complete',images=[1,7,13,19],channels=channels,draws_per_image=2048,conditions_per_image=18,definitions={'linear':'E[g_L^T e | s]','quadratic':'1/2 E[e^T Hess(L) e | s], uncentered second moment, not the quadratic form of the mean','actual_delta':'E[L(e)-L(0) | s]','remainder':'actual_delta - linear - quadratic'},losses='Original-image MSE of raw decoder and [0,1]-clipped decoder, separately; all terms use matching loss definitions.',hessian='Current small SemELIC decoder contains only affine layers and ReLU. Exact local loss Hessian equals 2 J^T J/output_dimension within a differentiable activation region. Forward-mode AD directional evaluation independently verified against explicit autograd HVP. Finite errors may cross activation/clipping boundaries.',replay_max_normalized_mean_difference=maxdiff,uncertainty='2000 paired block-bootstrap resamples within each environment; equal-weight channel mixture. 16 draws/block, 16 blocks/environment. Pointwise 95% intervals, conditional on image and configured physical model.',note='Ratio of signed mean contributions; not mean of per-trial ratios. Negative linear terms represent local loss reduction. No new mean correction applied to receiver.')
(R/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));m=t[(t.scope=='mixture')&(t.loss=='raw')];print(m.groupby(['equalizer','noise_level_db'])[['linear_over_quadratic','remainder_over_actual']].agg(['min','median','max']).to_string())
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,4))
for eq,ax in zip(['ZF','MMSE'],axes):
 for wn,g in m[m.equalizer==eq].groupby('waveform'):
  p=g.groupby('noise_level_db').linear_over_quadratic.median();ax.plot(p.index,100*p.values,marker='o',label=wn)
 ax.axhline(0,color='gray',linewidth=.8);ax.set(title=eq,xlabel='Reference noise level (dB)',ylabel='Signed mean linear / quadratic (%)');ax.legend()
fig.tight_layout();fig.savefig(R/'linear_vs_quadratic.pdf');fig.savefig(R/'linear_vs_quadratic.png',dpi=160);plt.close(fig)
