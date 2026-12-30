"""OFDM-only Taylor diagnostic across all 24 fixed Kodak images.

Average conditional term magnitudes across images before taking the ratio;
also retain signed averages, mean per-image ratios, and individual maxima.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results/studies/jsac_minor/analysis/loss_taylor_ofdm_kodak'
rows = []
for image in range(1, 25):
    d = R / f'image_{image:02d}'
    assert (d / 'COMPLETE').exists(), f'Image {image} incomplete'
    protocol = json.loads((d / 'protocol.json').read_text())
    values = np.stack([np.load(d / f'channel_{i}.npz')['values'] for i in range(8)])
    assert np.isfinite(values).all()
    assert values.shape == (8, 6, 256, 6), values.shape
    for ci, (waveform, eq, level) in enumerate(protocol['conditions']):
        assert waveform == 'raw'
        for loss in ('raw', 'clipped'):
            inds = [protocol['metrics'].index(f'{k}_{loss}') for k in ('linear', 'quadratic', 'delta')]
            for scope, select in [('mixture', list(range(8)))]+[(n,[i]) for i,n in enumerate(protocol['channels'])]:
                linear, quadratic, actual = np.take(values[select,ci], inds, axis=-1).mean((0,1))
                rows.append(dict(image=image, equalizer=eq, noise_level_db=level, loss=loss, scope=scope, linear=linear, quadratic=quadratic, actual_delta=actual, abs_linear_over_quadratic=abs(linear)/quadratic, remainder=actual-linear-quadratic))
t = pd.DataFrame(rows)
t.to_csv(R/'per_image_terms.csv', index=False)
summary = []
for key, g in t[t.scope=='mixture'].groupby(['equalizer','noise_level_db','loss']):
    assert len(g)==24
    summary.append(dict(equalizer=key[0], noise_level_db=key[1], loss=key[2], images=len(g), mean_linear=g.linear.mean(), mean_abs_conditional_linear=g.linear.abs().mean(), mean_quadratic=g.quadratic.mean(), ratio_abs_mean_linear=abs(g.linear.mean())/g.quadratic.mean(), ratio_mean_abs_conditional_linear=g.linear.abs().mean()/g.quadratic.mean(), mean_per_image_abs_ratio=g.abs_linear_over_quadratic.mean(), max_per_image_abs_ratio=g.abs_linear_over_quadratic.max(), mean_actual_delta=g.actual_delta.mean(), mean_remainder=g.remainder.mean()))
a=pd.DataFrame(summary)
a.to_csv(R/'kodak_average.csv',index=False)
report=dict(status='complete',images=list(range(1,25)),waveform='OFDM',equalizers=['ZF','MMSE'],draws_per_image_per_condition=2048,channels=protocol['channels'],noise_levels_db=[10,20,30],model_snr_db=10,scs_khz=15,reported_ratio='mean_image(abs(mean_channel_noise(linear))) / mean_image(mean_channel_noise(quadratic)); no cancellation across images. Quadratic includes 1/2.',protocol='Same channel/noise seeds and receiver as earlier four-image diagnostic; no centering or receiver changes.',maximum_ratio_percent={eq:float(100*a[(a.equalizer==eq)&(a.loss=='raw')].ratio_mean_abs_conditional_linear.max()) for eq in ['ZF','MMSE']},per_image_maximum_ratio_percent={eq:float(100*a[(a.equalizer==eq)&(a.loss=='raw')].max_per_image_abs_ratio.max()) for eq in ['ZF','MMSE']})
(R/'summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print(a[a.loss=='raw'].to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(5,3.4))
for eq,g in a[a.loss=='raw'].groupby('equalizer'):
    ax.plot(g.noise_level_db,100*g.ratio_mean_abs_conditional_linear,'o-',label=eq)
ax.set(xlabel='Reference noise level (dB)',ylabel='Absolute linear / quadratic (%)',title='OFDM, equal-weight Kodak average')
ax.legend();fig.tight_layout()
fig.savefig(R/'linear_vs_quadratic.pdf');fig.savefig(R/'linear_vs_quadratic.png',dpi=180)
fig.savefig(R.parents[1]/'figures/ofdm_linear_quadratic_24kodak.pdf');plt.close(fig)
(R/'COMPLETE').write_text('complete\n')
