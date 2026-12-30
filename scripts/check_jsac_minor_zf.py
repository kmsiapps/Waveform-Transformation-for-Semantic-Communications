"""Compare regenerated ZF records with the frozen, local reference metrics."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'results/studies/jsac_minor'
rows=[]
for p in ROOT.glob('measurements/**/records.jsonl'):
 if '/ZF/' not in str(p):continue
 relative=p.relative_to(ROOT/'measurements');ref=ROOT/'provenance/zf_reference'/relative.with_suffix('.npz')
 if not ref.exists():continue
 data=np.load(ref);lookup={str(k):v for k,v in zip(data['keys'],data['metrics'])};diff=[]
 for line in p.read_text().splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  key=f"{r['condition_id']}|{r['sample_id']}|{r['trial_id']}"
  diff.append(np.abs(np.array([r['metrics'][k] for k in ('psnr','esnr','ssim','papr')])-lookup[key]))
 if not diff:continue
 maximum=np.max(diff,axis=0)
 rows.append(dict(cell=str(relative.parent),n=len(diff),expected=len(lookup),max_abs_diff=dict(zip(('psnr','esnr','ssim','papr'),maximum.tolist())),within_tolerance=bool(np.all(maximum<=np.array([1e-4,1e-6,1e-6,1e-6])))))
report={'cells':rows,'regenerated':sum(r['n'] for r in rows),'all_observed_within_tolerance':all(r['within_tolerance'] for r in rows),'note':'partial until all 72 cells have 6720 records; tolerances: PSNR 1e-4 dB, ESNR/PAPR 1e-6 dB, SSIM 1e-6'}
(ROOT/'analysis/zf_reproduction.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='cells'},indent=2))
