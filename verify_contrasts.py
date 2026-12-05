"""Cross-check archived matched contrasts against production registry."""
import csv, math, json
from pathlib import Path
root=Path(__file__).resolve().parent/'evidence'
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
registry={r['identity']:r for r in read(root/'production_registry.csv')}
contrasts=read(root/'supplementary/S02_all_180_matched_transfer_contrasts.csv')
assert len(registry)==288 and len(contrasts)==180
assert len({r['identity_transfer'] for r in contrasts})==180
for r in contrasts:
    a,b=registry[r['identity_transfer']],registry[r['identity_control']]
    assert all(a[k]==b[k] for k in ('target','model','seed','shots'))
    assert b['source']=='ImageNet' and a['source']!='ImageNet'
    for metric in ('macro_f1','accuracy'):
        gain=100*(float(a[metric])-float(b[metric]))
        assert math.isclose(gain,float(r[metric+'_gain_pp']),abs_tol=1e-10)
print(json.dumps({'matched_contrasts_verified':len(contrasts),'metric_gain_checks':2*len(contrasts),'unique_controls':len({r['identity_control'] for r in contrasts})}))
