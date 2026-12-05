"""Portable, standard-library-only analysis of archived results; no training."""
import csv, argparse, statistics, json
from pathlib import Path

def analyze(path):
    with path.open(newline='', encoding='utf-8') as f: rows=list(csv.DictReader(f))
    assert len(rows)==288 and len({r['identity'] for r in rows})==288
    groups={}
    for r in rows:
        if not r['shots']: continue
        key=tuple(r[k] for k in ('target','model','seed','shots'))
        group=groups.setdefault(key,{})
        assert r['source'] not in group
        group[r['source']]=float(r['macro_f1'])
    assert len(groups)==90
    gains=[]
    for key,g in groups.items():
        assert len(g)==3 and 'ImageNet' in g and key[0] not in g
        gains.extend(100*(v-g['ImageNet']) for k,v in g.items() if k!='ImageNet')
    assert len(gains)==180
    return dict(production=len(rows),conditions=len(groups),contrasts=len(gains),mean_gain_pp=statistics.mean(gains),positive=sum(x>0 for x in gains),negative=sum(x<0 for x in gains),ties=sum(x==0 for x in gains))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registry',type=Path,default=Path(__file__).resolve().parent/'evidence/production_registry.csv');args=parser.parse_args();print(json.dumps(analyze(args.registry),indent=2))
