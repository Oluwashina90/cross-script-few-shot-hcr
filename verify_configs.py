from pathlib import Path
import csv, json, hashlib
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'audit/configuration_reconciliation.csv').open()))
assert len(rows)==288
count=embedded=0
for r in rows:
    p=root/'configs'/(r['identity']+'.json')
    if r['status']=='MISSING':
        assert not p.exists()
        continue
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==r['config_sha256']
    d=json.loads(b)
    assert int(d['seed'])==int(r['seed'])
    h=d.pop('config_sha256',None)
    if h:
        assert hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()==h
        embedded+=1
    count+=1
assert (count,embedded)==(280,264)
print('PASS: 280 original configurations, 264 embedded hashes, 8 documented gaps')
