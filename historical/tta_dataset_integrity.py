#!/usr/bin/env python3
"""Archive-based integrity checks and reproducible image-level manifests. Python >=3.10, Pillow."""
import argparse,csv,hashlib,io,json,random,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image,ImageOps,UnidentifiedImageError

ARCHIVES={'YARS':'YARS.zip','Chakma':'ChakmaLip__Dataset.zip','Nepali':'archive.zip'}
SEED=20261110
EXT={'.png','.jpg','.jpeg','.bmp','.webp'}

def parse(dataset,name):
 p=Path(name); parts=p.parts
 if p.suffix.lower() not in EXT:return None
 if dataset=='Nepali':
  if len(parts)!=4 or parts[0] not in ('Nepali','datasets') or parts[1] not in ('train','val','test'):return None
  return parts[2],parts[1]
 if dataset=='YARS':
  if len(parts)!=3 or parts[0]!='YARS':return None
  return parts[1],None
 if dataset=='Chakma':
  if len(parts)!=3 or not parts[0].startswith('ChakmaLip'):return None
  return parts[1],None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',default='.');ap.add_argument('--output',default='tta_integrity');ap.add_argument('--full-decode',action='store_true',help='Verify every image by Pillow decode (slower)')
 args=ap.parse_args(); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 summary={}; allrows=[]
 for dataset,archive in ARCHIVES.items():
  path=Path(args.input)/archive; rows=[]; problems=[]; sizes=Counter();modes=Counter();counts=Counter();sha_groups=defaultdict(list)
  with zipfile.ZipFile(path) as z:
   bad=z.testzip() if args.full_decode else None
   if bad:problems.append('ZIP CRC failure: '+bad)
   for info in z.infolist():
    parsed=parse(dataset,info.filename)
    if not parsed:continue
    label,partition=parsed
    try:
     raw=z.read(info)
     digest=hashlib.sha256(raw).hexdigest()
     with Image.open(io.BytesIO(raw)) as im:
      width,height=im.size;mode=im.mode
      if args.full_decode: im.load()
     sizes[(width,height)]+=1;modes[mode]+=1;counts[label]+=1
     r={'dataset':dataset,'archive':archive,'path':info.filename,'label':label,'split':partition or '', 'width':width,'height':height,'mode':mode,'sha256':digest}
     rows.append(r);sha_groups[digest].append(r)
    except Exception as e:
     problems.append(f'{info.filename}: {type(e).__name__}: {str(e)[:150]}')
  if dataset!='Nepali':
   groups=defaultdict(list)
   for r in rows:groups[r['label']].append(r)
   for label,group in sorted(groups.items()):
    # Keep identical bytes in the same partition; ratios approximate 70/15/15.
    by_hash=defaultdict(list)
    for r in group:by_hash[r['sha256']].append(r)
    clusters=sorted(by_hash.values(),key=lambda c:c[0]['sha256'])
    rng=random.Random(int(hashlib.sha256(f'{SEED}:{dataset}:{label}'.encode()).hexdigest()[:16],16))
    rng.shuffle(clusters)
    thresholds=[.70*len(group),.85*len(group)]
    n=0
    for cluster in clusters:
     split='train' if n<thresholds[0] else ('val' if n<thresholds[1] else 'test')
     for r in cluster:r['split']=split
     n+=len(cluster)
  hash_splits=defaultdict(set)
  for r in rows:hash_splits[r['sha256']].add(r['split'])
  leakage=sum(1 for v in hash_splits.values() if len(v)>1)
  duplicates=sum(len(g)-1 for g in sha_groups.values())
  split_counts=Counter(r['split'] for r in rows)
  summary[dataset]={'archive':archive,'images':len(rows),'classes':len(counts),'split_counts':dict(split_counts),'class_count_min':min(counts.values()) if counts else 0,'class_count_max':max(counts.values()) if counts else 0,'image_modes':dict(modes),'common_sizes':[{'size':list(k),'count':v} for k,v in sizes.most_common(8)],'exact_duplicate_excess':duplicates,'cross_split_exact_duplicate_hashes':leakage,'decode_errors':len(problems),'error_examples':problems[:20],'class_counts':dict(sorted(counts.items()))}
  with (out/f'{dataset.lower()}_manifest.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,fieldnames=['dataset','archive','path','label','split','width','height','mode','sha256']);w.writeheader();w.writerows(sorted(rows,key=lambda r:r['path']))
  allrows.extend(rows)
  print(dataset, 'images',len(rows),'classes',len(counts),'splits',dict(split_counts),'duplicates',duplicates,'cross-split',leakage,'errors',len(problems),flush=True)
 with (out/'integrity_summary.json').open('w',encoding='utf8') as f:json.dump(summary,f,indent=2,ensure_ascii=False)
 print('Saved',out.resolve())
if __name__=='__main__':main()
