#!/usr/bin/env python3
"""Create deterministic, exact-hash-deduplicated, class-stratified research splits.
Input: Phase 2 validated_manifests/*.csv (no access to image bytes needed).
No source archives are modified. Python 3.10+ standard library only.
"""
import argparse, csv, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261110
DATASETS = ('yars', 'chakma', 'nepali')
FIELDS = ('dataset','archive','path','label','split','original_split','width','height','mode','sha256')

def stable_seed(dataset, label):
    value = f'{SEED}:{dataset}:{label}'.encode('utf-8')
    return int(hashlib.sha256(value).hexdigest()[:16], 16)

def read_manifest(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def build(source, target):
    target.mkdir(parents=True, exist_ok=True)
    summary = {'seed':SEED, 'strategy':'one representative per SHA-256 hash; per-class shuffled 70/15/15 split', 'datasets':{}}
    for dataset in DATASETS:
        original = read_manifest(source / f'{dataset}_manifest.csv')
        if not original:
            raise ValueError(f'{dataset}: empty manifest; refusing to generate splits')
        by_hash = defaultdict(list)
        for row in original:
            if not row.get('sha256') or not row.get('label') or not row.get('path'):
                raise ValueError(f'{dataset}: incomplete source record')
            by_hash[row['sha256']].append(row)
        conflicts = {h:sorted({r['label'] for r in grp}) for h,grp in by_hash.items() if len({r['label'] for r in grp}) != 1}
        if conflicts:
            raise ValueError(f'{dataset}: {len(conflicts)} exact hashes have conflicting labels; manual adjudication required')
        groups = defaultdict(list)
        exclusions = []
        for digest, duplicates in sorted(by_hash.items()):
            # Prefer original train record only to choose representative PATH, not its new split.
            chosen = min(duplicates, key=lambda r: (r['path']))
            chosen = dict(chosen)
            chosen['original_split'] = chosen['split']
            groups[chosen['label']].append(chosen)
            for row in duplicates:
                if row is not min(duplicates, key=lambda r:r['path']):
                    exclusions.append({'dataset':row['dataset'],'path':row['path'], 'label':row['label'], 'sha256':digest, 'original_split':row['split'], 'retained_path':chosen['path'], 'reason':'exact_sha256_duplicate'})
        cleaned = []
        per_class = {}
        for label in sorted(groups):
            records = sorted(groups[label], key=lambda r:r['sha256'])
            random.Random(stable_seed(dataset,label)).shuffle(records)
            n = len(records)
            n_train = int(n * .70)
            n_val = int(n * .15)
            for i,row in enumerate(records):
                row['split'] = 'train' if i < n_train else ('val' if i < n_train+n_val else 'test')
            cleaned.extend(records)
            per_class[label] = dict(Counter(r['split'] for r in records))
        cleaned.sort(key=lambda r:r['path'])
        exclusions.sort(key=lambda r:r['path'])
        # Safety checks
        assert len(cleaned)+len(exclusions)==len(original)
        assert len({r['sha256'] for r in cleaned})==len(cleaned)
        assert all(set(per_class[label])=={'train','val','test'} for label in per_class), 'At least one class lacks a partition'
        assert all(r['original_split'] in ('train','val','test','') for r in cleaned)
        write_csv(target/f'{dataset}_clean_manifest.csv', cleaned, FIELDS)
        write_csv(target/f'{dataset}_excluded_duplicates.csv', exclusions,
                  ('dataset','path','label','sha256','original_split','retained_path','reason'))
        counts = Counter(r['split'] for r in cleaned)
        summary['datasets'][dataset] = {'source_images':len(original),'unique_images':len(cleaned), 'excluded_exact_duplicates':len(exclusions), 'classes':len(groups), 'split_counts':dict(counts), 'cross_split_exact_duplicate_hashes':0, 'conflicting_hash_labels':0, 'per_class_split_counts':per_class}
        print(f'{dataset}: original={len(original):,}, unique={len(cleaned):,}, removed={len(exclusions):,}, splits={dict(counts)}',flush=True)
    (target/'clean_split_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Saved cleaned manifests and exclusion logs to {target.resolve()}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True, type=Path, help='Directory with three original manifest CSVs')
    p.add_argument('--output',required=True, type=Path)
    a=p.parse_args()
    build(a.input,a.output)
