#!/usr/bin/env python3
"""Read-only visual pilot for handwriting canonical resolution; no model training."""
import argparse, csv, hashlib, importlib.util, io, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

DATASETS = {'YARS':'yars','Chakma':'chakma','Nepali':'nepali'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',required=True)
    ap.add_argument('--per-dataset',type=int,default=18)
    args=ap.parse_args()
    project=Path(args.project)
    out=project/'phase2c_visual_pilot';out.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('tta_preprocessing',project/'tta_preprocessing.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    records=[]; report={}
    for ds,prefix in DATASETS.items():
        manifest=project/'cleaned_manifests'/f'{prefix}_clean_manifest.csv'
        with manifest.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        assert rows, f'Empty manifest: {manifest}'
        # One representative per label, then fill remaining slots deterministically.
        chosen=[];seen=set()
        ordered=sorted(rows,key=lambda r:hashlib.sha256((ds+'|'+r['path']).encode()).hexdigest())
        for row in ordered:
            if row['label'] not in seen:
                chosen.append(row);seen.add(row['label'])
            if len(chosen)>=args.per_dataset:break
        if len(chosen)<args.per_dataset:
            selected={r['path'] for r in chosen}
            chosen += [r for r in ordered if r['path'] not in selected][:args.per_dataset-len(chosen)]
        chosen=chosen[:args.per_dataset]
        tiles=[]
        with zipfile.ZipFile(project/'Raw'/rows[0]['archive']) as z:
            for row in chosen:
                with Image.open(io.BytesIO(z.read(row['path']))) as im:
                    original=ImageOps.exif_transpose(im).convert('L')
                    arr=np.asarray(original)
                    border=np.concatenate((arr[0],arr[-1],arr[:,0],arr[:,-1]))
                    polarity='inverted' if np.median(border)<127 else 'unchanged'
                    x32=module.canonical_image(im,size=32)
                    x64=module.canonical_image(im,size=64)
                    # Upscale only for visual inspection, nearest-neighbor to show pixels.
                    originals=original.copy(); originals.thumbnail((120,120),Image.Resampling.LANCZOS)
                    panels=[]
                    for pic in (originals,x32.resize((120,120),Image.Resampling.NEAREST),x64.resize((120,120),Image.Resampling.NEAREST)):
                        cell=Image.new('RGB',(130,130),'#e5e7eb')
                        cell.paste(pic.convert('RGB'),((130-pic.width)//2,(130-pic.height)//2))
                        panels.append(cell)
                    tile=Image.new('RGB',(420,170),'white')
                    draw=ImageDraw.Draw(tile)
                    draw.text((5,3),f"{ds} | label={row['label']} | {row['split']}",fill='black')
                    for i,p in enumerate(panels):tile.paste(p,(5+i*138,28))
                    tiles.append(tile)
                    records.append({'dataset':ds,'label':row['label'],'split':row['split'],'archive_path':row['path'],'original_width':original.width,'original_height':original.height,'median_border':float(np.median(border)),'polarity_action':polarity,'raw_sha256':row['sha256']})
        columns=3; rows_count=(len(tiles)+columns-1)//columns
        sheet=Image.new('RGB',(columns*420,rows_count*170+30),'white')
        d=ImageDraw.Draw(sheet);d.text((8,8),f'{ds}: original | 32x32 enlarged | 64x64 enlarged',fill='black')
        for i,t in enumerate(tiles):sheet.paste(t,((i%columns)*420,(i//columns)*170+30))
        sheet.save(out/f'{prefix}_comparison.png')
        report[ds]={'manifest_rows':len(rows),'samples_inspected':len(chosen),'polarity_auto_inverted':sum(r['polarity_action']=='inverted' for r in records if r['dataset']==ds)}
        print(f'{ds}: {len(rows)} manifest rows; {len(chosen)} sampled; saved {prefix}_comparison.png',flush=True)
    with (out/'sample_audit.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'visual_pilot_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved to',out)

if __name__=='__main__':main()
