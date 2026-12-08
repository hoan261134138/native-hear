"""Prepare manifests from already-downloaded ESC-50 files, without fetching weights/audio.
Train folds 1–3; source-disjoint partition of fold 4 for validation/calibration; fold 5 test.
For previously viewed fold-5 clips this is a development regression, not a new blind test.
"""
import argparse,csv,json,random,re
from pathlib import Path

def prepare(metadata,audio_dir,out,labels=None,excluded_sources=(),seed=901):
    p=Path(metadata);audio=Path(audio_dir).resolve();out=Path(out);rng=random.Random(seed)
    rows=json.loads(p.read_text(encoding='utf-8-sig')) if p.suffix.lower()=='.json' else list(csv.DictReader(p.open(encoding='utf-8-sig')))
    groups={};excluded=set(map(str,excluded_sources));seen_paths=set()
    for r in rows:
        label=r['category'];source=str(r.get('src_file',r.get('source_id','')));fold=int(r['fold']);name=r['filename']
        if not source or not re.fullmatch(r'[A-Za-z0-9._-]+\.wav',name,re.I) or fold not in range(1,6):raise ValueError('invalid ESC metadata')
        if source in excluded or (labels and label not in labels):continue
        file=audio/name
        if not file.is_file():continue
        if file.resolve().parent!=audio:raise ValueError('audio path escapes directory')
        if name in seen_paths:raise ValueError('duplicate file')
        seen_paths.add(name)
        if source in groups and (groups[source][0]['label']!=label or groups[source][0]['fold']!=fold):raise ValueError('inconsistent source labels/folds')
        groups.setdefault(source,[]).append(dict(wav=str(file),source_id=source,label=label,fold=fold))
    parts={k:[] for k in ('train','validation','calibration','test')};byclass={}
    for g,rs in groups.items():
        if rs[0]['fold']==4:byclass.setdefault(rs[0]['label'],[]).append(g)
        else:parts['train' if rs[0]['fold']<=3 else 'test'].extend(rs)
    cats=set(r['label'] for r in parts['train']);testcats=set(r['label'] for r in parts['test'])
    if len(cats)<2 or testcats!=cats or set(byclass)!=cats or any(len(byclass[k])<2 for k in cats):raise ValueError('each class requires train/test and at least two independent fold-4 sources')
    for label,gs in sorted(byclass.items()):
        gs=sorted(gs);rng.shuffle(gs);n=max(1,len(gs)//2)
        for i,g in enumerate(gs):parts['validation' if i<n else 'calibration'].extend(groups[g])
    out.mkdir(parents=True,exist_ok=False)
    for k,v in parts.items():(out/(k+'.json')).write_text(json.dumps(v,indent=2),encoding='utf-8')
    report=dict(counts={k:len(v) for k,v in parts.items()},source_counts={k:len({r['source_id'] for r in v}) for k,v in parts.items()},labels=sorted(cats),excluded_sources=len(excluded),warning='Official folds are source-separated; fold 4 split by source. Previously viewed test clips are development data. Metadata labels not independently verified.')
    (out/'split-report.json').write_text(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata');p.add_argument('audio_dir');p.add_argument('out');p.add_argument('--labels',nargs='+');p.add_argument('--exclude-source',action='append',default=[]);a=p.parse_args();print(json.dumps(prepare(a.metadata,a.audio_dir,a.out,a.labels,a.exclude_source),indent=2))
if __name__=='__main__':main()
