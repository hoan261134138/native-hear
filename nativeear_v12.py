"""Local evidence queries, explicit persistent PCM listening, and drift-aware clock mapping."""
import argparse,json,sys
from pathlib import Path
from reasoning_v12 import evidence_file,answer
from memory_v12 import Ledger,GapAwareStream
from clock_v12 import map_anchors
from nativeear_v5 import _assets,read_pcm

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('ask');q.add_argument('media');q.add_argument('question');q.add_argument('--label');q.add_argument('--start-s',type=float);q.add_argument('--end-s',type=float);q.add_argument('--assets');q.add_argument('--model')
    q=sub.add_parser('stream');q.add_argument('ledger');q.add_argument('session');q.add_argument('--sample-rate',type=int,default=48000);q.add_argument('--channels',type=int,choices=(1,2),default=2);q.add_argument('--block',type=float,default=1);q.add_argument('--assets');q.add_argument('--start-sample',type=int,default=0)
    q=sub.add_parser('import-windows');q.add_argument('ledger');q.add_argument('session');q.add_argument('jsonl')
    q=sub.add_parser('search');q.add_argument('ledger');q.add_argument('session');q.add_argument('--start-s',type=float,default=0);q.add_argument('--end-s',type=float);q.add_argument('--label');q.add_argument('--limit',type=int,default=100)
    q=sub.add_parser('clock');q.add_argument('anchors');q.add_argument('sample',type=int);q.add_argument('sample_rate',type=int)
    q=sub.add_parser('retrieve');q.add_argument('root');q.add_argument('media');q.add_argument('assets');q.add_argument('--limit',type=int,default=5)
    a=p.parse_args()
    if a.cmd=='ask':r=answer(evidence_file(a.media,a.assets,a.model),a.question,a.label,a.start_s,a.end_s)
    elif a.cmd=='retrieve':
        from retrieval_v12 import retrieve
        from deployment import Scope
        r=retrieve(Scope([a.root]),a.media,a.assets,a.limit)
    elif a.cmd=='search':
        with Ledger(a.ledger,readonly=True) as db:r=db.search(a.session,a.start_s,a.end_s,a.label,a.limit)
    elif a.cmd=='clock':r=map_anchors(a.sample,a.sample_rate,json.loads(Path(a.anchors).read_text(encoding='utf-8-sig')))
    elif a.cmd=='import-windows':
        n=0
        with Ledger(a.ledger) as db,Path(a.jsonl).open('rb') as f:
            while True:
                line=f.readline(128*1024+1)
                if not line:break
                if len(line)>128*1024:raise ValueError('oversized input line')
                n+=db.append(a.session,json.loads(line))
        r={'new_windows':n}
    else:
        stream=GapAwareStream(a.sample_rate,a.channels,_assets(a.assets,a.sample_rate),a.block);pos=a.start_sample
        with Ledger(a.ledger) as db:
            for x in read_pcm(sys.stdin.buffer,a.channels):
                for r in stream.feed(x,pos):db.append(a.session,r);print(json.dumps(r,allow_nan=False),flush=True)
                pos+=len(x)
            for r in stream.finish():db.append(a.session,r);print(json.dumps(r,allow_nan=False),flush=True)
        return
    print(json.dumps(r,allow_nan=False,indent=2))
if __name__=='__main__':main()
