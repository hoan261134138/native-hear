"""CLI for the v0.2 advanced review and locally annotated training."""
import argparse,json
from pathlib import Path
from bridge import advanced_review
from temporalnet import train_manifest

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('review');a.add_argument('wav');a.add_argument('--assets',required=True,help='JSON map of asset names to local WAV paths');a.add_argument('--handoff');a.add_argument('--model');a.add_argument('--out')
    t=sub.add_parser('train');t.add_argument('manifest');t.add_argument('out');t.add_argument('--epochs',type=int,default=100)
    args=p.parse_args()
    if args.cmd=='train':r=train_manifest(args.manifest,args.out,args.epochs)
    else:r=advanced_review(args.wav,json.loads(Path(args.assets).read_text(encoding='utf-8-sig')),args.handoff,args.model)
    text=json.dumps(r,indent=2,allow_nan=False)
    if args.cmd=='review' and args.out:Path(args.out).write_text(text,encoding='utf-8')
    print(text)
if __name__=='__main__':main()
