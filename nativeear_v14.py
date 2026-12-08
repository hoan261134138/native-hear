"""Unified read-only review and reversible dry-run transaction CLI."""
import argparse,json
from deployment import Scope
from integrated_v14 import review
from transaction_v14 import transaction_file

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('review');a.add_argument('media')
    for key in ('assets','event-model','fusion-model','neural-model','token-model','separator-model','background','question'):a.add_argument('--'+key)
    a.add_argument('--profile',choices=('standard','full'),default='standard')
    for key in ('include-stems','fingerprints'):a.add_argument('--'+key,action='store_true')
    b=sub.add_parser('transaction');b.add_argument('media')
    for key in ('assets','visual','offsets','clock','snapshot','bindings'):b.add_argument('--'+key,required=True)
    args=vars(p.parse_args());scope=Scope(args.pop('root'));cmd=args.pop('command');args={k:v for k,v in args.items() if v is not None}
    print(json.dumps((review if cmd=='review' else transaction_file)(scope,**args),allow_nan=False,indent=2))
if __name__=='__main__':main()
