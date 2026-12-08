"""Read-only edit planning and independent verification CLI."""
import argparse,json
from deployment import Scope
from decision_v13 import plan,verify

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan');a.add_argument('media');a.add_argument('--clock',required=True)
    b=sub.add_parser('verify');b.add_argument('before');b.add_argument('after');b.add_argument('--before-clock',required=True);b.add_argument('--after-clock',required=True)
    for q in (a,b):
        for f in ('assets','visual','offsets'):q.add_argument('--'+f,required=True)
    args=vars(p.parse_args());scope=Scope(args.pop('root'));cmd=args.pop('command');result=(plan if cmd=='plan' else verify)(scope,**args);print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
