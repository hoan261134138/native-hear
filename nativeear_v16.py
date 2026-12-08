"""Read-only exact CapCut draft inspection, preparation and verification CLI."""
import argparse,json
from deployment import Scope
from capcut_v16 import inspect_file,prepare_file,verify_file

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');sub=p.add_subparsers(dest='command',required=True)
    for cmd,fields in [('inspect',('draft','confirmation')),('prepare',('draft','confirmation','plan','bindings','project_name')),('verify',('before','after','prepared'))]:
        a=sub.add_parser(cmd)
        for field in fields:a.add_argument(field)
    a=vars(p.parse_args());scope=Scope(a.pop('root'));cmd=a.pop('command');print(json.dumps({'inspect':inspect_file,'prepare':prepare_file,'verify':verify_file}[cmd](scope,**a),allow_nan=False,indent=2))
if __name__=='__main__':main()
