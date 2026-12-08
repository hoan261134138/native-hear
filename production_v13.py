"""Bounded local deployment helpers. No training, network, or editor mutation."""
import os,sys,json,subprocess,tempfile,zipfile,stat
from pathlib import Path
MAX_MODEL=256*1024*1024
MAX_EXPANDED=512*1024*1024

def check_model(path):
    p=Path(path)
    if p.stat().st_size>MAX_MODEL:raise ValueError('checkpoint exceeds 256 MiB')
    try:
        with zipfile.ZipFile(p) as z:
            entries=z.infolist()
            if not 1<=len(entries)<=2048 or sum(e.file_size for e in entries)>MAX_EXPANDED:raise ValueError('checkpoint expansion or entry count exceeds limits')
            names=set()
            for e in entries:
                if e.filename in names or not e.filename.endswith('.npy') or '/' in e.filename or '\\' in e.filename or e.flag_bits&1 or e.is_dir() or stat.S_ISLNK(e.external_attr>>16):raise ValueError('invalid checkpoint member')
                names.add(e.filename)
                # Inspect NPY headers before model loaders allocate arrays.
                import numpy as np
                with z.open(e) as f:
                    version=np.lib.format.read_magic(f)
                    if version==(1,0):shape,_,dtype=np.lib.format.read_array_header_1_0(f,max_header_size=10000)
                    elif version==(2,0):shape,_,dtype=np.lib.format.read_array_header_2_0(f,max_header_size=10000)
                    else:raise ValueError('unsupported NPY header version')
                    import math
                    if dtype.hasobject or math.prod(shape)*dtype.itemsize>e.file_size-f.tell():raise ValueError('invalid checkpoint array size or dtype')
    except (zipfile.BadZipFile,EOFError) as e:raise ValueError('invalid NPZ checkpoint') from e
    return p

def worker_env(threads=2):
    if type(threads) is not int or not 1<=threads<=8:raise ValueError('threads must be 1–8')
    e=os.environ.copy()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):e[k]=str(threads)
    return e

def isolated_call(roots,name,args,version,allow_audio,timeout=60,threads=2):
    if not 1<=timeout<=180:raise ValueError('worker timeout must be 1–180 seconds')
    req=dict(roots=[str(p) for p in roots],name=name,args=args,version=version,allow_audio=bool(allow_audio))
    cmd=[sys.executable,str(Path(__file__).resolve()),'worker']
    # Output is placed in a temporary file; bound what the parent reads. A worker is not an OS sandbox.
    with tempfile.TemporaryFile() as output:
        try:p=subprocess.run(cmd,input=json.dumps(req,allow_nan=False).encode(),stdout=output,stderr=subprocess.DEVNULL,timeout=timeout,env=worker_env(threads))
        except subprocess.TimeoutExpired:raise ValueError('analysis worker timed out; no result accepted') from None
        if p.returncode:raise ValueError('analysis worker failed; no result accepted')
        if output.tell()>8*1024*1024:raise ValueError('worker result exceeds 8 MiB')
        output.seek(0);r=json.load(output)
    return r

def worker():
    from deployment import Scope
    from mcp_local import Server
    try:
        raw=sys.stdin.buffer.read(1024*1024+1)
        if len(raw)>1024*1024:raise ValueError('worker input exceeds 1 MiB')
        r=json.loads(raw);s=Server(Scope(r['roots']),r['allow_audio']);s.version=r['version'];result=s.call(r['name'],r['args'])
    except Exception as e:result={'content':[{'type':'text','text':str(e)[:1000]}],'isError':True}
    print(json.dumps(result,allow_nan=False,separators=(',',':')))
if __name__=='__main__':
    if sys.argv[1:]!=['worker']:raise SystemExit('internal worker entrypoint')
    worker()
