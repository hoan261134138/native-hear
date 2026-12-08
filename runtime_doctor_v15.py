"""Read-only runtime diagnostics and isolated MCP smoke test; no install or training."""
import argparse, importlib.metadata, json, os, platform, shutil, struct, sys, time
from pathlib import Path
from doctor import report
from runtime_v15 import Limits,bounded_call,memory_backend

def diagnostics(roots,limits=Limits(),smoke=False):
    r=report(roots);r['runtime']={'pointer_bits':struct.calcsize('P')*8,'logical_cpus':os.cpu_count(),'threads_requested':limits.threads,'worker_timeout_s':limits.timeout,'memory_mib':limits.memory_mib,'memory_backend':memory_backend(),'input_bytes':limits.input_bytes,'output_bytes':limits.output_bytes,'training_performed':False,'platform_memory_cap_verified':False}
    versions={}
    for pkg in ('numpy','scipy','torch','mcp','PyAudioWPatch'):
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:versions[pkg]=None
    r['installed_versions']=versions
    args=r['mcp_config']['mcpServers']['nativeear_local']['args'];args.extend(['--isolated','--timeout',str(int(limits.timeout)),'--threads',str(limits.threads),'--memory-mib',str(limits.memory_mib)])
    if smoke:
        t=time.perf_counter()
        try:
            q=bounded_call(roots,'map_capture_clock',{'sample':16000,'sample_rate':16000,'anchor_sample':0,'anchor_timeline_s':2},'2025-11-25',False,limits)
            result=json.loads(q['content'][0]['text']);r['smoke']={'passed':not q.get('isError') and result.get('timeline_s')==3,'response':result,'elapsed_s':time.perf_counter()-t}
        except Exception as e:r['smoke']={'passed':False,'error':str(e)[:300],'elapsed_s':time.perf_counter()-t}
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');p.add_argument('--timeout',type=int,default=60);p.add_argument('--threads',type=int,default=2);p.add_argument('--memory-mib',type=int,default=0);p.add_argument('--smoke',action='store_true');a=p.parse_args();r=diagnostics(a.root,Limits(a.timeout,a.threads,a.memory_mib),a.smoke);print(json.dumps(r,allow_nan=False,indent=2));return int(a.smoke and not r['smoke']['passed'])
if __name__=='__main__':raise SystemExit(main())
