"""Bounded offline worker transport. No training, network, or editor mutation.
Windows job memory is aggregate committed memory; POSIX RLIMIT_AS is per-process virtual memory.
These controls are not a security sandbox. All inputs must be trusted local files.
"""
from dataclasses import dataclass
from pathlib import Path
import json, os, signal, subprocess, sys, threading, time
from production_v13 import worker_env

@dataclass(frozen=True)
class Limits:
    timeout: float = 60
    threads: int = 2
    memory_mib: int = 0
    input_bytes: int = 1024*1024
    output_bytes: int = 8*1024*1024
    def __post_init__(self):
        if type(self.timeout) not in (int,float) or not 0 < self.timeout <= 180: raise ValueError('timeout must be in (0,180]')
        if type(self.threads) is not int or not 1<=self.threads<=8: raise ValueError('threads must be 1–8')
        if type(self.memory_mib) is not int or self.memory_mib!=0 and not 256<=self.memory_mib<=8192: raise ValueError('memory limit must be 0 or 256–8192 MiB')
        if type(self.input_bytes) is not int or not 1<=self.input_bytes<=1024*1024: raise ValueError('input bound must be 1–1048576 bytes')
        if type(self.output_bytes) is not int or not 1<=self.output_bytes<=8*1024*1024: raise ValueError('output bound must be 1–8388608 bytes')

class WindowsJob:
    """Use a kill-on-close Job Object, optionally with a job-wide commit limit."""
    def __init__(self, process, memory_mib):
        import ctypes as c
        from ctypes import wintypes as w
        class Basic(c.Structure):
            _fields_=[('PerProcessUserTimeLimit',c.c_longlong),('PerJobUserTimeLimit',c.c_longlong),('LimitFlags',w.DWORD),('MinimumWorkingSetSize',c.c_size_t),('MaximumWorkingSetSize',c.c_size_t),('ActiveProcessLimit',w.DWORD),('Affinity',c.c_size_t),('PriorityClass',w.DWORD),('SchedulingClass',w.DWORD)]
        class IO(c.Structure):
            _fields_=[(s,c.c_ulonglong) for s in ('ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
        class Extended(c.Structure):
            _fields_=[('BasicLimitInformation',Basic),('IoInfo',IO),('ProcessMemoryLimit',c.c_size_t),('JobMemoryLimit',c.c_size_t),('PeakProcessMemoryUsed',c.c_size_t),('PeakJobMemoryUsed',c.c_size_t)]
        k=c.WinDLL('kernel32',use_last_error=True)
        k.CreateJobObjectW.argtypes=[c.c_void_p,w.LPCWSTR];k.CreateJobObjectW.restype=w.HANDLE
        k.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD];k.SetInformationJobObject.restype=w.BOOL
        k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE];k.AssignProcessToJobObject.restype=w.BOOL
        k.CloseHandle.argtypes=[w.HANDLE];k.CloseHandle.restype=w.BOOL
        self.k=k;self.handle=k.CreateJobObjectW(None,None)
        if not self.handle:raise OSError(c.get_last_error(),'CreateJobObjectW failed')
        try:
            info=Extended();info.BasicLimitInformation.LimitFlags=0x2000 # KILL_ON_JOB_CLOSE
            if memory_mib:
                info.BasicLimitInformation.LimitFlags|=0x200 # JOB_MEMORY
                info.JobMemoryLimit=memory_mib*1024*1024
            if not k.SetInformationJobObject(self.handle,9,c.byref(info),c.sizeof(info)):raise OSError(c.get_last_error(),'SetInformationJobObject failed')
            if not k.AssignProcessToJobObject(self.handle,int(process._handle)):raise OSError(c.get_last_error(),'AssignProcessToJobObject failed')
        except BaseException:self.close();raise
    def close(self):
        if self.handle:self.k.CloseHandle(self.handle);self.handle=None

def memory_backend():
    if sys.platform=='win32':return 'windows_job_commit'
    if os.name=='posix':
        import resource
        if hasattr(resource,'RLIMIT_AS'):return 'posix_per_process_virtual_address'
    return 'unsupported'

def _cleanup(p,job):
    if job is not None:job.close()
    elif os.name=='posix':
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    if p.poll() is None:
        try:p.kill()
        except ProcessLookupError:pass
    try:p.wait(timeout=5)
    except subprocess.TimeoutExpired:raise RuntimeError('worker termination not confirmed') from None

def run_bounded(command,payload,limits=Limits(),cancel=None):
    """Collect at most output_bytes, kill descendants on timeout/cancel/overflow.
    Caller must use an internal worker command, not user-supplied arbitrary executables.
    """
    if len(payload)>limits.input_bytes:raise ValueError('worker input exceeds configured bound')
    if cancel is not None and cancel.is_set():raise ValueError('analysis worker cancelled')
    if limits.memory_mib and memory_backend()=='unsupported':raise ValueError('OS memory cap unavailable')
    env=worker_env(limits.threads);env['NATIVEEAR_WORKER_MEMORY_MIB']=str(limits.memory_mib)
    p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env,start_new_session=os.name=='posix')
    job=None;buf=bytearray();overflow=threading.Event();read_done=threading.Event();write_error=[];read_error=[]
    def read():
        try:
            while True:
                chunk=p.stdout.read1(65536)
                if not chunk:break
                if len(buf)+len(chunk)>limits.output_bytes:overflow.set();break
                buf.extend(chunk)
        except (OSError,ValueError) as e:read_error.append(str(e))
        finally:read_done.set()
    def write():
        try:p.stdin.write(payload);p.stdin.flush()
        except (OSError,ValueError) as e:write_error.append(str(e))
        finally:
            try:p.stdin.close()
            except OSError:pass
    threads=[];deadline=time.monotonic()+limits.timeout
    try:
        # Worker blocks on stdin until containment is established.
        if sys.platform=='win32':job=WindowsJob(p,limits.memory_mib)
        threads=[threading.Thread(target=read,daemon=True),threading.Thread(target=write,daemon=True)]
        for t in threads:t.start()
        while True:
            if overflow.is_set():raise ValueError('worker output exceeds configured bound')
            if cancel is not None and cancel.is_set():raise ValueError('analysis worker cancelled')
            if time.monotonic()>=deadline:raise ValueError('analysis worker timed out; no result accepted')
            if p.poll() is not None and read_done.is_set():break
            time.sleep(.01)
        if p.returncode or read_error or write_error:raise ValueError('analysis worker failed; no result accepted')
        return bytes(buf)
    finally:
        _cleanup(p,job)
        for t in threads:t.join(timeout=1)
        if not any(t.is_alive() for t in threads):
            p.stdout.close();p.stdin.close()

def bounded_call(roots,name,args,version,allow_audio,limits=Limits(),cancel=None):
    payload=json.dumps(dict(roots=list(map(str,roots)),name=name,args=args,version=version,allow_audio=bool(allow_audio)),allow_nan=False).encode()
    result=run_bounded([sys.executable,str(Path(__file__).resolve()),'worker'],payload,limits,cancel)
    try:r=json.loads(result)
    except (ValueError,UnicodeError):raise ValueError('worker returned invalid JSON') from None
    if not isinstance(r,dict) or not isinstance(r.get('content'),list):raise ValueError('invalid worker result contract')
    return r

def apply_worker_memory_limit(memory):
    # Windows is constrained by the parent Job Object; this is the POSIX child path.
    if memory and os.name=='posix':
        import resource
        cap=memory*1024*1024;_,hard=resource.getrlimit(resource.RLIMIT_AS)
        if hard!=resource.RLIM_INFINITY:cap=min(cap,hard)
        resource.setrlimit(resource.RLIMIT_AS,(cap,cap))

def worker():
    raw=sys.stdin.buffer.read(1024*1024+1)
    if len(raw)>1024*1024:raise ValueError('worker input exceeds 1 MiB')
    apply_worker_memory_limit(int(os.environ.get('NATIVEEAR_WORKER_MEMORY_MIB','0')))
    try:
        from deployment import Scope
        from mcp_local import Server
        r=json.loads(raw);s=Server(Scope(r['roots']),r['allow_audio']);s.version=r['version'];result=s.call(r['name'],r['args'])
        print(json.dumps(result,allow_nan=False,separators=(',',':')),flush=True)
    except Exception as e:print(json.dumps({'content':[{'type':'text','text':str(e)[:1000]}],'isError':True}),flush=True)

if __name__=='__main__':
    if sys.argv[1:]!=['worker']:raise SystemExit('internal worker entrypoint')
    worker()
