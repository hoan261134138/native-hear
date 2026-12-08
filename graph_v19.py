"""Request-local dependency executor and exact transform reuse. No global mutable cache."""
from dataclasses import dataclass, fields, is_dataclass
import time
import numpy as np

def _numpy_allocations(value):
    seen=set();allocations={};opaque=set()
    def visit(item):
        identity=id(item)
        if identity in seen:return
        seen.add(identity)
        if isinstance(item,np.ndarray):
            root=item
            while isinstance(root.base,np.ndarray):root=root.base
            storage=root.base if root.base is not None else root
            size=(storage.nbytes if isinstance(storage,memoryview) else
                  len(storage) if isinstance(storage,(bytes,bytearray)) else
                  storage.nbytes if isinstance(storage,np.ndarray) else root.nbytes)
            allocations[id(storage)]=(storage,int(size))
        elif isinstance(item,dict):
            for key,child in item.items():visit(key);visit(child)
        elif isinstance(item,(tuple,list,set,frozenset)):
            for child in item:visit(child)
        elif is_dataclass(item) and not isinstance(item,type):
            for field in fields(item):visit(getattr(item,field.name))
        elif not isinstance(item,(str,bytes,bytearray,int,float,bool,type(None))):
            opaque.add(type(item).__module__+'.'+type(item).__qualname__)
    visit(value)
    return {key:size for key,(_,size) in allocations.items()},opaque

@dataclass(frozen=True)
class Stage:
    dependencies: tuple
    function: object

class Graph:
    def __init__(self):
        self._stages={};self._values={};self._running=set();self.timings={};self.hits=0
        self._executed=[];self._released=[];self._run_called=False
    def add(self,name,deps,fn):
        if not isinstance(name,str) or not name or name in self._stages or len(self._stages)>=64:raise ValueError('invalid or duplicate stage')
        self._stages[name]=Stage(tuple(deps),fn)
        return self
    def get(self,name):
        if name in self._values:self.hits+=1;return self._values[name]
        if name in self._running:raise ValueError('dependency cycle: '+name)
        if name not in self._stages:raise ValueError('missing dependency: '+name)
        self._running.add(name)
        try:
            stage=self._stages[name];args=[self.get(d) for d in stage.dependencies];t=time.perf_counter()
            value=stage.function(*args);self.timings[name]=time.perf_counter()-t;self._values[name]=value
            if name not in self._executed:self._executed.append(name)
            return value
        finally:self._running.remove(name)
    def run(self,names,*,retain=()):
        """Evaluate requested roots and reclaim intermediates after their last consumer.

        ``get`` intentionally keeps its historical retain-everything behavior.
        This opt-in path retains roots and explicit ``retain`` stages only.
        """
        roots=(names,) if isinstance(names,str) else tuple(names)
        retained=set(retain)
        if not roots or any(not isinstance(n,str) or not n for n in roots):
            raise ValueError('at least one named output is required')
        if len(set(roots))!=len(roots) or not retained.issubset(self._stages):
            raise ValueError('duplicate roots or unknown retained stage')
        protected=set(roots)|retained
        needed=set();visiting=set();order=[]
        def visit(name):
            if name in visiting:raise ValueError('dependency cycle: '+name)
            if name in needed:return
            if name not in self._stages:raise ValueError('missing dependency: '+name)
            visiting.add(name)
            for dependency in self._stages[name].dependencies:visit(dependency)
            visiting.remove(name);needed.add(name);order.append(name)
        for root in roots:visit(root)
        for name in retained:visit(name)
        self._run_called=True
        remaining={name:0 for name in needed}
        for name in needed:
            if name in self._values:continue
            for dependency in self._stages[name].dependencies:
                remaining[dependency]+=1
        for name in order:
            if name not in self._values:
                stage=self._stages[name]
                args=[self._values[dependency] for dependency in stage.dependencies]
                started=time.perf_counter();value=stage.function(*args)
                self.timings[name]=time.perf_counter()-started
                self._values[name]=value
                if name not in self._executed:self._executed.append(name)
                for dependency in stage.dependencies:
                    remaining[dependency]-=1
                    if remaining[dependency]==0 and dependency not in protected and dependency in self._values:
                        del self._values[dependency];self._released.append(dependency)
        return {name:self._values[name] for name in roots}
    def report(self):
        stage_allocations={};opaque={}
        retained={}
        for name,value in self._values.items():
            arrays,unknown=_numpy_allocations(value);stage_allocations[name]=sum(arrays.values())
            opaque[name]=sorted(unknown)
            retained.update(arrays)
        report={'executed':list(self._executed),'not_requested':sorted(set(self._stages)-set(self._executed)),'dependencies':{k:list(v.dependencies) for k,v in self._stages.items()},'stage_wall_seconds':dict(self.timings),'reuse_hits':self.hits,'retained_numpy_bytes':sum(retained.values()),'retained_numpy_allocations':len(retained),'numpy_bytes_by_stage':stage_allocations,'opaque_value_types_by_stage':opaque}
        if self._run_called:
            report.update({'released_stages':list(self._released),'currently_retained_stages':list(self._values),'note':'Memory figures count retained NumPy backing allocations only; not peak RSS or temporary/native allocations.'})
        return report

class TransformCache:
    """Only reuse a named, explicitly versioned pure transform of immutable PCM.
    Caller must use the same operation key only for identical algorithms/parameters.
    Arrays are bound by object identity, held alive, never reused across requests.
    """
    def __init__(self,budget_bytes=32*1024*1024):
        if type(budget_bytes) is not int or not 0<=budget_bytes<=128*1024*1024:raise ValueError('invalid cache budget')
        self.budget=budget_bytes;self.bytes=0;self.input_bytes=0;self.hits=0;self.misses=0;self._cache={};self._inputs={}
    def get(self,pcm,sr,operation,fn):
        if not isinstance(pcm,np.ndarray) or pcm.flags.writeable or type(sr) is not int or not isinstance(operation,tuple):raise ValueError('immutable PCM and explicit transform key required')
        # Count and retain the immutable root buffer, not only the transform copy.
        base=pcm
        while isinstance(base.base,np.ndarray):
            base=base.base
            if base.flags.writeable:raise ValueError('mutable PCM base')
        backing=base.base
        if isinstance(backing,memoryview):
            if not backing.readonly or not isinstance(backing.obj,bytes):raise ValueError('PCM must be backed by immutable bytes')
            input_bytes=backing.nbytes
        elif isinstance(backing,bytes):
            input_bytes=len(backing)
        else:
            raise ValueError('PCM must be backed by immutable bytes')
        key=(id(pcm),sr,operation)
        if key in self._cache:self.hits+=1;return self._cache[key][1]
        self.misses+=1;result=fn(pcm,sr)
        if not isinstance(result,np.ndarray):raise ValueError('cache only supports ndarray transforms')
        # Store independent immutable bytes, preventing alias mutation through views.
        input_key=id(base)
        additional_input=0 if input_key in self._inputs else input_bytes
        if result.nbytes<=self.budget-self.bytes-self.input_bytes-additional_input and len(self._cache)<32:
            frozen=np.frombuffer(result.tobytes(order='C'),dtype=result.dtype).reshape(result.shape)
            self._cache[key]=(pcm,frozen);self.bytes+=frozen.nbytes
            if additional_input:
                self._inputs[input_key]=(base,input_bytes);self.input_bytes+=input_bytes
            return frozen
        return result
    def report(self):return {'hits':self.hits,'misses':self.misses,'retained_bytes':self.bytes+self.input_bytes,'retained_transform_bytes':self.bytes,'retained_input_bytes':self.input_bytes,'budget_bytes':self.budget,'entries':len(self._cache)}
