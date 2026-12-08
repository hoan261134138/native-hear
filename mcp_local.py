"""Small read-only legacy MCP stdio endpoint, no MCP SDK dependency.
Supports initialize lifecycle revisions through 2025-11-25 only. Not a general MCP implementation.
"""
import argparse,json,sys,math
from deployment import Scope, scoped_review,preflight,audio_excerpt,map_clock
VERSIONS=('2025-11-25','2025-06-18','2025-03-26','2024-11-05')

def tool(name,description,props,required):
    return {'name':name,'description':description,'inputSchema':{'type':'object','properties':{k:{'type':v} for k,v in props.items()},'required':required,'additionalProperties':False},'annotations':{'readOnlyHint':True,'destructiveHint':False,'openWorldHint':False}}
class Server:
    def __init__(self,scope,allow_audio=False,isolated=False,timeout=60,threads=2,memory_mib=0):
        self.scope=scope;self.allow_audio=allow_audio;self.version=None;self.ready=False;self.isolated=isolated;self.timeout=timeout;self.threads=threads;self.memory_mib=memory_mib
    def tools(self):
        result=[tool('review_audio','Review real waveform independently of the intended timeline. All files must be in authorized roots.',{'media':'string','assets':'string','handoff':'string','model':'string','music':'string','fingerprints':'boolean'},['media']),tool('preflight_project','Check media, asset paths, declared contact offsets and timeline boundary issues.',{'media':'string','assets':'string','handoff':'string'},['media','assets','handoff']),tool('map_capture_clock','Convert a sample position using a separately verified capture-to-timeline anchor.',{'sample':'number','sample_rate':'number','anchor_sample':'number','anchor_timeline_s':'number'},['sample','sample_rate','anchor_sample','anchor_timeline_s'])]
        result.append(tool('classify_sound','Closed-set clip recognition with a locally trained v7 kernel model. Scores are not calibrated.',{'media':'string','model':'string'},['media','model']))
        result.append(tool('classify_sound_neural','Locally trained v8 CNN with separate calibration and prediction sets; optional CPU PyTorch dependency.',{'media':'string','model':'string'},['media','model']))
        result.append(tool('classify_sound_fusion','Source-only multi-view acoustic classifier with calibrated prediction sets and exemplar distance alarm.',{'media':'string','model':'string'},['media','model']))
        result.append(tool('inspect_acoustic_tokens','Read acoustic cluster IDs from a caller-supplied local tokenizer checkpoint; not semantic labels.',{'media':'string','model':'string'},['media','model']))
        result.append(tool('classify_sound_open','Apply a frozen, model-bound unfamiliar-sound gate to fusion predictions; requires local calibration artifact.',{'media':'string','model':'string','gate':'string'},['media','model','gate']))
        result.append(tool('analyze_music_rhythm','Observed pulse path and local tempo hypotheses; meter is not verified.',{'media':'string'},['media']))
        result.append(tool('measure_perception','Gated loudness, estimated true peak, stereo cues, impact proxies and optional aligned-stem masking.',{'media':'string','background':'string'},['media']))
        result.append(tool('inspect_source_candidates','Read-only stereo-consistent source candidate analysis; optional explicit local separator checkpoint.',{'media':'string','model':'string'},['media']))
        result.append(tool('ask_audio','Bounded evidence-grounded audio questions; no timeline input or free-form semantic hearing. Optional reference assets and local fusion model.',{'media':'string','question':'string','label':'string','start_s':'number','end_s':'number','assets':'string','model':'string'},['media','question']))
        result.append(tool('search_listening_memory','Read only acoustic event candidates and observation coverage from an explicitly created local ledger.',{'ledger':'string','session':'string','label':'string','start_s':'number','end_s':'number','limit':'number'},['ledger','session']))
        result.append(tool('map_clock_anchors','Interpolate independently measured capture-clock anchors from a scoped JSON array; reject inconsistent clocks.',{'anchors':'string','sample':'number','sample_rate':'number'},['anchors','sample','sample_rate']))
        result.append(tool('retrieve_similar_audio','Rank acoustic descriptor similarity against up to 20 explicit local references (5s each); no model or fit.',{'media':'string','assets':'string','limit':'number'},['media','assets']))
        result.append(tool('plan_edit_timing','Read-only timing proposals using actual reference matches and independently supplied visual contacts, validated offsets and clock anchors.',{'media':'string','assets':'string','visual':'string','offsets':'string','clock':'string'},['media','assets','visual','offsets','clock']))
        result.append(tool('verify_edit_timing','Compare distinct renders against fixed independently supplied visual intent and reference assets; timing only, never commits edits.',{'before':'string','after':'string','assets':'string','visual':'string','offsets':'string','before_clock':'string','after_clock':'string'},['before','after','assets','visual','offsets','before_clock','after_clock']))
        result.append(tool('review_integrated','Unified read-only waveform review; optional local checkpoints, provenance-grounded acoustic evidence, no automatic training or semantic assurance.',{'media':'string','assets':'string','event_model':'string','fusion_model':'string','neural_model':'string','token_model':'string','separator_model':'string','background':'string','include_stems':'boolean','fingerprints':'boolean','include_complex_evidence':'boolean','include_prcs_evidence':'boolean','question':'string','profile':'string'},['media']))
        result.append(tool('simulate_edit_transaction','Build a reversible dry-run from measured timing evidence and explicitly bound snapshot clip identities; no editor changes.',{'media':'string','assets':'string','visual':'string','offsets':'string','clock':'string','snapshot':'string','bindings':'string'},['media','assets','visual','offsets','clock','snapshot','bindings']))
        result.append(tool('inspect_capcut_draft','Read exact microsecond audio timeline from scoped CapCut draft and explicit clip confirmations; no editor writes.',{'draft':'string','confirmation':'string'},['draft','confirmation']))
        result.append(tool('prepare_capcut_batch','Prepare but never execute a bounded external batch for a named disposable copy; requires explicit identity and revision bindings.',{'draft':'string','confirmation':'string','plan':'string','bindings':'string','project_name':'string'},['draft','confirmation','plan','bindings','project_name']))
        result.append(tool('verify_capcut_draft_change','Verify exact before/after draft change against a prepared request; not rendered audio approval.',{'before':'string','after':'string','prepared':'string'},['before','after','prepared']))
        result.append(tool('inspect_acoustic_scene','Read-only overlapping acoustic candidate graph, with reference, optional local event and separator evidence. No physical source counts or semantic verification.',{'media':'string','assets':'string','event_model':'string','separator_model':'string','include_stems':'boolean','fingerprints':'boolean'},['media']))
        result.append(tool('inspect_model_compatibility','Inspect the family and bounded metadata of a local NPZ artifact, not proof of training.',{'model':'string','expected':'string'},['model']))
        result.append(tool('route_timing_advisory','Offline read-only routing of a local timing report and optional externally obtained advisory response; no paid calls or editing authorization.',{'report':'string','response':'string'},['report']))
        result.append(tool('rank_audio_text_candidates','Optional explicit local audio-text alignment checkpoint; candidate similarities only, no verified semantic labels or training.',{'media':'string','candidates':'string','model':'string'},['media','candidates']))
        result.append(tool('inspect_render_coverage','Check audio/video stream extents and actual decoded audio duration; missing coverage is unknown, not silence. No gap-free or synchronization claim.',{'media':'string','tolerance_s':'number'},['media']))
        result.append(tool('inspect_audio_timing','Associate decoded-frame PTS with PCM sample ranges only when frame and decoded totals match; packet mapping and codec-delay correction remain unknown.',{'media':'string','max_seconds':'number','tolerance_s':'number'},['media']))
        if self.allow_audio and self.version in ('2025-11-25','2025-06-18','2025-03-26'):result.append(tool('get_audio_excerpt','Return actual PCM WAV content to an audio-capable host. Explicit export permission required; no semantic hearing guarantee.',{'media':'string','start_s':'number','duration_s':'number'},['media','start_s','duration_s']))
        return result
    def call(self,name,args,cancel=None):
        schema=next((x['inputSchema'] for x in self.tools() if x['name']==name),None)
        if schema is None:raise ValueError('unknown or disabled tool')
        if not isinstance(args,dict) or set(args)-schema['properties'].keys() or set(schema['required'])-args.keys():raise ValueError('missing or unexpected arguments')
        for k,v in args.items():
            t=schema['properties'][k]['type'];valid=(isinstance(v,str) if t=='string' else type(v) is bool if t=='boolean' else type(v) in (float,int) and math.isfinite(v))
            if not valid:raise ValueError('invalid argument type: '+k)
        if self.isolated:
            from runtime_v15 import bounded_call,Limits
            return bounded_call(self.scope.roots,name,args,self.version,self.allow_audio,Limits(self.timeout,self.threads,self.memory_mib),cancel)
        if name=='get_audio_excerpt':return {'content':[audio_excerpt(self.scope,**args,allow=self.allow_audio)]}
        if name=='inspect_render_coverage':
            from render_coverage_v20 import inspect_render
            result=inspect_render(self.scope,**args)
        elif name=='inspect_audio_timing':
            from render_coverage_v20 import inspect_audio_timing
            result=inspect_audio_timing(self.scope,**args)
        elif name=='rank_audio_text_candidates':
            from nativeear_v19 import candidate_rank
            result=candidate_rank(self.scope,**args)
        elif name=='route_timing_advisory':
            from advisory_v18 import route_file
            result=route_file(self.scope,**args)
        elif name=='inspect_model_compatibility':
            from model_catalog_v15 import inspect_model
            result=inspect_model(self.scope.path(args['model'],{'.npz'}),args.get('expected'))
        elif name in ('inspect_capcut_draft','prepare_capcut_batch','verify_capcut_draft_change'):
            from capcut_v16 import inspect_file,prepare_file,verify_file
            result={'inspect_capcut_draft':inspect_file,'prepare_capcut_batch':prepare_file,'verify_capcut_draft_change':verify_file}[name](self.scope,**args)
        elif name=='review_audio':result=scoped_review(self.scope,**args)
        elif name=='inspect_acoustic_scene':
            from integrated_v14 import review
            a=dict(args);a.setdefault('include_stems',True)
            r=review(self.scope,**a);result={'media_sha256':r['media_sha256'],'input_provenance':r['input_provenance'],'model_provenance':r['model_provenance'],'scene':r['acoustic_scene']}
        elif name=='review_integrated':
            from integrated_v14 import review
            result=review(self.scope,**args)
        elif name=='simulate_edit_transaction':
            from transaction_v14 import transaction_file
            result=transaction_file(self.scope,**args)
        elif name=='preflight_project':result=preflight(self.scope,**args)
        elif name in ('plan_edit_timing','verify_edit_timing'):
            from decision_v13 import plan,verify
            result=(plan if name=='plan_edit_timing' else verify)(self.scope,**args)
        elif name=='retrieve_similar_audio':
            from retrieval_v12 import retrieve
            result=retrieve(self.scope,args['media'],args['assets'],args.get('limit',5))
        elif name=='ask_audio':
            from reasoning_v12 import evidence_file,answer
            from deployment import MEDIA
            a=dict(args);media=self.scope.path(a.pop('media'),MEDIA);assets=a.pop('assets',None);model=a.pop('model',None)
            if assets is not None:self.scope.assets(assets);assets=self.scope.path(assets,{'.json'})
            if model is not None:model=self.scope.path(model,{'.npz'})
            result=answer(evidence_file(media,assets,model),**a)
        elif name=='search_listening_memory':
            from memory_v12 import Ledger
            a=dict(args);path=self.scope.path(a.pop('ledger'),{'.sqlite','.db'})
            with Ledger(path,readonly=True) as db:result=db.search(**a)
        elif name=='map_clock_anchors':
            from clock_v12 import map_anchors
            a=dict(args);anchors=self.scope.json(a.pop('anchors'));result=map_anchors(anchors=anchors,**a)
        elif name in ('analyze_music_rhythm','measure_perception','inspect_source_candidates'):
            from nativeear_v11 import music_file,perception_file,separation_file
            from deployment import MEDIA
            media=self.scope.path(args['media'],MEDIA)
            if name=='analyze_music_rhythm':result=music_file(media)
            elif name=='measure_perception':result=perception_file(media,self.scope.path(args['background'],MEDIA) if 'background' in args else None)
            else:result=separation_file(media,self.scope.path(args['model'],{'.npz'}) if 'model' in args else None)
        elif name in ('inspect_acoustic_tokens','classify_sound_open'):
            from nativeear_v10 import inspect_tokens,classify_open
            from deployment import MEDIA
            media=self.scope.path(args['media'],MEDIA);model=self.scope.path(args['model'],{'.npz'})
            result=inspect_tokens(media,model) if name=='inspect_acoustic_tokens' else classify_open(media,model,self.scope.path(args['gate'],{'.json'}))
        elif name in ('classify_sound','classify_sound_neural','classify_sound_fusion'):
            if name=='classify_sound_neural':
                from nativeear_v8 import classify_file
            elif name=='classify_sound_fusion':
                from nativeear_v9 import classify_file
            else:
                from nativeear_v7 import classify_file
            from deployment import MEDIA
            result=classify_file(self.scope.path(args['media'],MEDIA),self.scope.path(args['model'],{'.npz'}))
        else:result={'timeline_s':map_clock(**args),'warning':'Anchor must be measured independently; clock drift is not corrected.'}
        return {'content':[{'type':'text','text':json.dumps(result,allow_nan=False)}],'isError':False}
    def handle(self,m,cancel=None):
        def response(result=None,code=None,message=None):
            r={'jsonrpc':'2.0','id':m.get('id')};r.update({'result':result} if code is None else {'error':{'code':code,'message':message}});return r
        if m.get('jsonrpc')!='2.0' or not isinstance(m.get('method'),str):return response(code=-32600,message='Invalid Request')
        method=m['method'];p=m.get('params',{})
        if 'id' not in m:
            if method=='notifications/initialized' and self.version:self.ready=True
            return None
        if not isinstance(p,dict):return response(code=-32602,message='Invalid params')
        if method=='initialize':
            v=p.get('protocolVersion');self.version=v if v in VERSIONS else VERSIONS[0];self.ready=False
            return response({'protocolVersion':self.version,'capabilities':{'tools':{'listChanged':False}},'serverInfo':{'name':'NativeEar Local','version':'0.20.0'}})
        if method=='ping':return response({})
        if not self.ready:return response(code=-32002,message='Initialize first')
        if method=='tools/list':return response({'tools':self.tools()})
        if method=='tools/call':
            try:return response(self.call(p.get('name'),p.get('arguments',{}),cancel))
            except Exception as e:return response({'content':[{'type':'text','text':str(e)[:1000]}],'isError':True})
        return response(code=-32601,message='Method not found')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',action='append',required=True);p.add_argument('--allow-audio-content',action='store_true');p.add_argument('--isolated',action='store_true');p.add_argument('--timeout',type=int,choices=range(1,181),default=60);p.add_argument('--threads',type=int,choices=range(1,9),default=2);p.add_argument('--memory-mib',type=int,default=0,help='Optional OS worker memory cap; Windows job commit or POSIX per-process virtual address');a=p.parse_args()
    from runtime_v15 import Limits
    try:Limits(a.timeout,a.threads,a.memory_mib)
    except ValueError as e:p.error(str(e))
    if a.memory_mib and not a.isolated:p.error('--memory-mib requires --isolated')
    s=Server(Scope(a.root),a.allow_audio_content,a.isolated,a.timeout,a.threads,a.memory_mib)
    serve(s)

def serve(s):
    # One active worker; keep reading cancellation/ping without creating a queue of expensive calls.
    import threading
    out_lock=threading.Lock();active=None
    def emit(r):
        if r is not None:
            with out_lock:print(json.dumps(r,allow_nan=False,separators=(',',':')),flush=True)
    def run(m,cancel):
        try:emit(s.handle(m,cancel))
        except Exception:emit({'jsonrpc':'2.0','id':m.get('id'),'error':{'code':-32603,'message':'Internal error'}})
    try:
        while True:
            raw=sys.stdin.buffer.readline(1024*1024+1)
            if not raw:break
            if len(raw)>1024*1024:
                if active:active[2].set()
                print('oversized request; closing',file=sys.stderr);break
            if active and not active[1].is_alive():active[1].join();active=None
            try:m=json.loads(raw)
            except Exception:emit({'jsonrpc':'2.0','id':None,'error':{'code':-32700,'message':'Parse error'}});continue
            if not isinstance(m,dict):emit({'jsonrpc':'2.0','id':None,'error':{'code':-32600,'message':'Invalid Request'}});continue
            method=m.get('method');params=m.get('params',{})
            if method=='notifications/cancelled' and 'id' not in m and m.get('jsonrpc')=='2.0':
                if active and isinstance(params,dict) and 'requestId' in params and type(params['requestId']) is type(active[0]) and params['requestId']==active[0]:active[2].set()
                continue
            if active and method in ('tools/call','initialize'):
                if 'id' in m:emit({'jsonrpc':'2.0','id':m['id'],'error':{'code':-32000,'message':'One isolated analysis already in progress; retry after completion'}})
                continue
            if s.isolated and s.ready and method=='tools/call' and 'id' in m and m.get('jsonrpc')=='2.0':
                e=threading.Event();t=threading.Thread(target=run,args=(m,e));active=(m['id'],t,e);t.start()
            else:
                try:emit(s.handle(m))
                except Exception:emit({'jsonrpc':'2.0','id':m.get('id'),'error':{'code':-32603,'message':'Internal error'}})
    finally:
        # EOF can be a piped batch request; finish the bounded active call normally.
        if active:active[1].join()

if __name__=='__main__':main()
