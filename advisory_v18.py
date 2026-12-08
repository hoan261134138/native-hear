"""Optional Jev review of bounded timing evidence. Advisory only, offline by default.
No audio, paths, identifiers, text annotations, or hashes of private media are transmitted.
No editor mutation. A supplied report is not proof of independently measured evidence.
"""
from __future__ import annotations
import argparse, hashlib, http.client, json, math, os, subprocess, sys
from pathlib import Path

MODEL='typesafe/jev-1.14'
MODEL_VERSION='typesafe/jev-1.14-20261014'
MAX_RESPONSE=65536
CHOICES={
    'recheck_capture':'Check capture coverage, clock anchors and missing evidence.',
    'inspect_reference':'Inspect reference matches and source/clip identity.',
    'inspect_mix':'Inspect clipping, masking and unresolved acoustic evidence.',
    'manual_review':'Request independent human or host review.',
}
QUESTIONS={'next_check':{'type':'choice','instructions':'Select one additional read-only diagnostic check. Do not approve editing, override local gates, infer missing facts, or make training decisions.', 'criteria':CHOICES}}
DECISIONS={'reanalyze','manual_review','propose_shifts','timing_pass_candidate'}
STATUSES={'manual_review','shift_candidate','within_frame'}
LOCAL={'reanalyze':'recheck_capture','manual_review':'manual_review','propose_shifts':'inspect_reference','timing_pass_candidate':'inspect_mix'}

def encode(obj):return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf-8')
def digest(obj):return hashlib.sha256(encode(obj)).hexdigest()
def number(x,lo,hi):
    if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('invalid numeric field')
    return float(x)
def summarize(report):
    if not isinstance(report,dict) or report.get('decision') not in DECISIONS:raise ValueError('expected local timing decision report')
    decision=report['decision'];events=report.get('events');extra=report.get('unassigned_hits',[]);issues=report.get('issues',[])
    if not isinstance(events,list) or len(events)>200 or not isinstance(extra,list) or len(extra)>1000 or not isinstance(issues,list) or len(issues)>200:raise ValueError('invalid or oversized timing evidence')
    counts={s:0 for s in sorted(STATUSES)};errors=[];uncertainties=[]
    for e in events:
        if not isinstance(e,dict):raise ValueError('invalid event')
        status=e.get('status',e.get('after'))
        if status not in STATUSES:raise ValueError('invalid event status')
        counts[status]+=1
        err=e.get('error_ms',e.get('after_error_ms'));unc=e.get('declared_uncertainty_ms')
        if err is not None:errors.append(abs(number(err,-60000,60000)))
        if unc is not None:uncertainties.append(number(unc,0,5000))
    # Reject clearly contradictory summaries; never grant a permission, even on a timing pass.
    if decision=='timing_pass_candidate' and (not events or counts['manual_review'] or counts['shift_candidate'] or extra or issues):raise ValueError('contradictory timing-pass report')
    if decision=='propose_shifts' and (not counts['shift_candidate'] or counts['manual_review'] or extra or issues):raise ValueError('contradictory shift report')
    return {'local_decision':decision,'event_counts':counts,'unassigned_count':len(extra),'issue_count':len(issues),'max_abs_error_ms':round(max(errors),3) if errors else None,'max_declared_uncertainty_ms':round(max(uncertainties),3) if uncertainties else None,'frame_ms':round(number(report['frame_ms'],1000/240,1000),3) if 'frame_ms' in report else None}

def prepare(report):
    summary=summarize(report)
    request={'model':MODEL,'state':{'task':'additional read-only native audio timing diagnostic; local decision is immutable; no training or editing authorization',**summary},'questions':QUESTIONS}
    return {'schema':'nativeear.advisory.request/0.18','request_sha256':digest(request),'local_report_sha256':digest(report),'request':request}

def parse_response(response):
    if not isinstance(response,dict) or response.get('model') not in (MODEL,MODEL_VERSION) or response.get('provider')!='TypeSafe':raise ValueError('unexpected advisory provider/model')
    answers=response.get('answers')
    if not isinstance(answers,dict) or set(answers)!={'next_check'}:raise ValueError('unexpected advisory answers')
    a=answers['next_check']
    if not isinstance(a,dict) or a.get('type')!='choice' or a.get('choice') not in CHOICES:raise ValueError('unknown advisory action')
    p=a.get('probabilities')
    if not isinstance(p,dict) or set(p)!=set(CHOICES):raise ValueError('unexpected probability keys')
    probs={k:number(v,0,1) for k,v in p.items()};conf=number(a.get('confidence'),0,1)
    if abs(sum(probs.values())-1)>.021 or probs[a['choice']]+1e-8<max(probs.values()):raise ValueError('inconsistent advisory probabilities')
    usage=response.get('usage',{})
    if not isinstance(usage,dict):raise ValueError('invalid usage')
    cost=number(usage['cost'],0,10) if 'cost' in usage else None
    return {'next_check':a['choice'],'confidence':conf,'assigned_probability':probs[a['choice']],'reported_cost_usd':cost,'model':response['model']}

def route(report,envelope=None):
    prepared=prepare(report);decision=report['decision'];local=LOCAL[decision]
    result={'schema':'nativeear.advisory.route/0.18','local_decision':decision,'local_next_check':local,'next_check':local,'additional_check':None,'editing_authorized':False,'advisory_status':'offline','advisory':None,'request_sha256':prepared['request_sha256'],'warning':'Read-only routing. Supplied evidence is not authenticated. External advice cannot authorize editing, establish sound identity, or replace local verification.'}
    if envelope is None:return result
    try:
        if not isinstance(envelope,dict) or envelope.get('request_sha256')!=prepared['request_sha256'] or envelope.get('local_report_sha256')!=prepared['local_report_sha256']:raise ValueError('stale advisory')
        parsed=parse_response(envelope.get('response'))
        result['advisory']=parsed
        # All local reanalysis, ambiguity, and reference gates remain mandatory.
        if decision=='timing_pass_candidate' and parsed['confidence']>=.8 and parsed['assigned_probability']>=.8:
            result.update(additional_check=parsed['next_check'] if parsed['next_check']!=local else None,advisory_status='accepted_additional_diagnostic')
        else:result['advisory_status']='recorded_local_gate_preserved'
    except (ValueError,TypeError,KeyError,OverflowError):result['advisory_status']='invalid_or_stale_fallback'
    return result

def route_file(scope,report,response=None):return route(scope.json(report),scope.json(response) if response else None)

def validate_request(request):
    # The worker may be invoked directly, so re-check the redaction contract here.
    if not isinstance(request,dict) or set(request)!={'model','state','questions'} or request['model']!=MODEL or request['questions']!=QUESTIONS:raise ValueError('invalid fixed advisory request')
    s=request['state'];keys={'task','local_decision','event_counts','unassigned_count','issue_count','max_abs_error_ms','max_declared_uncertainty_ms','frame_ms'}
    if not isinstance(s,dict) or set(s)!=keys or s['task']!='additional read-only native audio timing diagnostic; local decision is immutable; no training or editing authorization' or s['local_decision'] not in DECISIONS:raise ValueError('invalid state schema')
    c=s['event_counts']
    if not isinstance(c,dict) or set(c)!=STATUSES:raise ValueError('invalid counts')
    for v in c.values():
        if type(v) is not int or not 0<=v<=200:raise ValueError('invalid count')
    if sum(c.values())>200:raise ValueError('invalid event total')
    for k,hi in [('unassigned_count',1000),('issue_count',200)]:
        if type(s[k]) is not int or not 0<=s[k]<=hi:raise ValueError('invalid count')
    for k,lo,hi in [('max_abs_error_ms',0,60000),('max_declared_uncertainty_ms',0,5000),('frame_ms',4.166,1000)]:
        if s[k] is not None:number(s[k],lo,hi)
    return request

def _send(request):
    """Private worker only. Fixed HTTPS host/path; never follows redirects or retries."""
    validate_request(request)
    key=os.environ.get('OPENROUTER_API_KEY','')
    if not key:raise ValueError('credential unavailable')
    body=encode(request)
    if len(body)>8192:raise ValueError('request exceeds limit')
    conn=http.client.HTTPSConnection('openrouter.ai',timeout=10)
    try:
        conn.request('POST','/api/alpha/decisions',body=body,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','Accept':'application/json','X-Title':'NativeEar advisory'})
        response=conn.getresponse()
        if response.status!=200:raise ValueError('advisory HTTP failure')
        raw=response.read(MAX_RESPONSE+1)
        if len(raw)>MAX_RESPONSE:raise ValueError('advisory response exceeds limit')
        obj=json.loads(raw);parse_response(obj);return obj
    finally:conn.close()

def consult(report,allow_paid=False):
    if allow_paid is not True:raise PermissionError('explicit paid call permission required')
    prepared=prepare(report)
    if not os.environ.get('OPENROUTER_API_KEY'):return {**route(report),'advisory_status':'credential_unavailable_fallback'}
    try:
        # Wall-clock limit including connect, headers and body. No automatic retry.
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'_worker'],input=encode(prepared['request']),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=20,check=True)
        if len(p.stdout)>MAX_RESPONSE:raise ValueError('response exceeds limit')
        envelope={'request_sha256':prepared['request_sha256'],'local_report_sha256':prepared['local_report_sha256'],'response':json.loads(p.stdout)}
        result=route(report,envelope)
        return result
    except (subprocess.SubprocessError,OSError,ValueError,TypeError):return {**route(report),'advisory_status':'transport_or_response_failure_fallback','charge_status':'unknown; a failed response may still incur a charge'}

def main():
    if sys.argv[1:]==['_worker']:
        try:
            request=json.loads(sys.stdin.buffer.read(8193));sys.stdout.buffer.write(encode(_send(request)))
        except Exception:return 1
        return 0
    from deployment import Scope
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('report');p.add_argument('--response');p.add_argument('--prepare',action='store_true');p.add_argument('--allow-paid',action='store_true');a=p.parse_args()
    if sum((bool(a.response),a.prepare,a.allow_paid))>1:p.error('choose at most one mode')
    scope=Scope([a.root]);r=scope.json(a.report)
    out=prepare(r) if a.prepare else consult(r,True) if a.allow_paid else route(r,scope.json(a.response) if a.response else None)
    print(json.dumps(out,indent=2,allow_nan=False));return 0
if __name__=='__main__':raise SystemExit(main())
