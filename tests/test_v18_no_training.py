import json, tempfile, unittest, subprocess, sys, os
from pathlib import Path
from unittest.mock import patch
from advisory_v18 import prepare, route, consult, parse_response, CHOICES, MODEL_VERSION, validate_request, _send

def report(decision='timing_pass_candidate'):
    s={'timing_pass_candidate':'within_frame','propose_shifts':'shift_candidate','manual_review':'manual_review','reanalyze':'manual_review'}[decision]
    return {'decision':decision,'events':[{'status':s,'error_ms':10.,'id':'PRIVATE_ID','asset':'PRIVATE_ASSET','reason':'PRIVATE_NOTE'}], 'unassigned_hits':[],'frame_ms':1000/30,'path':'PRIVATE_PATH','media_sha256':'PRIVATE_HASH'}
def envelope(r,choice='inspect_reference',confidence=.9):
    p=prepare(r);return {'request_sha256':p['request_sha256'],'local_report_sha256':p['local_report_sha256'],'response':{'model':MODEL_VERSION,'provider':'TypeSafe','answers':{'next_check':{'type':'choice','choice':choice,'confidence':confidence,'probabilities':{k:.91 if k==choice else .03 for k in CHOICES}}},'usage':{'cost':.00012}}}
class Advisory(unittest.TestCase):
    def test_redaction(self):
        p=prepare(report());self.assertNotIn('PRIVATE',json.dumps(p['request']));self.assertNotIn('media_sha256',json.dumps(p['request']));self.assertEqual(p,prepare(report()))
    def test_local_default(self):
        for d in ('reanalyze','manual_review','propose_shifts','timing_pass_candidate'):
            with patch('advisory_v18._send',side_effect=AssertionError('network')):r=route(report(d));self.assertEqual(r['local_decision'],d);self.assertFalse(r['editing_authorized']);self.assertEqual(r['advisory_status'],'offline')
    def test_hard_gates(self):
        for d in ('reanalyze','manual_review','propose_shifts'):
            r=report(d);o=route(r,envelope(r,'inspect_mix'));self.assertEqual(o['next_check'],o['local_next_check']);self.assertEqual(o['local_decision'],d);self.assertFalse(o['editing_authorized'])
    def test_optional_check(self):
        r=report();o=route(r,envelope(r));self.assertEqual(o['advisory_status'],'accepted_additional_diagnostic');self.assertEqual(o['additional_check'],'inspect_reference');self.assertEqual(o['next_check'],'inspect_mix');self.assertFalse(o['editing_authorized'])
    def test_weak_confidence(self):
        r=report();o=route(r,envelope(r,confidence=.2));self.assertEqual(o['next_check'],o['local_next_check'])
    def test_stale_report(self):
        r=report();e=envelope(r);r['path']='changed';self.assertEqual(route(r,e)['advisory_status'],'invalid_or_stale_fallback')
    def test_unexpected_action(self):
        r=report();e=envelope(r);e['response']['answers']['next_check']['choice']='approve';self.assertEqual(route(r,e)['advisory_status'],'invalid_or_stale_fallback')
    def test_bad_probs(self):
        r=report();e=envelope(r);e['response']['answers']['next_check']['probabilities']['inspect_reference']=float('nan');self.assertEqual(route(r,e)['advisory_status'],'invalid_or_stale_fallback')
    def test_inconsistent_gate(self):
        r=report();r['events'][0]['status']='manual_review';self.assertRaises(ValueError,prepare,r)
    def test_permission_missing_key(self):
        self.assertRaises(PermissionError,consult,report());
        with patch.dict(os.environ,{},clear=True):self.assertEqual(consult(report(),True)['advisory_status'],'credential_unavailable_fallback')
    def test_transport_timeout(self):
        with patch.dict(os.environ,{'OPENROUTER_API_KEY':'fake-fixture'}),patch('advisory_v18.subprocess.run',side_effect=subprocess.TimeoutExpired('fixture',20)):
            self.assertEqual(consult(report(),True)['advisory_status'],'transport_or_response_failure_fallback')
    def test_mock_success(self):
        r=report();response=envelope(r)['response'];p=subprocess.CompletedProcess([],0,json.dumps(response).encode())
        with patch.dict(os.environ,{'OPENROUTER_API_KEY':'fake-fixture'}),patch('advisory_v18.subprocess.run',return_value=p) as send:
            self.assertEqual(consult(r,True)['additional_check'],'inspect_reference');self.assertNotIn(b'PRIVATE',send.call_args.kwargs['input'])
    def test_direct_worker_rejects_unredacted_request(self):
        p=prepare(report())['request'];p['state']['path']='PRIVATE_PATH'
        with patch('advisory_v18.http.client.HTTPSConnection') as conn:
            self.assertRaises(ValueError,_send,p);conn.assert_not_called()
    def test_valid_request_contract(self):
        p=prepare(report())['request'];self.assertEqual(p,validate_request(p));p['state']['event_counts']['within_frame']=True;self.assertRaises(ValueError,validate_request,p)
    def test_http_failure_no_retry(self):
        with patch.dict(os.environ,{'OPENROUTER_API_KEY':'fake-fixture'}),patch('advisory_v18.http.client.HTTPSConnection') as conn:
            conn.return_value.getresponse.return_value.status=302
            self.assertRaises(ValueError,_send,prepare(report())['request']);conn.return_value.request.assert_called_once();conn.return_value.close.assert_called_once()
    def test_actual_mcp_offline(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'report.json').write_text(json.dumps(report()));msgs=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='route_timing_advisory',arguments=dict(report='report.json')))];p=subprocess.run([sys.executable,'mcp_local.py','--root',d,'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,msgs))+'\n',text=True,capture_output=True,check=True,timeout=30);r=json.loads(p.stdout.splitlines()[-1])['result'];self.assertFalse(r['isError'],r);self.assertFalse(json.loads(r['content'][0]['text'])['editing_authorized'])
if __name__=='__main__':unittest.main()
