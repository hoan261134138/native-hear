import json,sys,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from reasoning_v12 import answer,evidence_file,canonical
from memory_v12 import Ledger,GapAwareStream
from clock_v12 import map_anchors
SR=16000

def tone():return .1*np.sin(np.arange(SR)*2*np.pi*100/SR)
def row(a=0,b=16000):return dict(start_sample=a,finalized_through_sample=b,sample_rate=SR,reference_hits=[dict(asset='punch',start_s=(a+100)/SR,end_s=(a+800)/SR,similarity=.98)],unclassified_attacks_s=[(a+200)/SR],search_truncated=False)
class Reasoning(unittest.TestCase):
    def test_description_and_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.wav';wavfile.write(p,SR,tone().astype('float32'));e=evidence_file(p);r=answer(e,'describe');self.assertIn('Semantic identity is not established',r['answer']);self.assertGreater(answer(e,'bass')['evidence']['bass_fraction'],.9);self.assertEqual(answer(e,'presence','dog')['status'],'unknown');self.assertEqual(answer(e,'what animal is making this sound')['status'],'unknown')
    def test_reference_scoped_count(self):
        e=dict(duration_s=2,events=[dict(kind='reference_match',label='punch',start_s=.5),dict(kind='reference_match',label='punch',start_s=1.5)],reference_labels=['punch'],reference_search_truncated=False,limitations=[])
        self.assertEqual(len(answer(e,'count','body punch',0,1)['evidence']['matches']),1);self.assertEqual(len(answer(e,'how many punches')['evidence']['matches']),2);self.assertEqual(answer(e,'presence','punch',.7,1)['status'],'unknown');self.assertEqual(answer(e,'loudness',start_s=.1)['status'],'unknown');self.assertRaises(ValueError,answer,e,'events',None,1,3)
    def test_no_semantic_from_clip(self):
        e=dict(duration_s=1,events=[],reference_labels=[],reference_search_truncated=False,limitations=[],clip_prediction={'label':'dog'});self.assertEqual(answer(e,'count','dog')['status'],'unknown')
    def test_aliases(self):self.assertEqual(canonical('Dog barking'),'dog');self.assertEqual(canonical('clock ticking'),'clock_tick')
class Retrieval(unittest.TestCase):
    def test_exact_reference_ranking(self):
        from retrieval_v12 import retrieve
        from deployment import Scope
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);x=tone();wavfile.write(p/'a.wav',SR,x.astype('float32'));wavfile.write(p/'b.wav',SR,(.1*np.sin(np.arange(SR)*2*np.pi*1000/SR)).astype('float32'));wavfile.write(p/'s.wav',SR,np.zeros(SR,dtype='float32'));(p/'refs.json').write_text(json.dumps({'match':'a.wav','different':'b.wav','silent':'s.wav'}));r=retrieve(Scope([d]),'a.wav','refs.json');self.assertEqual(r['candidates'][0]['reference'],'match');self.assertEqual(r['candidates'][0]['distance'],0);self.assertEqual(r['candidates'][0]['temporal_similarity'],1);self.assertIn('temporal_components',r['candidates'][0]);self.assertEqual(r['silent_references'],['silent']);self.assertEqual(retrieve(Scope([d]),'s.wav','refs.json')['status'],'unknown')
    def test_reference_from_waveform(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rng=np.random.default_rng(42);ref=rng.normal(0,.1,1600).astype('float32');x=np.zeros(SR,dtype='float32');x[3200:4800]=ref;wavfile.write(p/'mix.wav',SR,x);wavfile.write(p/'ref.wav',SR,ref);(p/'assets.json').write_text(json.dumps({'punch':'ref.wav'}));e=evidence_file(p/'mix.wav',p/'assets.json');a=answer(e,'when does punch occur');self.assertAlmostEqual(a['evidence']['matches'][0]['start_s'],.2,delta=.005)
class Memory(unittest.TestCase):
    def test_persistence_gaps_and_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.sqlite'
            with Ledger(p) as db:
                self.assertTrue(db.append('s',row()));self.assertFalse(db.append('s',row()));self.assertTrue(db.append('s',row(32000,48000)))
                r=row();r['reference_hits'][0]['similarity']=.5;self.assertRaises(ValueError,db.append,'s',r);self.assertRaises(ValueError,db.append,'s',row(12000,15000));self.assertTrue(db.append('another',row()))
            with Ledger(p,True) as db:
                r=db.search('s',label='body punch');self.assertEqual(len(r['events']),2);self.assertEqual(r['coverage_intervals_s'],[[0,1],[2,3]]);self.assertTrue(db.search('s',limit=1)['truncated']);self.assertRaises(ValueError,db.append,'s',row());self.assertEqual(len(db.search('another')['events']),2)
    def test_bad_windows(self):
        with tempfile.TemporaryDirectory() as d, Ledger(Path(d)/'m.db') as db:
            r=row();r['unclassified_attacks_s']=[1];self.assertRaises(ValueError,db.append,'s',r);self.assertRaises(ValueError,db.append,'bad session',row());r=row();r['reference_hits'][0]['similarity']=float('nan');self.assertRaises(ValueError,db.append,'s',r)
    def test_stream_gap(self):
        g=GapAwareStream(SR,1,block_s=.25);r=g.feed(tone(),0);r+=g.feed(tone(),2*SR);r+=g.finish();self.assertEqual(r[0]['start_sample'],0);self.assertEqual(r[-1]['finalized_through_sample'],3*SR);self.assertTrue(all(v['finalized_through_sample']<=SR or v['start_sample']>=2*SR for v in r));self.assertTrue(any(v['segment']==1 for v in r));self.assertEqual(g.finish(),[]);self.assertRaises(ValueError,g.feed,tone(),3*SR)
    def test_reorder(self):
        g=GapAwareStream(SR,1);g.feed(tone(),0);self.assertRaises(ValueError,g.feed,tone(),SR-1)
    def test_cli_pcm(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.db';q=subprocess.run([sys.executable,'nativeear_v12.py','stream',str(p),'stream','--sample-rate',str(SR),'--channels','1','--block','.25'],input=(tone()*32767).astype('<i2').tobytes(),capture_output=True,check=True,timeout=30);self.assertTrue(q.stdout)
            with Ledger(p,True) as db:self.assertEqual(db.search('stream')['coverage_intervals_s'],[[0,1]])
class Clock(unittest.TestCase):
    def test_drift(self):
        a=[dict(sample=i*SR*10,timeline_s=3+i*10*1.0001) for i in range(3)];r=map_anchors(5*SR,SR,a);self.assertAlmostEqual(r['timeline_s'],8.0005,places=7);self.assertAlmostEqual(r['drift_ppm'],100,places=5);self.assertEqual(map_anchors(25*SR,SR,a)['status'],'unknown')
    def test_discontinuity(self):
        a=[dict(sample=i*SR,timeline_s=i+(0.5 if i==2 else 0)) for i in range(3)];self.assertEqual(map_anchors(SR,SR,a)['status'],'unknown');self.assertRaises(ValueError,map_anchors,0,SR,list(reversed(a)))
class MCP(unittest.TestCase):
    def test_new_tools_and_scope(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'a.wav',SR,tone().astype('float32'));(p/'anchors.json').write_text(json.dumps([dict(sample=0,timeline_s=0),dict(sample=SR,timeline_s=1)]));
            with Ledger(p/'m.db') as db:db.append('s',row())
            messages=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized')]
            for i,(name,args) in enumerate([('ask_audio',{'media':'a.wav','question':'describe'}),('search_listening_memory',{'ledger':'m.db','session':'s'}),('map_clock_anchors',{'anchors':'anchors.json','sample':8000,'sample_rate':SR}),('search_listening_memory',{'ledger':'../outside.db','session':'s'})],2):messages.append(dict(jsonrpc='2.0',id=i,method='tools/call',params=dict(name=name,arguments=args)))
            q=subprocess.run([sys.executable,'mcp_local.py','--root',d],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30);r=[json.loads(i) for i in q.stdout.splitlines()];self.assertEqual([v['result']['isError'] for v in r[1:]],[False,False,False,True]);self.assertEqual(json.loads(r[3]['result']['content'][0]['text'])['timeline_s'],.5)
if __name__=='__main__':unittest.main()
