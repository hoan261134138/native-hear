"""Explicit local persistent listening ledger. No raw audio, no automatic capture.
Bounded SQLite database, idempotent window writes and read-only search.
"""
import sqlite3,json,math,re,hashlib
from pathlib import Path
from nativeear_v5 import StreamReview
from nativeear import audio
from reasoning_v12 import canonical
MAX_DB=128*1024*1024
MAX_WINDOWS=100000
MAX_REPORT=128*1024

def _sid(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}',s):raise ValueError('invalid session identifier')
    return s

def _int(n):
    if type(n) is not int or not 0<=n<=2**53-1:raise ValueError('invalid sample position')
    return n

def _validate(r):
    if not isinstance(r,dict):raise ValueError('report object required')
    a,b,sr=map(_int,(r['start_sample'],r['finalized_through_sample'],r['sample_rate']))
    if b<=a or not 8000<=sr<=192000 or b-a>sr*5:raise ValueError('invalid window')
    hits=r.get('reference_hits',[]);attacks=r.get('unclassified_attacks_s',[])
    if not isinstance(hits,list) or not isinstance(attacks,list) or len(hits)>100 or len(attacks)>250:raise ValueError('invalid event lists')
    def valid_time(t):return type(t) in (float,int) and math.isfinite(t) and a/sr-1e-9<=t<b/sr
    clean=[]
    for h in hits:
        label=h['asset'];t=h['start_s'];end=h['end_s'];sim=h['similarity']
        if not isinstance(label,str) or not label.strip() or len(label)>128 or not valid_time(t) or type(end) not in (int,float) or not math.isfinite(end) or not t<=end<=t+10 or type(sim) not in (int,float) or not math.isfinite(sim) or not 0<=sim<=1.000001:raise ValueError('invalid hit')
        clean.append({'asset':label,'start_s':t,'end_s':end,'similarity':sim})
    if not all(valid_time(t) for t in attacks):raise ValueError('attack outside window')
    # Whitelist data; do not persist arbitrary strings, paths or PCM payloads.
    result={'start_sample':a,'finalized_through_sample':b,'sample_rate':sr,'reference_hits':clean,'unclassified_attacks_s':attacks,'search_truncated':bool(r.get('search_truncated',False)),'segment':_int(r.get('segment',0)),'boundary_context_missing':bool(r.get('boundary_context_missing',False))}
    raw=json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))
    if len(raw.encode())>MAX_REPORT:raise ValueError('report too large')
    return result,raw

class Ledger:
    def __init__(self,path,readonly=False):
        p=Path(path).resolve();self.readonly=readonly
        if p.exists() and p.stat().st_size>MAX_DB:raise ValueError('ledger too large')
        self.db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) if readonly else sqlite3.connect(p)
        self.db.execute('PRAGMA trusted_schema=OFF');self.db.execute('PRAGMA busy_timeout=2000')
        if readonly:self.db.execute('PRAGMA query_only=ON')
        else:
            self.db.execute('PRAGMA journal_mode=DELETE');self.db.execute(f'PRAGMA max_page_count={MAX_DB//self.db.execute("PRAGMA page_size").fetchone()[0]}')
            self.db.executescript('''CREATE TABLE IF NOT EXISTS windows(session TEXT NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL, sr INTEGER NOT NULL, report TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(session,start));
            CREATE TABLE IF NOT EXISTS events(session TEXT NOT NULL,start INTEGER NOT NULL,position REAL NOT NULL,kind TEXT NOT NULL,label TEXT NOT NULL,display TEXT,similarity REAL);
            CREATE INDEX IF NOT EXISTS events_lookup ON events(session,position,label);''')
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def append(self,session,report):
        if self.readonly:raise ValueError('read-only ledger')
        session=_sid(session);r,raw=_validate(report);a,b,sr=(r[k] for k in ('start_sample','finalized_through_sample','sample_rate'));digest=hashlib.sha256(raw.encode()).hexdigest()
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row=self.db.execute('SELECT digest FROM windows WHERE session=? AND start=?',(session,a)).fetchone()
            if row:
                if row[0]!=digest:raise ValueError('conflicting duplicate window')
                return False
            if self.db.execute('SELECT count(*) FROM windows').fetchone()[0]>=MAX_WINDOWS:raise ValueError('ledger window limit reached')
            last=self.db.execute('SELECT stop,sr FROM windows WHERE session=? ORDER BY start DESC LIMIT 1',(session,)).fetchone()
            if last and (a<last[0] or sr!=last[1]):raise ValueError('overlap, out-of-order window or sample-rate change')
            self.db.execute('INSERT INTO windows VALUES(?,?,?,?,?,?)',(session,a,b,sr,raw,digest))
            rows=[(session,a,h['start_s'],'reference_match',canonical(h['asset']),h['asset'],h['similarity']) for h in r['reference_hits']]
            rows.extend((session,a,t,'attack_candidate','',None,None) for t in r['unclassified_attacks_s'])
            self.db.executemany('INSERT INTO events VALUES(?,?,?,?,?,?,?)',rows)
        return True
    def search(self,session,start_s=0,end_s=None,label=None,limit=100):
        session=_sid(session);start_s=float(start_s);end_s=float(end_s) if end_s is not None else 2**53
        if not math.isfinite(start_s) or not math.isfinite(end_s) or not 0<=start_s<end_s or type(limit)is not int or not 1<=limit<=500:raise ValueError('invalid search range or limit')
        q='SELECT position,kind,display,similarity,start FROM events WHERE session=? AND position>=? AND position<?';args=[session,start_s,end_s]
        if label is not None:
            if not isinstance(label,str) or not label.strip() or len(label)>128:raise ValueError('invalid label')
            q+=' AND label=?';args.append(canonical(label))
        q+=' ORDER BY position,start,rowid LIMIT ?';args.append(limit+1)
        rows=self.db.execute(q,args).fetchall();spans=self.db.execute('SELECT start,stop,sr,report FROM windows WHERE session=? ORDER BY start',(session,));coverage=[];partial_windows=0;search_truncated_windows=0
        for a,b,sr,raw in spans:
            if b/sr>start_s and a/sr<end_s:
                flags=json.loads(raw);partial_windows+=bool(flags.get('boundary_context_missing'));search_truncated_windows+=bool(flags.get('search_truncated'))
            if coverage and a==coverage[-1][1]:coverage[-1][1]=b
            else:coverage.append([a,b,sr])
        clipped=[[max(start_s,a/sr),min(end_s,b/sr)] for a,b,sr in coverage if b/sr>start_s and a/sr<end_s]
        return {'session':session,'events':[dict(time_s=t,kind=k,label=l,similarity=s,window_start_sample=a) for t,k,l,s,a in rows[:limit]],'truncated':len(rows)>limit,'coverage_intervals_s':clipped[:500],'coverage_truncated':len(clipped)>500,'boundary_context_missing_windows':partial_windows,'search_truncated_windows':search_truncated_windows,'warning':'Stored acoustic candidates only. Gaps are unobserved, and no match is not proof of absence.'}

class GapAwareStream:
    """Caller provides absolute sample positions; never bridge missing audio."""
    def __init__(self,sr,channels,refs=None,block_s=1.):
        self.sr=sr;self.channels=channels;self.refs=refs;self.block_s=block_s;self.engine=StreamReview(sr,channels,refs,block_s);self.base=0;self.next=0;self.segment=0;self.closed=False
    def _map(self,reports,boundary=False):
        for r in reports:
            r['start_sample']+=self.base;r['finalized_through_sample']+=self.base;r['segment']=self.segment;r['boundary_context_missing']=boundary or r['start_sample']-self.base<self.engine.context
            for h in r['reference_hits']:
                h['start_sample']+=self.base;h['start_s']+=self.base/self.sr;h['end_s']+=self.base/self.sr
            r['unclassified_attacks_s']=[t+self.base/self.sr for t in r['unclassified_attacks_s']]
        return reports
    def feed(self,x,start_sample):
        if self.closed:raise ValueError('closed stream')
        start_sample=_int(start_sample);a=audio(x,self.sr)
        if a.shape[1]!=self.channels:raise ValueError('channel format changed')
        if start_sample<self.next:raise ValueError('overlapping or reordered PCM block')
        reports=[]
        if start_sample>self.next:
            reports=self._map(self.engine.finish(),True);self.segment+=1;self.base=start_sample;self.engine=StreamReview(self.sr,self.channels,self.refs,self.block_s)
        self.next=start_sample+len(a);return reports+self._map(self.engine.feed(a))
    def finish(self):
        if self.closed:return []
        self.closed=True;return self._map(self.engine.finish(),True)
