"""Conservative render extent and packet-PTS check; neither proves gap-free audio."""
import argparse,json,math,shutil
from deployment import Scope,MEDIA
from decision_v13 import file_hash
from nativeear_v5 import decode_media,_run


def assess_extent(video_start,video_duration,audio_start,audio_duration,decoded_duration,tolerance_s=.02):
    vals=(video_start,video_duration,audio_start,audio_duration,decoded_duration,tolerance_s)
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in vals):raise ValueError('finite stream extents required')
    if not 0<video_duration<=60 or not 0<audio_duration<=60 or not 0<decoded_duration<=60 or not 0<=tolerance_s<=.1:raise ValueError('invalid extent or tolerance')
    front=max(0.,audio_start-video_start)
    tail=max(0.,video_start+video_duration-audio_start-audio_duration)
    discrepancy=abs(decoded_duration-audio_duration)
    complete=front<=tolerance_s and tail<=tolerance_s and discrepancy<=tolerance_s
    return {'status':'extent_consistent' if complete else 'reanalyze','missing_head_s':front,'missing_tail_s':tail,'decode_duration_difference_s':discrepancy,'tolerance_s':tolerance_s,'stream_extent_only':True,'gap_free_verified':False,'timeline_alignment_verified':False,'warning':'Missing coverage is unknown, not silence. Matching stream extents alone do not prove continuous presentation timestamps or contact synchronization.'}

def assess_packet_pts(packets,audio_start,audio_duration,tolerance_s=.02):
    """Check packet timestamp adjacency, not decoded-sample or acoustic continuity."""
    if type(audio_start) not in (int,float) or not math.isfinite(audio_start) or type(audio_duration) not in (int,float) or not math.isfinite(audio_duration) or audio_duration<=0 or type(tolerance_s) not in (int,float) or not math.isfinite(tolerance_s) or tolerance_s<0:
        raise ValueError('finite packet coverage bounds required')
    if not isinstance(packets,(list,tuple)) or not packets:
        return {'status':'unknown','reason':'audio packet timestamps unavailable','packet_count':0,'gaps':[],'overlaps':[],'cumulative_deviation':None,'max_cumulative_offset_s':0.,'gap_free_verified':False}
    intervals=[]
    for row in packets:
        try:
            pts,duration=(row['pts_time'],row['duration_time']) if isinstance(row,dict) else row
            start=float(pts);length=float(duration)
        except (TypeError,ValueError,KeyError):
            return {'status':'unknown','reason':'packet PTS or duration missing/invalid','packet_count':len(packets),'gaps':[],'overlaps':[],'cumulative_deviation':None,'max_cumulative_offset_s':0.,'gap_free_verified':False}
        if not math.isfinite(start) or not math.isfinite(length) or length<=0:
            return {'status':'unknown','reason':'packet PTS or duration missing/invalid','packet_count':len(packets),'gaps':[],'overlaps':[],'cumulative_deviation':None,'max_cumulative_offset_s':0.,'gap_free_verified':False}
        intervals.append((start,start+length))
    gaps=[];overlaps=[];cumulative_offset=0.;max_cumulative_offset=0.;cumulative_deviation=None
    for index,(previous,current) in enumerate(zip(intervals,intervals[1:]),start=1):
        delta=current[0]-previous[1]
        if delta>tolerance_s:gaps.append({'start_s':previous[1],'end_s':current[0],'duration_s':delta})
        elif delta< -tolerance_s:overlaps.append({'previous_end_s':previous[1],'next_start_s':current[0],'duration_s':-delta})
        cumulative_offset+=delta
        max_cumulative_offset=max(max_cumulative_offset,abs(cumulative_offset))
        if cumulative_deviation is None and abs(cumulative_offset)>tolerance_s:
            cumulative_deviation={'packet_index':index,'offset_s':cumulative_offset,'reason':'accumulated_subtolerance_packet_offsets'}
    expected_end=audio_start+audio_duration
    head=max(0.,intervals[0][0]-audio_start)
    tail=max(0.,expected_end-intervals[-1][1])
    if head>tolerance_s:gaps.insert(0,{'start_s':audio_start,'end_s':intervals[0][0],'duration_s':head})
    if tail>tolerance_s:gaps.append({'start_s':intervals[-1][1],'end_s':expected_end,'duration_s':tail})
    extent_overrun=intervals[0][0]<audio_start-tolerance_s or intervals[-1][1]>expected_end+tolerance_s
    status='continuous_packet_timestamps' if not gaps and not overlaps and not extent_overrun and cumulative_deviation is None else 'discontinuous_packet_timestamps'
    return {'status':status,'packet_count':len(intervals),'head_offset_s':intervals[0][0]-audio_start,'tail_offset_s':expected_end-intervals[-1][1],'gaps':gaps,'overlaps':overlaps,'outside_stream_extent':extent_overrun,'cumulative_deviation':cumulative_deviation,'max_cumulative_offset_s':max_cumulative_offset,'gap_free_verified':False,'warning':'Packet timestamp continuity does not prove decoded sample continuity, audible continuity, or AV synchronization.'}

def _audio_packet_pts(path):
    raw=_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_packets','-show_entries','packet=pts_time,duration_time','-of','csv=p=0',str(path)],timeout=30)
    rows=[]
    for line in raw.decode('ascii','strict').splitlines():
        fields=line.strip().split(',')
        if len(fields)!=2:return []
        rows.append((fields[0],fields[1]))
    return rows


def inspect_render(scope,media,tolerance_s=.02):
    p=scope.path(media,MEDIA);before=file_hash(p)
    if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):raise ValueError('installed FFmpeg and ffprobe required')
    meta=json.loads(_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-show_entries','stream=codec_type,start_time,duration,sample_rate,channels','-of','json',str(p)],timeout=15))
    streams=meta.get('streams',[])
    vs=[s for s in streams if s.get('codec_type')=='video'];au=[s for s in streams if s.get('codec_type')=='audio']
    if len(vs)!=1 or len(au)!=1:raise ValueError('exactly one audio and one video stream required')
    try:v,a=vs[0],au[0]; ext=[float(v['start_time']),float(v['duration']),float(a['start_time']),float(a['duration'])]
    except (ValueError,TypeError,KeyError) as e:raise ValueError('explicit stream timestamps unavailable; do not infer coverage') from e
    if not all(math.isfinite(x) for x in ext) or not 0<ext[1]<=20 or not 0<ext[3]<=20:raise ValueError('inspect a finite render of at most 20 seconds')
    x,sr=decode_media(p,max_seconds=20)
    r=assess_extent(*ext,len(x)/sr,tolerance_s)
    packet_coverage=assess_packet_pts(_audio_packet_pts(p),ext[2],ext[3],tolerance_s)
    if packet_coverage['status']!='continuous_packet_timestamps' and r['status']=='extent_consistent':
        r['status']='reanalyze'
    r.update(video_start_s=ext[0],video_duration_s=ext[1],audio_start_s=ext[2],audio_duration_s=ext[3],decoded_duration_s=len(x)/sr,decoded_samples=len(x),sample_rate=sr,channels=x.shape[1],packet_pts_coverage=packet_coverage,sha256=before)
    if file_hash(p)!=before:raise ValueError('render changed during inspection')
    return r

def render_edit_gate(scope,media,tolerance_s=.02):
    """Render-specific gate for edit planning.  No container-only duration pass."""
    p=scope.path(media,MEDIA)
    if p.suffix.lower() not in {'.mp4','.mov','.mkv','.webm','.avi'}:
        return {'status':'coverage_not_applicable','gap_free_verified':False,
                'warning':'No rendered video timeline supplied; edit approval is not authorized by this gate.'}
    if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):
        return {'status':'reanalyze','reason':'FFmpeg/ffprobe unavailable; cannot verify rendered audio coverage',
                'gap_free_verified':False,'timeline_alignment_verified':False}
    r=inspect_render(scope,media,tolerance_s)
    if r['status']!='extent_consistent':
        r['edit_approval']='blocked_missing_or_unknown_render_coverage'
    else:
        r['edit_approval']='coverage_extent_only_not_independent_edit_authorization'
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');p.add_argument('media');p.add_argument('--tolerance-s',type=float,default=.02);a=p.parse_args();print(json.dumps(inspect_render(Scope(a.root),a.media,a.tolerance_s),allow_nan=False,indent=2))
if __name__=='__main__':main()
