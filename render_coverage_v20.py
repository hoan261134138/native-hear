"""Conservative packet and decoded-frame timing inspection; neither proves gap-free audio."""
import argparse,json,math,shutil
from fractions import Fraction
from deployment import Scope,MEDIA
from decision_v13 import file_hash
from nativeear_v5 import decode_media,iter_decode_media,_run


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

def _probe_records(metadata,key,record_type):
    records=metadata.get(key)
    if records is not None:return records
    combined=metadata.get('packets_and_frames',[])
    if not isinstance(combined,list):raise ValueError('ffprobe packet/frame metadata is malformed')
    if any(not isinstance(record,dict) for record in combined):
        raise ValueError('ffprobe packet/frame metadata is malformed')
    return [record for record in combined if record.get('type')==record_type]

def _audio_packet_records(path,metadata=None):
    if metadata is None:
        raw=_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_packets','-show_entries','packet=pts_time,duration_time,side_data_list','-of','json',str(path)],timeout=30)
        metadata=json.loads(raw)
    packets=_probe_records(metadata,'packets','packet')
    if not isinstance(packets,list):raise ValueError('ffprobe packet metadata is malformed')
    records=[];skip_samples=0;discard_padding=0;skip_records=0;unknown_skip_metadata=False
    for packet in packets:
        if not isinstance(packet,dict):raise ValueError('ffprobe packet metadata is malformed')
        records.append({'pts_time':packet.get('pts_time'),'duration_time':packet.get('duration_time')})
        side_data=packet.get('side_data_list',[])
        if not isinstance(side_data,list):raise ValueError('ffprobe packet side data is malformed')
        for item in side_data:
            if not isinstance(item,dict):raise ValueError('ffprobe packet side data is malformed')
            if item.get('side_data_type')!='Skip Samples':continue
            skip_records+=1
            values=(item.get('skip_samples'),item.get('discard_padding'))
            if any(value is None for value in values):
                unknown_skip_metadata=True
                continue
            try:skip_samples+=int(values[0]);discard_padding+=int(values[1])
            except (TypeError,ValueError) as exc:raise ValueError('ffprobe skip-sample metadata is invalid') from exc
            if min(int(values[0]),int(values[1]))<0:raise ValueError('ffprobe skip-sample metadata cannot be negative')
    if unknown_skip_metadata:
        delay={'status':'unknown','skip_records':skip_records,'reason':'skip-sample side data is incomplete','applied_to_decoded_samples':False}
    elif skip_records:
        delay={'status':'reported','skip_records':skip_records,'skip_samples':skip_samples,'discard_padding_samples':discard_padding,'applied_to_decoded_samples':False}
    else:
        delay={'status':'not_reported','skip_records':0,'applied_to_decoded_samples':False,'warning':'No skip-sample side data was reported; this does not establish zero codec delay.'}
    return records,delay

def _unknown_packet_coverage(reason,packet_count=0):
    return {'status':'unknown','reason':reason,'packet_count':packet_count,'gaps':[],'overlaps':[],'cumulative_deviation':None,'max_cumulative_offset_s':0.,'gap_free_verified':False}

def _decoded_frame_pts_mapping(path,decoded_samples,sample_rate,tolerance_s,metadata=None):
    if metadata is None:
        raw=_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_streams','-show_frames','-show_entries','stream=sample_rate,time_base:frame=best_effort_timestamp,nb_samples','-of','json',str(path)],timeout=30)
        metadata=json.loads(raw)
    streams=metadata.get('streams',[]);frames=_probe_records(metadata,'frames','frame')
    if not isinstance(streams,list) or len(streams)!=1 or not isinstance(frames,list):
        raise ValueError('ffprobe decoded-frame metadata is malformed')
    if not frames:return {'status':'unknown','reason':'decoded frame timestamps unavailable','frame_count':0,'decoded_sample_count':decoded_samples,'frame_sample_count':0,'segments':[],'gaps':[],'overlaps':[],'max_cumulative_offset_s':0.}
    try:
        frame_rate=int(streams[0]['sample_rate'])
        numerator,denominator=(int(value) for value in streams[0]['time_base'].split('/'))
        if frame_rate!=sample_rate or numerator<=0 or denominator<=0:raise ValueError
        time_base=Fraction(numerator,denominator)
        parsed=[(Fraction(int(frame['best_effort_timestamp']))*time_base,int(frame['nb_samples'])) for frame in frames]
    except (AttributeError,TypeError,ValueError,KeyError,ZeroDivisionError):
        return {'status':'unknown','reason':'decoded-frame timestamps, sample counts or time base unavailable','frame_count':len(frames),'decoded_sample_count':decoded_samples,'frame_sample_count':None,'segments':[],'gaps':[],'overlaps':[],'max_cumulative_offset_s':0.}
    if any(count<=0 for _,count in parsed):
        return {'status':'unknown','reason':'decoded-frame sample counts are invalid','frame_count':len(frames),'decoded_sample_count':decoded_samples,'frame_sample_count':None,'segments':[],'gaps':[],'overlaps':[],'max_cumulative_offset_s':0.}
    frame_sample_count=sum(count for _,count in parsed)
    if frame_sample_count!=decoded_samples:
        return {'status':'unknown','reason':'FFprobe frame sample total does not match decoded PCM output','frame_count':len(frames),'decoded_sample_count':decoded_samples,'frame_sample_count':frame_sample_count,'segments':[],'gaps':[],'overlaps':[],'max_cumulative_offset_s':0.}
    tolerance=Fraction(str(tolerance_s));sample_duration=Fraction(1,sample_rate)
    first_pts=parsed[0][0];sample_cursor=0;segments=[];gaps=[];overlaps=[]
    max_cumulative_offset=Fraction(0);cumulative_deviation=None;segment_start_pts=first_pts;segment_start_sample=0;segment_frames=0
    previous_end=None
    for frame_index,(pts,count) in enumerate(parsed):
        expected_pts=first_pts+sample_cursor*sample_duration
        offset=pts-expected_pts
        max_cumulative_offset=max(max_cumulative_offset,abs(offset))
        if cumulative_deviation is None and abs(offset)>tolerance:
            cumulative_deviation={'frame_index':frame_index,'offset_s':float(offset),'reason':'accumulated_decoded_frame_timestamp_offset'}
        delta=pts-previous_end if previous_end is not None else Fraction(0)
        if previous_end is not None and abs(delta)>tolerance:
            segments.append({'decoded_sample_start':segment_start_sample,'decoded_sample_end':sample_cursor,'pts_start_s':float(segment_start_pts),'pts_end_s':float(previous_end),'frame_count':segment_frames})
            row={'decoded_sample_boundary':sample_cursor,'previous_frame_end_s':float(previous_end),'next_frame_start_s':float(pts),'duration_s':float(abs(delta))}
            if delta>0:gaps.append(row)
            else:overlaps.append(row)
            segment_start_sample=sample_cursor;segment_start_pts=pts;segment_frames=0
        segment_frames+=1
        previous_end=pts+count*sample_duration
        sample_cursor+=count
    segments.append({'decoded_sample_start':segment_start_sample,'decoded_sample_end':sample_cursor,'pts_start_s':float(segment_start_pts),'pts_end_s':float(previous_end),'frame_count':segment_frames})
    status='mapped_by_decoded_frame_order' if not gaps and not overlaps and cumulative_deviation is None else 'mapped_with_timestamp_discontinuities'
    return {'status':status,'frame_count':len(parsed),'decoded_sample_count':decoded_samples,'frame_sample_count':frame_sample_count,'frame_time_base':f'{numerator}/{denominator}','segments':segments,'gaps':gaps,'overlaps':overlaps,'cumulative_deviation':cumulative_deviation,'max_cumulative_offset_s':float(max_cumulative_offset),'basis':'FFprobe decoded-frame order and sample counts; total frame samples exactly matched the separate PCM decoder output.'}

def inspect_audio_timing(scope,media,max_seconds=20,tolerance_s=.02):
    """Map decoded-frame order to PCM ranges only on exact aggregate sample-count agreement."""
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0<max_seconds<=60:
        raise ValueError('max_seconds must be finite and in (0,60]')
    if type(tolerance_s) not in (int,float) or not math.isfinite(tolerance_s) or not 0<=tolerance_s<=.1:
        raise ValueError('tolerance_s must be finite and in [0,.1]')
    p=scope.path(media,MEDIA);before=file_hash(p)
    if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):raise ValueError('installed FFmpeg and ffprobe required')
    metadata=json.loads(_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_streams','-show_packets','-show_frames','-show_entries','stream=start_time,duration,duration_ts,time_base,sample_rate,channels:packet=pts_time,duration_time,side_data_list:frame=best_effort_timestamp,nb_samples','-of','json',str(p)],timeout=30))
    streams=metadata.get('streams',[])
    if len(streams)!=1:raise ValueError('exactly one selected audio stream is required')
    stream=streams[0]
    try:
        sample_rate=int(stream['sample_rate']);channels=int(stream['channels'])
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('audio sample rate or channel count unavailable') from exc
    try:audio_start=float(stream['start_time'])
    except (TypeError,ValueError,KeyError):audio_start=None
    if audio_start is not None and not math.isfinite(audio_start):audio_start=None
    try:audio_duration=float(stream['duration'])
    except (TypeError,ValueError,KeyError):audio_duration=None
    if audio_duration is not None and (not math.isfinite(audio_duration) or audio_duration<=0):audio_duration=None
    if audio_duration is None and stream.get('duration_ts') is not None and stream.get('time_base'):
        try:
            numerator,denominator=(int(value) for value in stream['time_base'].split('/'))
            if numerator<=0 or denominator<=0:raise ValueError
            audio_duration=float(int(stream['duration_ts'])*numerator/denominator)
        except (AttributeError,TypeError,ValueError):audio_duration=None
    if audio_duration is not None and audio_duration>max_seconds:
        raise ValueError('audio exceeds duration limit; supply a shorter segment')
    decoded_samples=0;decoded_rate=None;decoded_channels=None
    for chunk in iter_decode_media(p,max_seconds=max_seconds):
        if chunk.start_sample!=decoded_samples:raise ValueError('decoded PCM sample indexes are discontinuous')
        if decoded_rate is None:decoded_rate=chunk.sample_rate;decoded_channels=chunk.samples.shape[1]
        if chunk.sample_rate!=decoded_rate or chunk.samples.shape[1]!=decoded_channels:
            raise ValueError('decoder changed sample rate or channel count mid-stream')
        decoded_samples=chunk.end_sample
    if decoded_rate is None:raise ValueError('media contains no decoded audio samples')
    if decoded_rate!=sample_rate or decoded_channels!=channels:
        raise ValueError('decoded sample rate or channel count conflicts with container metadata')
    packet_records,codec_delay=_audio_packet_records(p,metadata)
    frame_mapping=_decoded_frame_pts_mapping(p,decoded_samples,decoded_rate,tolerance_s,metadata)
    if audio_start is None or audio_duration is None:
        packet_coverage=_unknown_packet_coverage('audio stream PTS extents unavailable',len(packet_records))
    else:
        packet_coverage=assess_packet_pts(packet_records,audio_start,audio_duration,tolerance_s)
    if file_hash(p)!=before:raise ValueError('media changed during timing inspection')
    packet_status=packet_coverage['status']
    decoded_duration=decoded_samples/decoded_rate
    decoded_difference=decoded_duration-audio_duration if audio_duration is not None else None
    status=('discontinuous_packet_timestamps' if packet_status=='discontinuous_packet_timestamps'
            else 'decoded_duration_mismatch' if packet_status=='continuous_packet_timestamps' and decoded_difference is not None and abs(decoded_difference)>tolerance_s
            else 'packet_timing_consistent_not_decoded_continuity' if packet_status=='continuous_packet_timestamps'
            else 'unknown')
    return {
        'status':status,
        'packet_pts_coverage':packet_coverage,
        'decoded_sample_coverage':{
            'status':'observed_decoded_samples','start_sample':0,'end_sample':decoded_samples,
            'sample_rate':decoded_rate,'channels':decoded_channels,
            'decoded_duration_s':decoded_duration,'basis':'decoder_output_frames_only',
        },
        'decoded_vs_container_duration_s':decoded_difference,
        'container_stream':{
            'start_s':audio_start,'duration_s':audio_duration,
            'sample_rate':sample_rate,'channels':channels,
        },
        'codec_delay_metadata':codec_delay,
        'decoded_frame_pts_to_sample_mapping':frame_mapping,
        'source_packet_pts_to_sample_mapping':{
            'status':'unknown',
            'reason':'packet records are inspected separately from the sample-aligned decoded-frame timeline',
        },
        'gap_free_verified':False,
        'timeline_alignment_verified':False,
        'sha256':before,
        'warning':'Packet PTS and decoded sample indexes are separate observations. No packet-to-sample mapping, codec-delay correction, gap-free audio or timeline synchronization is claimed.',
    }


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
    packet_records,codec_delay=_audio_packet_records(p)
    packet_coverage=assess_packet_pts(packet_records,ext[2],ext[3],tolerance_s)
    if packet_coverage['status']!='continuous_packet_timestamps' and r['status']=='extent_consistent':
        r['status']='reanalyze'
    r.update(video_start_s=ext[0],video_duration_s=ext[1],audio_start_s=ext[2],audio_duration_s=ext[3],decoded_duration_s=len(x)/sr,decoded_samples=len(x),sample_rate=sr,channels=x.shape[1],packet_pts_coverage=packet_coverage,codec_delay_metadata=codec_delay,sha256=before)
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
