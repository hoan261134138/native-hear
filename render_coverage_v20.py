"""Conservative render extent check. A complete duration is not proof of gap-free capture."""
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
    r=assess_extent(*ext,len(x)/sr,tolerance_s);r.update(video_start_s=ext[0],video_duration_s=ext[1],audio_start_s=ext[2],audio_duration_s=ext[3],decoded_duration_s=len(x)/sr,decoded_samples=len(x),sample_rate=sr,channels=x.shape[1],sha256=before)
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
