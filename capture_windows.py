"""Explicit, bounded speaker-loopback review. Windows only, no recording by default.
Captures ALL audio on selected endpoint. No automatic MCP invocation, network or raw audio file output.
"""
import argparse, json, queue, sys, time, threading
import numpy as np
from nativeear_v5 import StreamReview, _assets

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture-system-audio',action='store_true',required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--assets');p.add_argument('--block',type=float,default=1.);p.add_argument('--device-index',type=int);a=p.parse_args()
    if sys.platform!='win32':p.error('Windows WASAPI only; use nativeear_v5.py stream for other PCM producers')
    if not 0<a.seconds<=3600:p.error('capture duration must be >0 and <=3600 seconds')
    import pyaudiowpatch as pa
    with pa.PyAudio() as api:
        dev=api.get_default_wasapi_loopback() if a.device_index is None else api.get_device_info_by_index(a.device_index)
        if not dev.get('isLoopbackDevice'):raise ValueError('selected device must be a WASAPI loopback endpoint')
        sr=int(dev['defaultSampleRate']);ch=int(dev['maxInputChannels']);review=StreamReview(sr,ch,_assets(a.assets,sr),a.block);q=queue.Queue(maxsize=64);fault=threading.Event();target=round(a.seconds*sr);received=0
        def callback(data,frame_count,time_info,status):
            if status or len(data)!=frame_count*2*ch:fault.set();return (None,pa.paAbort)
            try:q.put_nowait(data)
            except queue.Full:fault.set();return (None,pa.paAbort)
            return (None,pa.paContinue)
        print(f'Explicit capture: {dev["name"]}, {sr} Hz, {ch} channels. ALL endpoint audio may be analyzed. Sample time is not CapCut timeline time.',file=sys.stderr,flush=True)
        start=time.monotonic();deadline=start+a.seconds+10
        with api.open(format=pa.paInt16,channels=ch,rate=sr,input=True,input_device_index=int(dev['index']),frames_per_buffer=2048,stream_callback=callback) as stream:
            try:
                while received<target:
                    if time.monotonic()>deadline:raise TimeoutError('capture exceeded wall-clock deadline; incomplete result')
                    if fault.is_set():raise RuntimeError('capture discontinuity or queue overflow; aborting rather than inventing timestamps')
                    try:data=q.get(timeout=.25)
                    except queue.Empty:
                        if time.monotonic()>deadline:raise TimeoutError('capture incomplete; endpoint may not be playing audio')
                        if not stream.is_active():raise RuntimeError('capture stopped unexpectedly')
                        continue
                    x=np.frombuffer(data,dtype='<i2').reshape(-1,ch)[:target-received].astype(float)/32768.;received+=len(x)
                    for r in review.feed(x):print(json.dumps(r,allow_nan=False),flush=True)
                if fault.is_set():raise RuntimeError('capture discontinuity detected')
                for r in review.finish():print(json.dumps(r,allow_nan=False),flush=True)
            except KeyboardInterrupt:
                print('Capture interrupted; unfinished window discarded.',file=sys.stderr);return 130
        return 0
if __name__=='__main__':raise SystemExit(main())
