"""Independently measured clock anchors. Reject discontinuities and extrapolation."""
import math
import numpy as np

def map_anchors(sample,sample_rate,anchors,max_drift_ppm=2000,max_residual_ms=5):
    if type(sample) not in (int,float) or not math.isfinite(sample) or sample<0 or type(sample_rate) not in (int,float) or not 8000<=sample_rate<=192000 or not 0<max_drift_ppm<=10000 or not 0<max_residual_ms<=100:raise ValueError('invalid clock parameters')
    if not isinstance(anchors,list) or not 2<=len(anchors)<=128:raise ValueError('2–128 independently measured anchors required')
    a=np.asarray([[v['sample'],v['timeline_s']] for v in anchors],float)
    if not np.isfinite(a).all() or np.any(a<0) or np.any(np.diff(a,axis=0)<=0):raise ValueError('anchors must increase strictly in both clocks')
    if not a[0,0]<=sample<=a[-1,0]:return {'status':'unknown','timeline_s':None,'reason':'outside measured anchor span'}
    x=(a[:,0]-a[0,0])/sample_rate;y=a[:,1]-a[0,1];slope=float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean()));offset=float(y.mean()-slope*x.mean());res=float(np.max(abs(y-(offset+slope*x)))*1000);ppm=(slope-1)*1e6
    local_ppm=(np.diff(y)/np.diff(x)-1)*1e6
    if abs(ppm)>max_drift_ppm or np.max(abs(local_ppm))>max_drift_ppm or res>max_residual_ms:return {'status':'unknown','timeline_s':None,'reason':'clock discontinuity or inconsistent anchors','drift_ppm':ppm,'max_residual_ms':res}
    return {'status':'interpolated','timeline_s':float(a[0,1]+offset+slope*(sample-a[0,0])/sample_rate),'drift_ppm':ppm,'max_residual_ms':res,'anchor_count':len(a),'warning':'Only valid inside an independently measured uninterrupted playback segment. Residual is not a guaranteed timing error bound.'}
