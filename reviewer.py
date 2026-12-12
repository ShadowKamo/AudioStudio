"""Signal-based review: measurable features, not semantic approval."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import soundfile as sf

def analyze(path):
    audio,sr=sf.read(path,always_2d=True,dtype="float32")
    if len(audio)==0 or not np.isfinite(audio).all():
        raise ValueError("Invalid or empty audio")
    peak=float(np.max(np.abs(audio)))
    frame=max(1,int(sr*.02))
    env=np.array([np.sqrt(np.mean(audio[i:i+frame]**2)) for i in range(0,len(audio),frame)])
    threshold=max(.0001,float(env.max())*.04)
    active=np.flatnonzero(env>threshold)
    trans=np.maximum(0,np.diff(env,prepend=0))
    events=[]
    for i in np.argsort(trans)[::-1]:
        if trans[i]<max(.0001,float(trans.max())*.2): break
        if all(abs(int(i)-j)>=5 for j in events): events.append(int(i))
        if len(events)>=20: break
    n=min(len(audio),max(256,int(sr*.05)))
    window=np.hanning(n)
    spec=np.zeros(n//2+1)
    for i in range(0,len(audio)-n+1,n):
        spec+=np.mean(abs(np.fft.rfft(audio[i:i+n]*window[:,None],axis=0))**2,axis=1)
    freq=np.fft.rfftfreq(n,1/sr)
    total=max(float(spec.sum()),1e-20)
    bands=[float(spec[(freq>=lo)&(freq<hi)].sum()/total) for lo,hi in zip([0,150,500,1500,4000,8000],[150,500,1500,4000,8000,sr/2+1])]
    duration=len(audio)/sr
    return {"file":str(path),"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "duration":duration,"rate":sr,"channels":audio.shape[1],"peak":peak,
        "near_full_scale_fraction":float(np.mean(abs(audio)>=.999)),
        "rms":float(np.sqrt(np.mean(audio**2))),"silence_fraction":float(np.mean(env<=threshold)),
        "suggested_trim_seconds":[max(0,float(active[0]*frame/sr)-.03),min(duration,float((active[-1]+1)*frame/sr)+.05)] if len(active) else None,
        "transient_candidates_seconds":[round(i*frame/sr,4) for i in sorted(events)],
        "spectral_centroid_hz":float(np.dot(freq,spec)/total),"band_energy_fractions":bands,
        "relative_envelope":np.interp(np.linspace(0,len(env)-1,32),np.arange(len(env)),env/max(float(env.max()),1e-10)).tolist(),
        "status":"review_required"}

def compare(a,b):
    band=float(np.mean(abs(np.array(a["band_energy_fractions"])-b["band_energy_fractions"])))
    env=float(np.mean(abs(np.array(a["relative_envelope"])-b["relative_envelope"])))
    duration=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
    return {"band_distance":band,"relative_envelope_distance":env,"duration_distance":duration,
            "heuristic_distance":.45*band+.35*env+.20*duration,
            "note":"Lower is closer by these features only; no semantic or realism judgment."}

def trim(source,destination,start,end):
    audio,sr=sf.read(source,always_2d=True,dtype="float32")
    if not 0<=start<end<=len(audio)/sr: raise ValueError("Invalid trim range")
    dest=Path(destination)
    if dest.resolve()==Path(source).resolve() or dest.exists(): raise ValueError("New destination required")
    cut=audio[round(start*sr):round(end*sr)].copy()
    n=min(len(cut)//2,round(.003*sr))
    if n:
        ramp=np.linspace(0,1,n)[:,None]
        cut[:n]*=ramp
        cut[-n:]*=ramp[::-1]
    sf.write(dest,cut,sr,subtype="FLOAT")
    return analyze(dest)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate",type=Path)
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    result=analyze(a.candidate)
    if a.reference: result["comparison"]=compare(result,analyze(a.reference))
    print(json.dumps(result,indent=2))
