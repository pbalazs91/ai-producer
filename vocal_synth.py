"""Offline syllable-to-note vocal synthesizer using eSpeak NG + WORLD.

This is a formant-vocoder singing baseline, not a neural singer or voice clone.
"""
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

def find_espeak(explicit=""):
    explicit=explicit.strip()
    if explicit:
        p=Path(explicit.strip('"')).expanduser()
        if p.is_file(): return str(p.resolve())
        found=shutil.which(explicit)
        if found: return found
        raise FileNotFoundError("Selected eSpeak NG executable does not exist.")
    found=shutil.which("espeak-ng") or shutil.which("espeak")
    if found: return found
    for root in (os.environ.get("ProgramFiles"),os.environ.get("ProgramFiles(x86)")):
        if root:
            for folder in ("eSpeak NG","eSpeak"):
                for name in ("espeak-ng.exe","espeak.exe"):
                    p=Path(root)/folder/name
                    if p.is_file(): return str(p)
    raise FileNotFoundError("Install eSpeak NG (Windows x64 MSI), or enter the path to espeak-ng.exe.")

def speech(text,voice,exe,folder):
    import librosa
    txt=folder/"syllable.txt"; wav=folder/"speech.wav"
    txt.write_text(text,encoding="utf-8")
    if wav.exists(): wav.unlink()
    p=subprocess.run([exe,"-b","1","-v",voice,"-s","145","-p","50","-f",str(txt),"-w",str(wav)],
        capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    if p.returncode or not wav.is_file():
        raise RuntimeError("eSpeak NG failed: "+p.stderr.decode("utf-8",errors="replace")[-2000:])
    y,sr=sf.read(wav,dtype="float64",always_2d=True)
    y=y.mean(axis=1)
    if sr!=24000: y=librosa.resample(y,orig_sr=sr,target_sr=24000)
    y,_=librosa.effects.trim(y,top_db=35)
    if len(y)<1200: y=np.pad(y,(0,1200-len(y)))
    return np.ascontiguousarray(y,dtype=np.float64)

WORLD_FIX_VERSION = "world-grid-v2"

def match_frequency_grid(sp, ap):
    """Align frequency grids over the same 0..Nyquist interval."""
    sp=np.asarray(sp,dtype=np.float64)
    ap=np.asarray(ap,dtype=np.float64)
    if sp.ndim!=2 or ap.ndim!=2 or sp.shape[0]!=ap.shape[0] or min(sp.shape[1],ap.shape[1])<2:
        raise ValueError(f"Invalid WORLD feature shapes: {sp.shape}, {ap.shape}")
    if sp.shape[1]!=ap.shape[1]:
        old=np.linspace(0.,1.,ap.shape[1])
        new=np.linspace(0.,1.,sp.shape[1])
        ap=np.stack([np.interp(new,old,row) for row in ap])
    return np.ascontiguousarray(sp),np.ascontiguousarray(np.clip(ap,0.,1.))

def analyse_syllable(y,sr=24000):
    import pyworld as pw
    f0,t=pw.dio(y,sr,f0_floor=65.,f0_ceil=600.,frame_period=5.)
    f0=pw.stonemask(y,f0,t,sr)
    if not np.any(f0>0):
        f0,t=pw.harvest(y,sr,f0_floor=65.,f0_ceil=600.,frame_period=5.)
    fft_size=pw.get_cheaptrick_fft_size(sr,65.)
    sp=pw.cheaptrick(y,f0,t,sr,f0_floor=65.,fft_size=fft_size)
    # CheapTrick uses f0_floor=65 Hz, which can select a larger FFT than
    # D4C's default. WORLD synthesis requires an identical frequency grid.
    fft_size=2*(sp.shape[1]-1)
    ap=pw.d4c(y,f0,t,sr,fft_size=fft_size)
    sp,ap=match_frequency_grid(sp,ap)
    if sp.shape!=ap.shape or sp.shape[0]!=len(f0):
        raise RuntimeError(f'WORLD analysis shape mismatch: f0={f0.shape}, spectrum={sp.shape}, aperiodicity={ap.shape}')
    return f0,sp,ap

def render_syllable(features,pitch,seconds,vibrato=0.,sr=24000):
    import pyworld as pw
    f0,sp,ap=features
    sp,ap=match_frequency_grid(sp,ap)
    if sp.shape[0]!=len(f0): raise ValueError('WORLD frame count mismatch')
    count=max(2,int(np.ceil(seconds*1000/5))+1)
    # Stretch vowels preferentially; retain consonants at close to original duration.
    voiced=np.flatnonzero(f0>0)
    source=np.linspace(0,len(f0)-1,count)
    if len(voiced)>2:
        first,last=int(voiced[0]),int(voiced[-1])
        prefix=min(first,int(count*.28)); suffix=min(len(f0)-1-last,int(count*.25))
        if count-prefix-suffix>=2:
            source=np.concatenate([
                np.linspace(0,first,prefix,endpoint=False),
                np.linspace(first,last,count-prefix-suffix,endpoint=(suffix==0)),
                np.linspace(last,len(f0)-1,suffix+1)[1:]])
    lo=np.floor(source).astype(int); hi=np.minimum(lo+1,len(f0)-1)
    w=(source-lo)[:,None]
    sp2=sp[lo]*(1-w)+sp[hi]*w
    ap2=np.clip(ap[lo]*(1-w)+ap[hi]*w,0,1)
    mask=f0[np.minimum(np.rint(source).astype(int),len(f0)-1)]>0
    target=440.*2**((float(pitch)-69)/12)
    time=np.arange(count)*.005
    cents=float(vibrato)*np.sin(2*np.pi*5.2*time)*np.clip((time-.12)/.15,0,1)
    f2=np.where(mask,target*2**(cents/1200),0.)
    sp2,ap2=match_frequency_grid(sp2,ap2)
    out=pw.synthesize(np.ascontiguousarray(f2,dtype=np.float64),sp2,ap2,sr,frame_period=5.)
    size=max(1,round(seconds*sr))
    out=np.pad(out[:size],(0,max(0,size-len(out))))
    fade=min(round(sr*.008),len(out)//2)
    if fade:
        ramp=np.linspace(0,1,fade)
        out[:fade]*=ramp; out[-fade:]*=ramp[::-1]
    return np.nan_to_num(out)

def synthesize(timings,duration,language="hu",voice_style="Neutral",executable="",vibrato=20.,progress=None):
    """Return mono vocals at 24 kHz with the same duration as the arrangement."""
    try: import pyworld
    except ImportError as exc:
        raise RuntimeError("Install pyworld: python -m pip install pyworld") from exc
    exe=find_espeak(executable)
    voice={"hu":"hu","en":"en"}.get(language,"hu")+{"Neutral":"","Male":"+m3","Female":"+f3"}.get(voice_style,"")
    sr=24000
    output=np.zeros(round(duration*sr),dtype=np.float64)
    cache={}
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        for i,row in enumerate(timings):
            token=str(row["syllable"]).strip()
            a=max(0,round(float(row["start"])*sr))
            b=min(len(output),round(float(row["end"])*sr))
            if token and b>a:
                if token not in cache:
                    cache[token]=analyse_syllable(speech(token,voice,exe,folder))
                rendered=render_syllable(cache[token],row["pitch"],(b-a)/sr,vibrato,sr)
                output[a:b]+=rendered[:b-a]
            if progress: progress((i+1)/len(timings))
    peak=float(np.max(np.abs(output))) if len(output) else 0.
    if peak<1e-8: raise RuntimeError("No audible vocals generated. Verify lyrics and voice selection.")
    return (output/peak*.85).astype(np.float32),sr
