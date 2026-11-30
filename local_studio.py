"""Local-only song library, audio finishing and nondestructive stem mixing."""
import io
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import soundfile as sf

def audio_read(wav):
    x,sr=sf.read(io.BytesIO(wav),dtype="float32",always_2d=True)
    if not len(x) or not np.isfinite(x).all(): raise ValueError("Invalid audio.")
    return x,sr

def audio_write(x,sr,fmt="WAV"):
    stream=io.BytesIO()
    sf.write(stream,x,sr,format=fmt,subtype="PCM_24" if fmt in ("WAV","FLAC") else None)
    return stream.getvalue()

def export_audio(wav,fmt):
    x,sr=audio_read(wav)
    if fmt=="MP3" and "MP3" not in sf.available_formats():
        raise ValueError("MP3 encoding is unavailable in this libsndfile build; use FLAC or WAV.")
    return audio_write(x,sr,fmt)

def master_audio(wav,compression=0.25,peak_db=-1.0):
    """Gentle linked-channel soft peak compression, then peak normalization."""
    x,sr=audio_read(wav)
    level=float(np.max(np.abs(x)))
    if level<1e-8: return wav
    y=x/level
    k=1+3*float(compression)
    if compression>0: y=np.tanh(k*y)/np.tanh(k)
    y*=10**(float(peak_db)/20)/max(float(np.max(np.abs(y))),1e-8)
    return audio_write(y,sr)

def mix_tracks(tracks):
    """Each track is (WAV, dB gain, offset seconds, enabled)."""
    import librosa
    active=[(audio_read(wav),float(db),float(offset)) for wav,db,offset,enabled in tracks if enabled]
    if not active: raise ValueError("Enable at least one track.")
    sr=active[0][0][1]
    converted=[]
    for (x,rate),db,offset in active:
        if rate!=sr: x=librosa.resample(x.T,orig_sr=rate,target_sr=sr).T
        if x.shape[1]==1: x=np.repeat(x,2,axis=1)
        elif x.shape[1]>2: raise ValueError("Only mono and stereo tracks are supported.")
        shift=round(offset*sr)
        if shift<0: x=x[-shift:]; shift=0
        if len(x): converted.append((x*10**(db/20),shift))
    if not converted: raise ValueError("No audio remains after offsets.")
    length=max(shift+len(x) for x,shift in converted)
    if length>sr*610: raise ValueError("Mix exceeds 610 seconds.")
    mix=np.zeros((length,2),dtype=np.float32)
    for x,shift in converted: mix[shift:shift+len(x)]+=x
    peak=float(np.max(np.abs(mix)))
    if peak>1: mix/=peak
    return audio_write(mix,sr)

def library_root():
    return Path(os.environ.get("MUSIC_LIBRARY_ROOT",str(Path.home()/"Music"/"AI Producer"))).expanduser()

def save_song(title,wav,metadata,stems=None):
    if not title.strip(): raise ValueError("Enter a title.")
    root=library_root(); root.mkdir(parents=True,exist_ok=True)
    folder=root/uuid.uuid4().hex; folder.mkdir()
    manifest={"title":title.strip(),"created":datetime.now(timezone.utc).isoformat(),
              "metadata":metadata,"stems":[]}
    (folder/"song.wav").write_bytes(wav)
    for track,data in (stems or {}).items():
        if re.fullmatch(r"[a-zA-Z0-9_-]+",track):
            (folder/(track+".wav")).write_bytes(data)
            manifest["stems"].append(track)
    (folder/"project.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return folder

def list_songs():
    root=library_root()
    if not root.exists(): return []
    entries=[]
    for path in root.glob("*/project.json"):
        try:
            manifest=json.loads(path.read_text(encoding="utf-8"))
            if (path.parent/"song.wav").is_file(): entries.append((path.parent,manifest))
        except (ValueError,OSError): continue
    return sorted(entries,key=lambda item:item[1].get("created",""),reverse=True)

def load_personas():
    path=library_root()/"personas.json"
    if not path.exists(): return {}
    return json.loads(path.read_text(encoding="utf-8"))

def save_persona(name,style):
    if not name.strip() or not style.strip(): raise ValueError("Enter both a name and a style.")
    root=library_root(); root.mkdir(parents=True,exist_ok=True)
    data=load_personas(); data[name.strip()]=style
    temp=root/"personas.tmp"
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(root/"personas.json")


def prepare_extension(wav,seconds,context_seconds=30.):
    """Pad recent source context and repaint only the continuation."""
    x,sr=audio_read(wav)
    count=int(round(float(seconds)*sr))
    context=x[-max(1,int(round(context_seconds*sr))):]
    if count<10*sr or len(context)+count>600*sr:
        raise ValueError("Invalid extension length.")
    padded=np.concatenate((context,np.zeros((count,x.shape[1]),np.float32)))
    return audio_write(padded,sr),len(context)/sr,len(padded)/sr

def finish_extension(original,generated,context_seconds,seconds):
    """Retain the original recording; append only the newly generated tail."""
    import librosa
    x,sr=audio_read(original)
    y,rate=audio_read(generated)
    if rate!=sr: y=librosa.resample(y.T,orig_sr=rate,target_sr=sr).T
    if y.shape[1]!=x.shape[1]:
        y=np.repeat(y.mean(axis=1,keepdims=True),x.shape[1],axis=1)
    start=round(context_seconds*sr)
    count=round(seconds*sr)
    tail=y[start:start+count].copy()
    if len(tail)<count-int(.25*sr) or np.max(np.abs(tail),initial=0)<1e-5:
        raise ValueError("Model did not produce the requested continuation.")
    fade=min(round(.03*sr),len(tail))
    if fade: tail[:fade]*=np.linspace(0,1,fade,dtype=np.float32)[:,None]
    return audio_write(np.concatenate((x,tail)),sr)
