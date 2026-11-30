"""Direct local ONNX DiffSinger acoustic + vocoder rendering.
Uses explicit phoneme durations/F0 from DS projects; no learned variance predictor.
Only load trusted model files. No downloads or network inference.
"""
from pathlib import Path
import json
import os
import numpy as np
import yaml

DEFAULTS={"sample_rate":44100,"hop_size":512,"win_size":2048,"fft_size":2048,"num_mel_bins":128,"mel_fmin":40,"mel_fmax":16000,"mel_scale":"slaney","mel_base":"10"}
VARIANCES=("energy","breathiness","voicing","tension")

def yaml_config(p):
    data=yaml.safe_load(Path(p).read_text(encoding="utf-8-sig"))
    if not isinstance(data,dict): raise ValueError(f"Invalid YAML: {p}")
    return data

def configs(folder):
    folder=Path(folder).expanduser()
    if not folder.is_dir(): return []
    return sorted(str(p) for p in folder.rglob("dsconfig.yaml") if p.is_file())

def scan_voicebanks(root):
    root=Path(root).expanduser()
    found=[]
    for p in configs(root):
        try:
            if yaml_config(p).get("acoustic"): found.append(p)
        except (ValueError,OSError,yaml.YAMLError): continue
    return found

def resolve_asset(base, value):
    if not value: raise ValueError("Missing asset path in model config.")
    p=(Path(base)/str(value)).resolve()
    if not p.is_relative_to(Path(base).resolve()): raise ValueError("Asset must be inside its model directory.")
    if not p.is_file(): raise FileNotFoundError(str(p))
    return p

def token_map(config_path):
    p=Path(config_path); cfg=yaml_config(p)
    file=resolve_asset(p.parent,cfg.get("phonemes","phonemes.txt"))
    if file.suffix.lower()==".json": result=json.loads(file.read_text(encoding="utf-8-sig"))
    else: result={line:i for i,line in enumerate(file.read_text(encoding="utf-8-sig").splitlines())}
    if not isinstance(result,dict): raise ValueError("Expected phoneme-to-token dictionary.")
    return {str(k):int(v) for k,v in result.items()}

def dictionary_for_bank(config_path,language):
    from neural_vocal import normalized
    base=Path(config_path).parent
    result={}
    for file in [base/"dictionary.txt",base/f"dictionary-{language}.txt"]:
        if file.is_file():
            for line in file.read_text(encoding="utf-8-sig").splitlines():
                p=line.split("\t",1)
                if len(p)==2 and p[1].strip(): result[normalized(p[0])]=p[1].strip()
    return result

def find_vocoder(config_path,roots):
    p=Path(config_path); cfg=yaml_config(p)
    bundled=p.parent/"dsvocoder"/"vocoder.yaml"
    if bundled.is_file(): return str(bundled)
    expected=cfg.get("vocoder")
    if expected:
        for root in roots:
            root=Path(root).expanduser()
            if root.is_dir():
                for v in root.rglob("vocoder.yaml"):
                    if v.parent.name==expected: return str(v)
    return ""

def verify_vocoder(ac,vc):
    a={**DEFAULTS,**ac}; v={**DEFAULTS,**vc}
    for key in ("sample_rate","hop_size","win_size","fft_size","num_mel_bins","mel_fmin","mel_fmax","mel_scale"):
        if a[key]!=v[key]: raise ValueError(f"Incompatible vocoder: {key}: acoustic={a[key]}, vocoder={v[key]}")
    a["mel_base"],v["mel_base"]=str(a["mel_base"]),str(v["mel_base"])
    if a["mel_base"] not in ("10","e") or v["mel_base"] not in ("10","e"):
        raise ValueError("Unsupported mel_base.")
    return a,v

def phrase_inputs(phrase,tokens,sr,hop,vibrato=0.):
    ph=phrase["ph_seq"].split()
    dur=np.array(phrase["ph_dur"].split(),dtype=float)
    if len(ph)!=len(dur) or not np.isfinite(dur).all() or np.any(dur<=0): raise ValueError("Invalid DS durations.")
    missing=set(ph)-set(tokens)
    if missing: raise ValueError("Unsupported phonemes: "+", ".join(sorted(missing)))
    frames=np.maximum(1,np.diff(np.r_[0,np.rint(np.cumsum(dur)*sr/hop).astype(int)]))
    n=int(frames.sum())
    if n*hop/sr>90: raise ValueError("Phrase longer than 90 seconds; split lyrics into shorter lines.")
    raw=np.array(phrase["f0_seq"].split(),dtype=float)
    if not len(raw) or not np.isfinite(raw).all(): raise ValueError("Invalid pitch curve.")
    t=np.arange(n)*hop/sr
    idx=np.minimum(np.rint(t/float(phrase["f0_timestep"])).astype(int),len(raw)-1)
    f0=raw[idx]*2**((float(vibrato)*np.sin(2*np.pi*5.2*t))/1200)
    return {"tokens":np.array([[tokens[x] for x in ph]],dtype=np.int64),"durations":frames[None,:].astype(np.int64),"f0":f0[None,:].astype(np.float32)},ph

def providers_for(ort,provider):
    available=ort.get_available_providers()
    if provider not in available: raise RuntimeError(f"{provider} is unavailable. Installed providers: {available}")
    return [provider,"CPUExecutionProvider"] if provider!="CPUExecutionProvider" else [provider]

def render_onnx(config_path,vocoder_path,project,provider="CPUExecutionProvider",speaker="",steps=20,gender=0.,vibrato=0.,variances=None,progress=None):
    import onnxruntime as ort
    a_path=Path(config_path); v_path=Path(vocoder_path)
    a,v=verify_vocoder(yaml_config(a_path),yaml_config(v_path))
    sr,hop=int(a["sample_rate"]),int(a["hop_size"])
    if not 8000<=sr<=192000 or not 1<=hop<=8192 or not 1<=int(a["num_mel_bins"])<=512: raise ValueError("Invalid model audio configuration.")
    tok=token_map(a_path)
    providers=providers_for(ort,provider)
    acoustic=ort.InferenceSession(str(resolve_asset(a_path.parent,a.get("acoustic"))),providers=providers)
    vocoder=ort.InferenceSession(str(resolve_asset(v_path.parent,v.get("model"))),providers=providers)
    names={x.name for x in acoustic.get_inputs()}
    required=set(VARIANCES)&names
    variances=variances or {}
    if required-set(variances): raise ValueError("This voicebank requires manually supplied variance values or OpenUtau predictor: "+", ".join(sorted(required-set(variances))))
    unsupported=names-{"tokens","durations","f0","steps","speedup","depth","languages","spk_embed","gender","velocity",*VARIANCES}
    if unsupported: raise ValueError("Unsupported acoustic inputs: "+", ".join(sorted(unsupported)))
    if not {"tokens","durations","f0"}<=names: raise ValueError("Unsupported acoustic model signature.")
    if {x.name for x in vocoder.get_inputs()}!={"mel","f0"}: raise ValueError("Unsupported vocoder signature (expected mel, f0).")
    langs={}
    if "languages" in names: langs=json.loads(resolve_asset(a_path.parent,a.get("languages")).read_text(encoding="utf-8-sig"))
    emb=None
    if "spk_embed" in names:
        if speaker not in (a.get("speakers") or []): raise ValueError("Select a valid voicebank speaker.")
        emb=np.fromfile(resolve_asset(a_path.parent,speaker+".emb"),dtype="<f4")
        if emb.size!=int(a.get("hidden_size",256)) or not np.isfinite(emb).all(): raise ValueError("Invalid speaker embedding.")
    chunks=[]
    for i,phrase in enumerate(project):
        inp,phones=phrase_inputs(phrase,tok,sr,hop,vibrato)
        n=inp["f0"].shape[1]
        if "languages" in names:
            inp["languages"]=np.array([[langs.get(p.split("/",1)[0],0) if "/" in p else 0 for p in phones]],dtype=np.int64)
        if emb is not None: inp["spk_embed"]=np.broadcast_to(emb[None,None,:],(1,n,len(emb))).copy()
        if "gender" in names: inp["gender"]=np.full((1,n),float(gender),dtype=np.float32)
        if "velocity" in names: inp["velocity"]=np.ones((1,n),dtype=np.float32)
        for k in required: inp[k]=np.full((1,n),float(variances[k]),dtype=np.float32)
        steps=max(1,int(steps))
        if "steps" in names:
            inp["steps"]=np.array([steps],dtype=np.int64)
            if "depth" in names:
                depth=float(a.get("max_depth",1.))
                if not 0<depth<=1: raise ValueError("Invalid continuous max_depth.")
                inp["depth"]=np.array([depth],dtype=np.float32)
        elif "speedup" in names:
            depth=int(a.get("max_depth",1000)) if "depth" in names else 1000
            if not 1<=depth<=1000: raise ValueError("Invalid discrete max_depth.")
            speedup=max(1,depth//steps)
            while depth%speedup: speedup-=1
            inp["speedup"]=np.array([speedup],dtype=np.int64)
            if "depth" in names: inp["depth"]=np.array([depth],dtype=np.int64)
        if names!=set(inp): raise ValueError(f"Unexpected model inputs: missing={names-set(inp)}, extra={set(inp)-names}")
        mel=acoustic.run(None,inp)[0].astype(np.float32)
        if mel.shape!=(1,n,int(a["num_mel_bins"])): raise ValueError(f"Unexpected mel shape: {mel.shape}")
        if a["mel_base"]!=v["mel_base"]: mel*=np.log(10) if a["mel_base"]=="10" else 1/np.log(10)
        audio=np.asarray(vocoder.run(None,{"mel":mel,"f0":inp["f0"]})[0],dtype=np.float32).reshape(-1)
        if not len(audio) or not np.isfinite(audio).all(): raise RuntimeError("Invalid vocoder output.")
        audio=audio[:n*hop]
        fade=min(round(sr*.005),len(audio)//2)
        if fade:
            ramp=np.linspace(0,1,fade,dtype=np.float32); audio[:fade]*=ramp; audio[-fade:]*=ramp[::-1]
        chunks.append((max(0,round(float(phrase.get("offset",0))*sr)),audio))
        if progress: progress((i+1)/len(project))
    if not chunks: raise ValueError("Empty project.")
    y=np.zeros(max(o+len(x) for o,x in chunks),dtype=np.float32)
    for o,x in chunks: y[o:o+len(x)]+=x
    if np.max(np.abs(y))<1e-7: raise RuntimeError("Vocoder produced silence.")
    return y,sr
