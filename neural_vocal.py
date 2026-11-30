"""Adapters for native DiffSinger inference and the OpenUtau desktop workflow."""
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parent
def find_engine(name):
    for base in (ROOT.parent.parent, ROOT.parent, Path("D:/music_maker_studio"), Path.home()):
        p=base/name
        if p.is_dir(): return str(p.resolve())
    return str(Path("D:/music_maker_studio")/name)

def python_for(folder):
    folder=Path(folder).expanduser().resolve()
    for name in (".venv","venv"):
        p=folder/name/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        if p.is_file(): return p
    raise FileNotFoundError("DiffSinger Python environment not found. Run setup-engines.ps1 or select the correct engine folder.")

def model_names(folder):
    root=Path(folder).expanduser()/"checkpoints"
    if not root.is_dir(): return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p/"config.yaml").is_file() and any(p.glob("*.ckpt")))

def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFC",str(text)).casefold() if c.isalpha() or c=="'")

def dictionary_mapping(folder,experiment,lang=""):
    base=Path(folder)/"checkpoints"/experiment
    paths=[base/f"dictionary-{lang}.txt",base/"dictionary.txt"] if lang else [base/"dictionary.txt"]
    for p in paths:
        if p.is_file():
            result={}
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                parts=line.split("\t",1)
                if len(parts)==2 and parts[1].strip(): result[normalized(parts[0])]=parts[1].strip()
            return result
    return {}

# Conservative Hungarian orthography-to-IPA conversion. The output is only
# accepted when all phones exist in the chosen acoustic model. Word-context
# assimilation, foreign words, and model-specific alphabets may need edits.
HU_IPA={
    "a":("ɒ",),"á":("aː","a:","a"),"e":("ɛ",),"é":("eː","e:","e"),
    "i":("i",),"í":("iː","i:"),"o":("o",),"ó":("oː","o:"),
    "ö":("ø",),"ő":("øː","ø:"),"u":("u",),"ú":("uː","u:"),
    "ü":("y",),"ű":("yː","y:"),"cs":("t͡ʃ","tʃ"),"dz":("d͡z","dz"),
    "dzs":("d͡ʒ","dʒ"),"gy":("ɟ",),"ly":("j",),"ny":("ɲ",),
    "sz":("s",),"ty":("c",),"zs":("ʒ",),"s":("ʃ",),
    **{c:(c,) for c in "bdfghjklmnprtvz"}
}
def hungarian_phones(text,inventory,namespace="hu"):
    word=normalized(text)
    units=re.findall(r"dzs|cs|dz|gy|ly|ny|sz|ty|zs|.",word)
    result=[]
    for unit in units:
        options=HU_IPA.get(unit,())
        match=next((p for symbol in options for p in (f"{namespace}/{symbol}",symbol) if p in inventory),None)
        if match is None: return ""
        result.append(match)
    return " ".join(result)

# Explicitly approximate cross-lingual mapping, opt-in. Prefer exact IPA
# matches in any available namespace before trying close substitutes.
HU_APPROX={"a":("ɑ","ɔ","a"),"á":("a","ɑ"),"e":("e","æ"),"é":("e",),
           "í":("i",),"ó":("o",),"ő":("ø","œ","o"),"ö":("œ","o"),
           "ú":("u",),"ű":("y","u"),"ü":("u",),"ny":("nj","nʲ","n"),
           "gy":("dʲ","ɟ","dʒ","d"),"ty":("tʲ","tʃ","t"),"zs":("zh","z"),
           "cs":("ch","tʃ"),"sz":("s",),"s":("sh","ʃ"),"dzs":("dʒ","j"),
           "dz":("z",),"r":("ɾ","ɹ"),"h":("x",),"v":("ʋ",)}
def crosslingual_phones(text,inventory,namespace="hu"):
    units=re.findall(r"dzs|cs|dz|gy|ly|ny|sz|ty|zs|.",normalized(text))
    by_symbol={}
    for token in sorted(inventory):
        by_symbol.setdefault(token.rsplit("/",1)[-1],[]).append(token)
    output=[]
    for unit in units:
        options=HU_IPA.get(unit,())+HU_APPROX.get(unit,())
        match=None
        for symbol in options:
            candidates=by_symbol.get(symbol,[])
            if candidates:
                match=next((x for x in (f"{namespace}/{symbol}",symbol) if x in candidates),candidates[0])
                break
        if match is None: return ""
        output.append(match)
    return " ".join(output)

def syllable_mapping(timings,dictionary,inventory=None,language="",crosslingual=False):
    tokens=list(dict.fromkeys(str(r["syllable"]) for r in timings))
    rows=[]
    for t in tokens:
        ph=dictionary.get(normalized(t),"")
        if inventory is not None:
            # Dictionary entries may be unprefixed in a multilingual bank.
            if ph:
                resolved=[p if p in inventory else f"{language}/{p}" for p in ph.split()]
                ph=" ".join(resolved) if all(p in inventory for p in resolved) else ""
            if not ph and language.lower() in ("hu","hun","hu-hu","hu_hu","hungarian"):
                ph=hungarian_phones(t,inventory,language)
                if not ph and crosslingual: ph=crosslingual_phones(t,inventory,language)
        rows.append({"syllable":t,"phonemes":ph})
    return rows

def ds_project(timings,mapping,lang="",frame_step=.01):
    """Build phrase-level DS with explicit phoneme durations and F0.
    The voicebank's own phoneme inventory is mandatory; no guessed IPA."""
    import pretty_midi
    lookup={str(r["syllable"]):str(r["phonemes"]).strip() for r in mapping}
    missing=[t for t in dict.fromkeys(str(r["syllable"]) for r in timings) if not lookup.get(t) or lookup[t].lower()=="nan"]
    if missing: raise ValueError("Missing model-compatible phonemes: "+", ".join(missing[:30]))
    groups={}
    for r in timings: groups.setdefault(int(r["line"]),[]).append(r)
    result=[]
    for group in groups.values():
        group=sorted(group,key=lambda x:float(x["start"]))
        start=float(group[0]["start"])
        cursor=start
        phones=[]; durations=[]; notes=[]; nd=[]; nums=[]; text=[]; pitch_segments=[]
        def add(ph,dur,note,pitch):
            if dur<=0: return
            phones.extend(ph)
            weights=np.ones(len(ph),dtype=float)
            if len(ph)>1:
                # Broad heuristic: extend the first vowel-like token, otherwise equal lengths.
                vowels=[i for i,p in enumerate(ph) if p.split("/")[-1][:1].lower() in "aeiouáéíóöőúüűəɐɛɪʊɔɑɒæ"]
                if vowels: weights[vowels[0]]=max(2,len(ph)*2)
            weights=weights/weights.sum()*dur
            durations.extend(weights.tolist())
            nums.append(len(ph)); notes.append(note); nd.append(dur)
            pitch_segments.append((dur,pitch))
        for r in group:
            a,b=float(r["start"]),float(r["end"])
            if a<cursor-.002 or b<=a: raise ValueError("Overlapping or invalid vocal note timing.")
            if a>cursor: add(["SP"],a-cursor,"rest",0.)
            a=max(a,cursor)
            if b<=a: continue
            p=int(r["pitch"])
            add(lookup[str(r["syllable"])].split(),b-a,pretty_midi.midi_to_note_name(p),440*2**((p-69)/12))
            text.append(str(r["syllable"]))
            cursor=b
        t=np.arange(max(1,int(np.ceil((cursor-start)/frame_step))))*frame_step
        edges=np.cumsum([d for d,p in pitch_segments])
        pitches=np.array([p for d,p in pitch_segments])
        curve=pitches[np.minimum(np.searchsorted(edges,t,side="right"),len(pitches)-1)]
        fmt=lambda seq:" ".join(f"{x:.6f}" for x in seq)
        item={"offset":start,"text":" ".join(text),"ph_seq":" ".join(phones),
              "ph_dur":fmt(durations),"ph_num":" ".join(map(str,nums)),
              "note_seq":" ".join(notes),"note_dur":fmt(nd),"note_slur":" ".join("0" for _ in notes),
              "f0_seq":fmt(curve),"f0_timestep":frame_step}
        if lang.strip(): item["lang"]=lang.strip()
        result.append(item)
    return result

def project_bytes(project):
    return json.dumps(project,ensure_ascii=False,indent=2).encode("utf-8")

def run_cli(cmd,cwd):
    p=subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     text=True,encoding="utf-8",errors="replace",timeout=3600,
                     env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1"))
    if p.returncode: raise RuntimeError("DiffSinger inference failed:\n"+p.stdout[-9000:])
    return p.stdout

def render_diffsinger(folder,project,acoustic,variance="",speaker="",lang="",steps=20,gender=0.):
    folder=Path(folder).expanduser().resolve()
    py=python_for(folder)
    cli=folder/"scripts"/"infer.py"
    if not cli.is_file(): raise FileNotFoundError("DiffSinger scripts/infer.py not found.")
    names=model_names(folder)
    if acoustic not in names or (variance and variance not in names):
        raise ValueError("Choose installed checkpoints containing config.yaml and .ckpt files.")
    common=[]
    if speaker.strip(): common+=["--spk",speaker.strip()]
    if lang.strip(): common+=["--lang",lang.strip()]
    with tempfile.TemporaryDirectory() as d:
        out=Path(d); inp=out/"input.ds"; inp.write_bytes(project_bytes(project))
        logs=[]
        if variance:
            logs.append(run_cli([py,cli,"variance",inp,"--exp",variance,"--out",out,"--title","variance",*common],folder))
            inp=out/"variance.ds"
            if not inp.is_file(): raise RuntimeError("Variance model did not generate variance.ds.")
        logs.append(run_cli([py,cli,"acoustic",inp,"--exp",acoustic,"--out",out,"--title","vocal","--steps",str(int(steps)),"--gender",str(float(gender)),*common],folder))
        wav=out/"vocal.wav"
        if not wav.is_file(): raise RuntimeError("DiffSinger did not generate vocal.wav.")
        y,sr=sf.read(wav,dtype="float32",always_2d=True)
        return y.mean(axis=1),sr,"\n".join(logs)

def openutau_executable(value):
    p=Path(value.strip().strip('"')).expanduser()
    if p.is_dir():
        candidates=list(p.rglob("OpenUtau.exe"))
        if candidates: p=candidates[0]
    if not p.is_file() or p.suffix.lower()!=".exe": raise FileNotFoundError("Select the installed OpenUtau.exe or its folder.")
    return p.resolve()

def launch_openutau(value,ust,backing):
    exe=openutau_executable(value)
    folder=ROOT/"exports"/("openutau-"+__import__("uuid").uuid4().hex[:8])
    folder.mkdir(parents=True)
    (folder/"vocal.ust").write_bytes(ust)
    (folder/"backing.wav").write_bytes(backing)
    subprocess.Popen([str(exe),str(folder/"vocal.ust")],cwd=exe.parent)
    return folder

def mix_vocal(backing_bytes,vocal,sr,gain,offset=0.):
    import librosa
    from producer import wav_bytes
    backing,bsr=sf.read(io.BytesIO(backing_bytes),dtype="float32",always_2d=True)
    v=librosa.resample(np.asarray(vocal,dtype=np.float32),orig_sr=sr,target_sr=bsr)
    shift=round(offset*bsr)
    if shift<0: v=v[-shift:]; shift=0
    aligned=np.zeros(len(backing),dtype=np.float32)
    n=min(len(v),max(0,len(aligned)-shift))
    if n: aligned[shift:shift+n]=v[:n]
    mix=backing*.65+aligned[:,None]*float(gain)
    return wav_bytes(aligned,bsr),wav_bytes(np.clip(mix.T,-1,1),bsr)
