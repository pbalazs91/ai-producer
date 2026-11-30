"""Local arrangement, lyric timing, guide melody and guitar tablature."""
from pathlib import Path
import math
import re
import io
import csv
import json
import numpy as np
import librosa
import pretty_midi
import soundfile as sf

LYRIC_PIPELINE_VERSION = "hu-lyrics-v3"
VOWELS = "aáeéiíoóöőuúüű"
TUNING = [64,59,55,50,45,40]  # high E to low E

def syllables(word, language="hu"):
    # Middle-dot boundaries allow explicit overrides for singing and compounds.
    import unicodedata
    word=unicodedata.normalize("NFC",word)
    if "·" in word:
        return [s for s in word.split("·") if s]
    if language=="hu":
        # Hungarian multigraphs are single consonants. Doubled multigraphs
        # are written in full at syllable boundaries (asszony -> asz-szony).
        hyph=_hungarian_hyphenator()
        parts=hyph.inserted(word,hyphen="·").split("·")
        vowel_count=lambda s:sum(c.casefold() in VOWELS for c in s)
        if all(vowel_count(p)==1 for p in parts) and len(parts)==vowel_count(word):
            return parts
        # Dictionary hyphenation may omit legal boundaries at word edges.
        # Fall back to the Hungarian one-consonant onset rule.
        pattern=r"ddzs|ccs|ddz|ggy|lly|nny|ssz|tty|zzs|dzs|cs|dz|gy|ly|ny|sz|ty|zs|."
        units=[]
        for m in re.finditer(pattern,word,flags=re.IGNORECASE):
            u=m.group()
            if u.lower() in {"ddzs","ccs","ddz","ggy","lly","nny","ssz","tty","zzs"}:
                units.extend([u[0]+u[2:],u[1:]])
            else: units.append(u)
        nuclei=[i for i,u in enumerate(units) if u.lower() in VOWELS]
        if len(nuclei)<2: return [word]
        cuts=[b-1 if b>a+1 else b for a,b in zip(nuclei,nuclei[1:])]
        return ["".join(units[a:b]) for a,b in zip([0]+cuts,cuts+[len(units)])]
    nuclei=list(re.finditer(r"[aeiouy]+",word.lower()))
    if len(nuclei)>1 and word.lower().endswith("e"): nuclei=nuclei[:-1]
    if len(nuclei)<2: return [word]
    cuts=[b.start()-min(1,b.start()-a.end()) for a,b in zip(nuclei,nuclei[1:])]
    return [word[a:b] for a,b in zip([0]+cuts,cuts+[len(word)])]

from functools import lru_cache
@lru_cache(maxsize=1)
def _hungarian_hyphenator():
    import pyphen
    return pyphen.Pyphen(lang="hu_HU",left=1,right=1)

def lyric_lines(text, language):
    # Punctuation is not a sung note. Preserve original lyrics separately.
    lines=[]
    for line in text.splitlines():
        # Square-bracketed performance directions are metadata, not lyrics.
        line=re.sub(r"\[[^\]\n]*\]", " ", line)
        words=re.findall(r"[^\\W_]+(?:[·'][^\\W_]+)*",line,flags=re.UNICODE)
        tokens=[s for w in words for s in syllables(w,language)]
        if tokens: lines.append(tokens)
    return lines

def analyse(y,sr):
    mono = librosa.to_mono(y)
    tempo, beats = librosa.beat.beat_track(y=mono,sr=sr,trim=False)
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    if not np.isfinite(bpm) or bpm<25: bpm=120.
    times = librosa.frames_to_time(beats,sr=sr)
    dur = len(mono)/sr
    times = times[(times>=0)&(times<dur)]
    if len(times)<2: times=np.arange(0,dur,60/bpm)
    chroma = librosa.feature.chroma_stft(y=mono,sr=sr)
    return bpm,times,chroma

def default_sections(duration, beats, bars=8):
    bounds=[0.]
    for t in beats[bars*4::bars*4]:
        if t-bounds[-1]>0.5 and duration-t>0.5: bounds.append(float(t))
    bounds.append(duration)
    return [{"start":round(a,3),"end":round(b,3),"repeats":1}
            for a,b in zip(bounds,bounds[1:])]

def arrange(y,sr,sections,rate=1.0,extra_repeats=0,repeat_index=0):
    duration=y.shape[-1]/sr
    if not 0.5<=rate<=2: raise ValueError("Tempo ratio must be 0.5–2.")
    parts=[]; mapping=[]; offset=0.
    if len(sections)>100: raise ValueError("Too many sections.")
    total=0.
    for i,sec in enumerate(sections):
        a,b=float(sec["start"]),float(sec["end"])
        rep=int(sec["repeats"])+(extra_repeats if i==repeat_index else 0)
        if not 0<=a<b<=duration+0.002 or not 1<=rep<=32 or b-a<0.05:
            raise ValueError("Invalid section range or repeats.")
        total+=(b-a)*rep/rate
        if total>1800: raise ValueError("Arrangement exceeds 30 minutes.")
        part=y[...,round(a*sr):min(round(b*sr),y.shape[-1])]
        if abs(rate-1)>1e-5: part=librosa.effects.time_stretch(part,rate=rate)
        # 5 ms fades at cut boundaries to suppress clicks.
        part=part.copy()
        fade=min(round(sr*.005),part.shape[-1]//2)
        if fade:
            ramp=np.linspace(0,1,fade,dtype=np.float32)
            part[...,:fade]*=ramp
            part[...,-fade:]*=ramp[::-1]
        for _ in range(rep):
            parts.append(part)
            length=part.shape[-1]/sr
            mapping.append({"source_start":a,"source_end":b,"start":offset,"end":offset+length})
            offset+=length
    if not parts: raise ValueError("At least one section is required.")
    return np.concatenate(parts,axis=-1),mapping

def make_melody(y,sr,text,language,bpm,beats,density=2,variant=0,low=55,high=76):
    lines=lyric_lines(text,language)
    if not lines: raise ValueError("Lyrics cannot be empty.")
    if low>high: raise ValueError("Invalid vocal range.")
    duration=y.shape[-1]/sr
    beat_step=60/bpm
    beats=np.asarray(beats,dtype=float)
    beats=beats[(beats>=0)&(beats<duration)]
    if len(beats)<2: beats=np.arange(0,duration,beat_step)
    bounds=np.unique(np.r_[beats,min(duration,beats[-1]+beat_step),duration]) if len(beats) else np.array([0,duration])
    slots=[]
    for a,b in zip(bounds,bounds[1:]):
        if b-a<.08: continue
        slots.extend(np.linspace(a,b,density+1)[:-1])
    slots=np.asarray(slots)
    needed=sum(map(len,lines))+max(0,len(lines)-1)
    if len(slots)<needed:
        raise ValueError(f"Only {len(slots)} rhythmic slots for {needed} needed. Add repeats, reduce tempo, or increase syllables per beat.")
    chroma=librosa.feature.chroma_stft(y=librosa.to_mono(y),sr=sr)
    rng=np.random.default_rng(variant+17)
    m=pretty_midi.PrettyMIDI(initial_tempo=bpm, charset='utf-8')
    inst=pretty_midi.Instrument(53,name="Vocal melody guide (not singing)")
    timings=[]; pos=0; last=(low+high)//2
    for line_no,line in enumerate(lines,1):
        for j,s in enumerate(line):
            start=float(slots[pos]); end=float(slots[pos+1]) if pos+1<len(slots) else duration
            end=min(duration,start+max(.04,(end-start)*.92))
            frame=min(chroma.shape[1]-1,int(start*sr/512))
            weights=chroma[:,max(0,frame-3):frame+4].mean(axis=1)
            candidates=np.arange(low,high+1)
            scores=weights[candidates%12]*2.2-np.abs(candidates-last)*.075
            scores+=rng.normal(0,.12 if variant==0 else .35,size=len(candidates))
            pitch=int(candidates[np.argmax(scores)])
            if end<=start: raise ValueError("Insufficient note duration.")
            inst.notes.append(pretty_midi.Note(90 if j==0 else 78,pitch,start,end))
            m.lyrics.append(pretty_midi.Lyric(s,start))
            timings.append({"line":line_no,"syllable":s,"start":round(start,4),"end":round(end,4),"pitch":pitch})
            pos+=1; last=pitch
        pos+=1
    m.instruments.append(inst)
    return m,timings

def midi_bytes(midi):
    out=io.BytesIO(); midi.write(out); return out.getvalue()

def wav_bytes(y,sr):
    out=io.BytesIO(); sf.write(out,y.T,sr,format="WAV",subtype="PCM_16"); return out.getvalue()

def guide_audio(midi,sr,duration):
    # Audibly distinguish guide tone from a real vocal recording.
    out=np.zeros(round(duration*sr),dtype=np.float32)
    for n in midi.instruments[0].notes:
        a,b=round(n.start*sr),min(len(out),round(n.end*sr))
        t=np.arange(max(0,b-a))/sr
        if not len(t): continue
        env=np.minimum(1,t/.015)*np.minimum(1,(len(t)/sr-t)/.035)
        f=440*2**((n.pitch-69)/12)
        out[a:b]+=((np.sin(2*np.pi*f*t)+.18*np.sin(4*np.pi*f*t))*env*.23).astype(np.float32)
    return out

def estimate_guitar(y,sr):
    """Monophonic pitch estimate; clean isolated guitar is required."""
    mono=librosa.to_mono(y)
    f0, voiced, prob=librosa.pyin(mono,fmin=librosa.note_to_hz("E2"),fmax=librosa.note_to_hz("E6"),sr=sr,frame_length=2048,hop_length=256)
    pitches=np.full(len(f0),-1)
    good=np.isfinite(f0)&voiced&(prob>.5)
    pitches[good]=np.rint(librosa.hz_to_midi(f0[good]))
    edges=np.r_[0,np.flatnonzero(np.diff(pitches))+1,len(pitches)]
    notes=[]
    for a,b in zip(edges,edges[1:]):
        if pitches[a]>=0 and (b-a)*256/sr>=.065:
            notes.append(pretty_midi.Note(80,int(pitches[a]),a*256/sr,min(len(mono)/sr,b*256/sr)))
    return notes

def guitar_tab(notes,tuning=TUNING,max_fret=24):
    """Group near-simultaneous onsets and find distinct playable strings."""
    groups=[]
    for n in sorted(notes,key=lambda n:(n.start,-n.pitch)):
        if not groups or n.start-groups[-1][0].start>.035: groups.append([n])
        else: groups[-1].append(n)
    rows=[]; previous=0
    for group in groups:
        used=set(); frets=[]
        for n in group:
            choices=[(abs((n.pitch-p)-previous),n.pitch-p,i) for i,p in enumerate(tuning)
                     if i not in used and 0<=n.pitch-p<=max_fret]
            if choices:
                _,fret,i=min(choices)
                used.add(i); frets.append(fret)
                rows.append({"start":round(n.start,4),"end":round(n.end,4),"pitch":n.pitch,"string":i+1,"fret":fret})
            else:
                rows.append({"start":round(n.start,4),"end":round(n.end,4),"pitch":n.pitch,"string":None,"fret":None})
        if frets: previous=float(np.median(frets))
    return rows

def ascii_tab(rows,tuning=TUNING):
    labels=[librosa.midi_to_note(p,octave=False,unicode=False) for p in tuning]
    groups=[]
    for r in rows:
        if not groups or r["start"]-groups[-1][0]["start"]>.035: groups.append([r])
        else: groups[-1].append(r)
    blocks=[]
    for a in range(0,len(groups),16):
        lines=[f"{label:>2}|" for label in labels]
        times=[]
        for group in groups[a:a+16]:
            times.append(f'{group[0]["start"]:.2f}')
            for i in range(len(tuning)):
                r=next((x for x in group if x["string"]==i+1),None)
                lines[i]+=(f'-{r["fret"]}-' if r else "---").ljust(5,"-")
        blocks.append("Onsets (s): "+", ".join(times)+"\n"+"\n".join(x+"|" for x in lines))
    return "\n\n".join(blocks) or "No playable notes detected."

def csv_bytes(rows):
    if not rows: return b""
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return out.getvalue().encode("utf-8-sig")
