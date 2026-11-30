"""Persistent local ACE projects. Only explicitly named settings and media are stored."""
from pathlib import Path
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from local_studio import library_root

SETTINGS={"ace_prompt","ace_prompt_review","project_lyrics","project_language","selected_vocal_engine","manual_arrangement",
          "ace_instrumental","ace_auto_lyrics","ace_task_mode","ace_lego_model","ace_general_model","ace_lyrics_lm",
          "ace_extract_track","ace_complete_tracks","ace_length_mode","ace_text_length_mode","ace_extend_length",
          "ace_extend_lyrics","ace_quality_profile","ace_bpm_override","ace_bpm_input","ace_seed_fixed","ace_seed",
          "ace_override_quality","ace_sampling_method","ace_repaint_start_timecode","ace_repaint_end_timecode",
          "ace_source_strength","ace_memory_profile","ace_install_folder","ace_cache_root",
          "project_density","project_variant","project_pitch","project_tempo","project_repeat","project_repeat_section"}
YUE_SETTINGS={"yue2_project","yue2_style","yue2_lyrics","yue2_duration","yue2_steps","yue2_seed","yue2_cot","yue2_score","yue2_folder","yue2_quant","yue2_device","yue2_context","yue2_no_fa"}
PREFIXES=("ace_device_","ace_precision_","ace_manual_","ace_custom_timecode_","ace_clip_timecode_","ace_test_lyrics_",
          "ace_direct_excerpt_","ace_custom_steps_","ace_custom_guidance_","ace_custom_shift_","ace_adg_")
ARR_META=("source","lyrics","language","timings","lyric_version","direct","duration","bpm","extra","mapping","ust")
ARR_MEDIA={"arranged":".wav","guide":".wav","mix":".wav","midi":".mid"}
SUFFIXES={".wav",".mp3",".flac",".ogg",".m4a"}
def is_project_setting(key):
    return key in SETTINGS or key in YUE_SETTINGS or key.startswith(PREFIXES)
def _jsonable(value):
    if hasattr(value,"item"): return _jsonable(value.item())
    if isinstance(value,dict): return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [_jsonable(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)): return value
    raise TypeError("Unsupported project data: "+type(value).__name__)
def capture_settings(state):
    result={}
    for key in state.keys():
        if is_project_setting(key):
            try: result[key]=_jsonable(state[key])
            except (TypeError,ValueError): pass
    return result
def _folder(project_id):
    if not re.fullmatch(r"[a-f0-9]{32}",str(project_id)): raise ValueError("Invalid project ID.")
    return library_root()/"projects"/str(project_id)
def _atomic(path,data):
    temp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp,path)
    finally:
        if temp.exists(): temp.unlink()
def _manifest(folder):
    return json.loads((folder/"project.json").read_text(encoding="utf-8"))
def _write_manifest(folder,m):
    m["updated"]=datetime.now(timezone.utc).isoformat()
    _atomic(folder/"project.json",json.dumps(_jsonable(m),ensure_ascii=False,indent=2,allow_nan=False).encode("utf-8"))
def _media(folder,role,data,suffix):
    if not data: return None
    data=bytes(data)
    filename=role+"-"+hashlib.sha256(data).hexdigest()+suffix
    path=folder/filename
    if not path.exists(): _atomic(path,data)
    return filename
def _read_media(folder,name):
    if not name: return None
    if Path(name).name!=name: raise ValueError("Invalid project media path.")
    path=folder/name
    if path.resolve().parent!=folder.resolve(): raise ValueError("Invalid project media location.")
    return path.read_bytes()
def save_project(project_id,title,state,source,source_name,result,status="draft",attempt=None):
    project_id=project_id or uuid.uuid4().hex
    folder=_folder(project_id); folder.mkdir(parents=True,exist_ok=True)
    old=_manifest(folder) if (folder/"project.json").exists() else {}
    suffix=Path(source_name or "").suffix.lower()
    if source and suffix not in SUFFIXES: raise ValueError("Unsupported source format.")
    source_ref=_media(folder,"source",source,suffix) if source else None
    arr={}
    if result:
        arr={k:result[k] for k in ARR_META if k in result}
        arr["media"]={}
        for key,ext in ARR_MEDIA.items():
            data=result.get(key)
            if not isinstance(data,(bytes,bytearray)) or not data: continue
            if key=="arranged" and source_ref and suffix==".wav" and bytes(data)==bytes(source):
                arr["media"][key]=source_ref
            else:
                arr["media"][key]=_media(folder,key,data,ext)
    m={"id":project_id,"title":title.strip() or "Untitled project","created":old.get("created") or datetime.now(timezone.utc).isoformat(),
       "status":status,"settings":capture_settings(state),"source":source_ref,"source_name":source_name or "",
       "arrangement":arr,"attempt":attempt or {},"song":old.get("song")}
    _write_manifest(folder,m)
    # Only obsolete media explicitly referenced by our own previous manifest.
    keep={source_ref,m.get("song"),*arr.get("media",{}).values()}
    previous={old.get("source"),*old.get("arrangement",{}).get("media",{}).values()}
    for name in previous-keep:
        if name and re.fullmatch(r"(?:source|arranged|guide|mix|midi)-[a-f0-9]{64}\.[a-z0-9]+",name):
            try: (folder/name).unlink(missing_ok=True)
            except OSError: pass
    return project_id
def update_project_status(project_id,status,attempt=None,song=None):
    if not project_id: return
    folder=_folder(project_id); m=_manifest(folder)
    m["status"]=status
    if attempt is not None: m["attempt"]=_jsonable(attempt)
    old=m.get("song")
    if song: m["song"]=_media(folder,"result",song,".wav")
    _write_manifest(folder,m)
    if song and old and old!=m["song"] and re.fullmatch(r"result-[a-f0-9]{64}\.wav",old):
        try: (folder/old).unlink(missing_ok=True)
        except OSError: pass
def list_projects():
    entries=[]
    for path in (library_root()/"projects").glob("*/project.json"):
        try:
            m=_manifest(path.parent)
            if m.get("id")==path.parent.name and re.fullmatch(r"[a-f0-9]{32}",path.parent.name): entries.append(m)
        except (ValueError,OSError): continue
    return sorted(entries,key=lambda m:m.get("updated",""),reverse=True)
class SavedSource:
    def __init__(self,name,data): self.name=name; self.data=data
    def getvalue(self): return self.data
def load_project(project_id):
    folder=_folder(project_id); m=_manifest(folder)
    source=_read_media(folder,m.get("source"))
    arr=dict(m.get("arrangement") or {})
    for key,name in arr.pop("media",{}).items():
        if key in ARR_MEDIA: arr[key]=_read_media(folder,name)
    if m.get("song"): arr["ace_song"]=_read_media(folder,m["song"])
    return m, SavedSource(m.get("source_name") or "source.wav",source) if source else None, arr
