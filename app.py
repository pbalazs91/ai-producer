"""AI Producer: local workstation or private hosted UI with an operator-managed engine."""
from pathlib import Path
import tempfile
import time
import hashlib
import io
import json
import subprocess
import os
import numpy as np
import pandas as pd
import streamlit as st
import librosa
import pretty_midi
from producer import *
from local_studio import export_audio,master_audio,mix_tracks,save_song,list_songs,library_root,load_personas,save_persona,prepare_extension,finish_extension
from project_library import save_project,update_project_status,list_projects,load_project,is_project_setting
import yue2_engine as yue2

# Linux deployments default to hosted UI; Linux desktop users can explicitly opt out.
os.environ.setdefault("MUSIC_DEPLOY_MODE","0" if os.name=="nt" else "1")
HOSTED=os.environ.get("MUSIC_DEPLOY_MODE")=="1"
CLOUD_DEPLOY_URL="https://share.streamlit.io/deploy?repository=pbalazs91%2Fai-producer&branch=main&mainModule=app.py"

st.set_page_config(page_title="Music Maker | AI Producer",layout="wide",page_icon="🎸")
def restore_safe_ace_defaults():
    from extra_vocal import ace_default_cache
    st.session_state["ace_cache_root"]=ace_default_cache()
    st.session_state["ace_memory_profile"]="cpu"
    st.session_state["ace_device_cpu"]="cpu"
    st.session_state["ace_precision_cpu_cpu"]="float32"
    for option in ("offload","dit","flash","compile"):
        st.session_state["ace_manual_"+option+"_cpu"]=False
    st.session_state["ace_length_mode"]="Compatibility test (10 s)"
    st.session_state["ace_text_length_mode"]="Compatibility test (10 s)"
    st.session_state["ace_steps"]=8

def persist_attempt(status,job=None,song=None):
    if HOSTED: return
    project_id=(job or {}).get("project_id") or st.session_state.get("_project_id")
    if not project_id: return
    attempt={key:job[key] for key in ("id","model","task_type","duration","steps","quality","seed","guidance","shift","strength","bpm","clip_start","tracks","lyrics","style","error","finished_at","cleanup_error") if job and key in job}
    try:
        update_project_status(project_id,status,attempt,song)
    except Exception as exc:
        st.session_state["_project_notice"]="Project status could not be saved: "+str(exc)

def fail_render(result,job,cache_root,ace_folder):
    """Persist failure before stopping any lingering compute and deleting unsaved outputs."""
    from extra_vocal import ace_stop_generation_server,ace_clear_render_files,ace_external_host
    job.update(terminal="failed",finished_at=time.time())
    persist_attempt("failed",job)
    if HOSTED or ace_external_host(): return
    try:
        if job.get("port") is not None:
            ace_stop_generation_server(job["port"],job.get("server_folder") or ace_folder)
        cleaned=ace_clear_render_files(cache_root,ace_folder)
        job["cleanup"]=cleaned
        if cleaned.get("errors"): job["cleanup_error"]="; ".join(cleaned["errors"])
        for key in ("ace_variants","ace_song","ace_vocals","ace_stem_backing","ace_raw_vocals","ace_stems","studio_mix","mastered","encoded_audio","generated_lyrics","ace_ready","ace_models_port","ace_inventory","ace_lm_session","sung","sung_mix","sung_engine"):
            result.pop(key,None)
        job.pop("backing",None)
        job["auto_stopped"]=True
    except Exception as exc:
        job["cleanup_error"]=str(exc)
    persist_attempt("failed",job)

def reopen_project(project_id):
    job=(st.session_state.get("producer_result") or {}).get("ace_task") or {}
    if job.get("id") and job.get("terminal") is None:
        st.session_state["_project_notice"]="Cancel the running render before opening another project."
        return
    try:
        manifest,source,arr=load_project(project_id)
        if yue2.active_job(): raise RuntimeError("Cancel or finish the YuE2 render before opening another project.")
        for key in list(st.session_state.keys()):
            if is_project_setting(key): st.session_state.pop(key,None)
        for key,value in manifest.get("settings",{}).items():
            if is_project_setting(key) and key!="yue2_project": st.session_state[key]=value
        if manifest.get("settings",{}).get("yue2_project"):
            st.session_state["selected_vocal_engine"]="YuE2 3B (GGUF · local)"
            st.session_state["project_lyrics"]=manifest["settings"].get("project_lyrics",manifest["settings"].get("yue2_lyrics",""))
            st.session_state["ace_prompt"]=manifest["settings"].get("ace_prompt",manifest["settings"].get("yue2_style",""))
            st.session_state["ace_prompt_review"]=st.session_state["ace_prompt"]
            st.session_state.pop("_yue2_job_id",None)
        if "project_pitch" in st.session_state: st.session_state["project_pitch"]=tuple(st.session_state["project_pitch"])
        st.session_state["_project_id"]=project_id
        st.session_state["project_title"]=manifest["title"]
        st.session_state["_saved_source"]=source
        st.session_state["project_epoch"]=st.session_state.get("project_epoch",0)+1
        st.session_state["producer_result"]=arr or None
        st.session_state["main_stage"]="01 · Producer"
        st.session_state["producer_stage"]="3 · Vocal engine"
        st.session_state["ace_stage"]="Create music & status"
        st.session_state["_project_notice"]="Project opened. Adjust settings or click Generate to render again."
    except Exception as exc: st.session_state["_project_notice"]="Could not open project: "+str(exc)

def new_project():
    job=(st.session_state.get("producer_result") or {}).get("ace_task") or {}
    if job.get("id") and job.get("terminal") is None:
        st.session_state["_project_notice"]="Cancel the active render before creating a new project."
        return
    for key in list(st.session_state.keys()):
        if is_project_setting(key) and not key.startswith(("ace_memory_profile","ace_device_","ace_precision_","ace_manual_","ace_install_folder","ace_cache_root")):
            st.session_state.pop(key,None)
    for key in ("_project_id","project_title","_saved_source","producer_result","_yue2_job_id","_yue2_project_id"):
        st.session_state.pop(key,None)
    st.session_state["project_epoch"]=st.session_state.get("project_epoch",0)+1
    st.session_state["main_stage"]="01 · Producer"
    st.session_state["producer_stage"]="1 · Source & lyrics"

def remove_restored_source():
    st.session_state.pop("_saved_source",None)
    st.session_state.pop("producer_result",None)
    st.session_state["project_epoch"]=st.session_state.get("project_epoch",0)+1

def persist_project_snapshot(source,result,status="draft",attempt=None):
    if HOSTED: return None
    title=st.session_state.get("project_title","").strip() or (Path(source.name).stem if source else "Untitled project")
    from project_library import capture_settings
    settings=capture_settings(st.session_state)
    settings.pop("yue2_project",None)
    project_id=save_project(st.session_state.get("_project_id"),title,settings,source.getvalue() if source else None,source.name if source else "",result,status,attempt)
    st.session_state["_project_id"]=project_id
    return project_id

def reset_project():
    if st.session_state.get("selected_vocal_engine","").startswith("YuE2"):
        active=yue2.active_job()
        if active:
            try: yue2.cancel_job(active["id"])
            except Exception as exc: st.session_state["_reset_error"]=str(exc); return
        st.session_state.pop("_yue2_job_id",None)
        st.session_state["producer_stage"]="3 · Vocal engine"
        st.session_state.pop("_reset_error",None)
        return
    # Reset the render, not the composition or uploaded source.
    from extra_vocal import ace_stop_generation_server,ace_external_host
    result=st.session_state.get("producer_result")
    job=(result or {}).get("ace_task") or {}
    if job.get("id") and job.get("terminal") not in ("success","cancelled"):
        if HOSTED or ace_external_host():
            st.session_state["_reset_error"]="An external generation may still be running; stop it with the server operator before resetting."
            return
        try:
            folder=job.get("server_folder") or st.session_state.get("ace_install_folder") or os.environ.get("MUSIC_ACE_DIR",r"D:\music_maker_studio\ACE-Step-1.5" if os.name=="nt" else "/opt/ACE-Step-1.5")
            ace_stop_generation_server(job["port"],folder)
        except Exception as exc:
            st.session_state["_reset_error"]=str(exc)
            return
    if job.get("id") and job.get("terminal") is None: persist_attempt("cancelled",job)
    if result:
        for key in ("ace_task","ace_song","ace_vocals","ace_stem_backing","ace_raw_vocals","ace_stems","studio_mix","mastered","encoded_audio","generated_lyrics","ace_ready","ace_models_port","ace_inventory","ace_lm_session","sung","sung_mix","sung_engine"):
            result.pop(key,None)
    st.session_state.pop("_reset_error",None)
    st.session_state["producer_stage"]="3 · Vocal engine"
    st.session_state["ace_stage"]="Create music & status"
    st.session_state.pop("_next_stage_producer_stage",None)
    st.session_state.pop("_next_stage_ace_stage",None)

def clear_render_history():
    from extra_vocal import ace_clear_render_files,ace_default_cache,ace_external_host
    result=st.session_state.get("producer_result")
    job=(result or {}).get("ace_task") or {}
    if job.get("id") and job.get("terminal") is None:
        st.session_state["_history_cleanup"]={"error":"Cancel the active render before clearing history."}
        return
    if HOSTED or ace_external_host():
        st.session_state["_history_cleanup"]={"error":"Local cleanup is unavailable for an external server."}
        return
    folder=st.session_state.get("ace_install_folder") or job.get("server_folder") or os.environ.get("MUSIC_ACE_DIR",r"D:\music_maker_studio\ACE-Step-1.5" if os.name=="nt" else "/opt/ACE-Step-1.5")
    cache=st.session_state.get("ace_cache_root") or ace_default_cache()
    try:
        cleaned=ace_clear_render_files(cache,folder)
    except Exception as exc:
        st.session_state["_history_cleanup"]={"error":str(exc)}
        return
    if result:
        for key in ("ace_task","ace_variants","ace_song","ace_vocals","ace_stem_backing","ace_raw_vocals","ace_stems","studio_mix","mastered","encoded_audio","generated_lyrics","ace_ready","ace_models_port","ace_inventory","ace_lm_session","sung","sung_mix","sung_engine"):
            result.pop(key,None)
    st.session_state["_history_cleanup"]=cleaned

title_col,deploy_col,reset_col=st.columns([5,1.4,1.2],vertical_alignment="center")
with title_col: st.title("MUSIC MAKER / AI PRODUCER")
with deploy_col:
    if not HOSTED: st.link_button("Deploy to Streamlit",CLOUD_DEPLOY_URL,help="Open Community Cloud with the GitHub repository, branch and entrypoint filled in.",use_container_width=True)
with reset_col:
    st.button("↻ Reset render",key="project_reset",on_click=reset_project,help="Stops any local render and clears the current result. Keeps lyrics, style, source audio, generation settings and completed version history.")
if st.session_state.get("_reset_error"): st.error("Reset failed: "+st.session_state["_reset_error"])
if st.session_state.get("_project_notice"): st.info(st.session_state.pop("_project_notice"))
from extra_vocal import ace_external_host
if not HOSTED and not ace_external_host():
    cleanup_job=(st.session_state.get("producer_result") or {}).get("ace_task") or {}
    cleanup_busy=bool(cleanup_job.get("id") and cleanup_job.get("terminal") is None)
    st.button("🗑 Clear render history & ACE temp files",key="clear_render_history",on_click=clear_render_history,disabled=cleanup_busy,help="Permanently deletes unsaved rendered versions and ACE-Step temporary files. Keeps original uploads, lyrics, style, checkpoints and saved songs. Stops the local server; Generate starts it again.")
    if cleanup_busy: st.caption("Cancel or finish the render before clearing temporary files.")
    cleanup=st.session_state.pop("_history_cleanup",None)
    if cleanup:
        if cleanup.get("error"): st.error("Cleanup failed: "+cleanup["error"])
        else:
            st.success(f'Render history cleared. Deleted {cleanup["files"]} temporary files ({cleanup["bytes"]/1024**2:.1f} MiB).')
            if cleanup.get("errors"):
                with st.expander("Files or directories skipped"):
                    st.write(cleanup["errors"])
st.caption("Audio workstation · arrangement · vocal melody guide · guitar tablature · Build: unified-model-selector-v1")
if HOSTED: st.caption("Hosted UI · ACE-Step requires an operator-configured inference service. Desktop engines remain available in the local version.")
with st.expander("Workflow help"):
    st.write("Write lyrics and style, optionally upload a recording, then go directly to ACE-Step. Use the arrangement editor only when needed. Other vocal engines require a timing and melody guide; DiffSinger needs a compatible licensed voicebank and vocoder.")

@st.cache_data(show_spinner=False,max_entries=2)
def decode(blob,suffix):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/("input"+suffix)
        path.write_bytes(blob)
        y,sr=librosa.load(str(path),sr=22050,mono=False)
    if y.shape[-1]/sr>600: raise ValueError("Input must be no longer than 10 minutes.")
    if y.shape[-1]/sr<1: raise ValueError("Input must be at least one second.")
    return y,sr

@st.cache_data(show_spinner=False,max_entries=2)
def inspect_audio(blob,suffix):
    y,sr=decode(blob,suffix)
    bpm,beats,chroma=analyse(y,sr)
    return bpm,beats,chroma

@st.cache_data(show_spinner=False,max_entries=2)
def native_backing(blob,suffix):
    # Avoid the 22.05 kHz analysis downsampling and cutting/fades in the direct workflow.
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/("input"+suffix)
        path.write_bytes(blob)
        y,sr=librosa.load(str(path),sr=None,mono=False)
    duration=y.shape[-1]/sr
    if not 1<=duration<=600 or not np.isfinite(y).all(): raise ValueError("Invalid source audio or duration.")
    if y.ndim>2 or (y.ndim==2 and y.shape[0]>2): raise ValueError("Use mono or stereo source audio.")
    if suffix==".wav":
        try:
            if sf.info(io.BytesIO(blob)).format in ("WAV","WAVEX"): return blob,duration
        except Exception: pass
    out=io.BytesIO()
    sf.write(out,y.T,sr,format="WAV",subtype="PCM_24")
    return out.getvalue(),duration

def download(label,data,name,mime,key):
    st.download_button(label,data,file_name=name,mime=mime,key=key)

def ust_text(timings,bpm):
    # UST 1.2, 480 ticks per quarter. Lyrics need a matching voicebank/phonemizer.
    out=["[#VERSION]","UST Version1.2","[#SETTING]",f"Tempo={bpm:.3f}","Tracks=1","ProjectName=Music Maker Guide","Mode2=True"]
    prev=0; index=0
    for row in timings:
        a=round(row["start"]*bpm/60*480); b=max(a+1,round(row["end"]*bpm/60*480))
        if a>prev:
            out.extend([f"[#{index:04d}]",f"Length={a-prev}","Lyric=R","NoteNum=60"]); index+=1
        lyric=row["syllable"].replace("\n","").replace("\r","")
        out.extend([f"[#{index:04d}]",f"Length={max(1,b-max(a,prev))}",f"Lyric={lyric}",f'NoteNum={row["pitch"]}'])
        index+=1; prev=max(b,prev)
    out.append("[#TRACKEND]")
    return "\r\n".join(out).encode("utf-8-sig")

PRODUCER_STAGES=["1 · Source & lyrics","2 · Arrangement & preview","3 · Vocal engine","4 · Export"]
ACE_STAGES=["Server & hardware","Create music & status"]

def sync_style(source,target):
    # Widget callbacks run before the next script pass, so both visible editors stay in sync.
    st.session_state[target]=st.session_state.get(source,"")

def go_to_stage(group,label):
    st.session_state[group]=label

def cancel_export_generation(expected_id):
    from extra_vocal import ace_current_task,ace_stop_generation_server
    result=st.session_state.get("producer_result")
    job=ace_current_task(result,expected_id)
    if job is None or job.get("terminal") in ("success","cancelled"):
        return
    folder=job.get("server_folder") or st.session_state.get("ace_install_folder") or os.environ.get("MUSIC_ACE_DIR",r"D:\music_maker_studio\ACE-Step-1.5" if os.name=="nt" else "/opt/ACE-Step-1.5")
    try:
        ace_stop_generation_server(job["port"],folder)
        job.update(terminal="cancelled",finished_at=time.time())
        persist_attempt("cancelled",job)
        job.pop("stop_error",None)
        st.session_state["producer_stage"]="3 · Vocal engine"
        st.session_state["ace_stage"]="Create music & status"
        for key in ("ace_ready","ace_models_port","ace_inventory","ace_lm_session"):
            result.pop(key,None)
    except Exception as exc:
        job["stop_error"]=str(exc)

def advance_stage(group,label):
    st.session_state["_next_stage_"+group]=label
    st.rerun()

for group in ("producer_stage","ace_stage"):
    pending=st.session_state.pop("_next_stage_"+group,None)
    if pending is not None: st.session_state[group]=pending

def stage_navigation(group,labels,index,*,next_disabled=False,show_next=True):
    """Native tab navigation via callbacks; every tab stays rendered to preserve widgets."""
    st.divider()
    back,step,forward=st.columns([2,1,3],vertical_alignment="center")
    with back:
        if index>0:
            st.button("← Back",key=f"{group}_back_{index}",on_click=go_to_stage,args=(group,labels[index-1]),use_container_width=True)
    with step:
        st.caption(f"{index+1} / {len(labels)}")
    with forward:
        if show_next and index+1<len(labels):
            title=labels[index+1].split(" · ",1)[-1]
            st.button(f"Next: {title} →",key=f"{group}_next_{index}",type="primary",on_click=go_to_stage,args=(group,labels[index+1]),disabled=next_disabled,use_container_width=True)


def save_yue2_project(audio,lyrics,status="draft"):
    from project_library import capture_settings
    settings=capture_settings(st.session_state)
    settings["yue2_project"]=True
    settings["yue2_style"]=settings.get("ace_prompt","")
    settings["yue2_lyrics"]=lyrics
    project_id=save_project(st.session_state.get("_project_id"),st.session_state.get("project_title","").strip() or "YuE2 song",
                            settings,audio.getvalue() if audio else None,audio.name if audio else "",None,status)
    st.session_state["_project_id"]=project_id
    return project_id

def render_yue2_controls(audio,lyrics,instrumental,auto_lyrics):
    st.header("YuE2 · local GGUF music generation")
    if HOSTED:
        st.info("YuE2 native execution is available on the local workstation only.")
    else:
        from extra_vocal import ace_default_cache,discover_ace_server,ace_stop_generation_server
        active_yue=yue2.active_job()
        busy=bool(active_yue)
        ace_job=(st.session_state.get("producer_result") or {}).get("ace_task") or {}
        ace_busy=bool(ace_job.get("id") and ace_job.get("terminal") is None)
        st.caption("Separate native music engine · project autosave · two-hour watchdog · one song at a time")
        style=st.session_state.get("ace_prompt","")
        ylyrics="" if instrumental else lyrics
        if instrumental and "instrumental" not in style.lower(): style=(style+", instrumental").strip(", ")
        if audio:
            st.info("YuE2 currently generates from lyrics, style and ABC scores. The uploaded audio stays with the project but is not used as a cover input.")
        if auto_lyrics:
            st.warning("Turn off ACE automatic lyrics to use YuE2 with written lyrics.")
        duration=st.slider("Maximum song length (seconds)",10,360,60,5,key="yue2_duration",disabled=busy)
        steps=st.slider("Acoustic generation steps",1,100,24,key="yue2_steps",disabled=busy)
        seed=st.number_input("Seed (-1 = random)",min_value=-1,max_value=2147483647,value=-1,key="yue2_seed",disabled=busy)
        cot=st.selectbox("Symbolic planning",["full","melody","off"],key="yue2_cot",disabled=busy)
        score=st.text_area("Optional ABC score",key="yue2_score",height=140,disabled=busy,help="Provide an editable score or leave blank for model-generated planning.")
        with st.expander("YuE2 installation & GPU settings",expanded=True):
            folder=st.text_input("YuE2.cpp folder",yue2.default_root(),key="yue2_folder",disabled=busy)
            quant=st.selectbox("Backbone quantization",list(yue2.QUANTS),key="yue2_quant",disabled=busy)
            device=st.selectbox("Device",["Auto","CUDA0","Vulkan0","CPU"],key="yue2_device",disabled=busy)
            context=st.selectbox("Context size",[8192,12288,16384,24576],key="yue2_context",disabled=busy)
            no_fa=st.checkbox("Disable flash attention",value=True,key="yue2_no_fa",disabled=busy)
            st.caption("For 6 GB VRAM, try Q5_K_M, 8192 context and a short preview first. Context includes lyrics and score; long songs may need more memory.")
            _,_,_,_,missing=yue2.resolve_runtime(folder,quant)
            if missing:
                st.warning("Installation required: "+", ".join(missing))
                st.code(r".\setup-yue2.ps1",language="powershell")
                st.markdown("[Native backend](https://github.com/ServeurpersoCom/yue2.cpp) · [GGUF weights](https://huggingface.co/Serveurperso/YuE2-GGUF)")
            else: st.success("YuE2 executable and selected model files found.")
        if ace_busy: st.warning("Cancel or finish the ACE-Step render before using YuE2.")
        c1,c2,c3=st.columns([2,2,1])
        if c1.button("Save YuE2 project",key="yue2_save",disabled=busy,use_container_width=True):
            try:
                save_yue2_project(audio,lyrics)
                st.success("Saved in Library.")
            except Exception as exc: st.error(str(exc))
        if c2.button("▶ Generate with YuE2",key="yue2_generate",type="primary",disabled=busy or ace_busy or auto_lyrics or bool(missing) or not (style.strip() or ylyrics.strip()),use_container_width=True,
                     help="Saves the project first and stops a verified idle ACE-Step server to avoid competing for GPU memory."):
            pid=None
            try:
                ace_port=discover_ace_server()
                if ace_port is not None:
                    ace_folder=st.session_state.get("ace_install_folder") or os.environ.get("MUSIC_ACE_DIR",r"D:\music_maker_studio\ACE-Step-1.5" if os.name=="nt" else "/opt/ACE-Step-1.5")
                    ace_stop_generation_server(ace_port,ace_folder)
                request=yue2.make_request(style,ylyrics,duration,steps,seed,score,cot)
                pid=save_yue2_project(audio,lyrics,"preparing")
                st.session_state["_yue2_job_id"]=yue2.start_job(folder,quant,device,context,no_fa,request,pid,ace_default_cache())
                st.rerun()
            except Exception as exc:
                if pid: update_project_status(pid,"failed",{"engine":"YuE2","error":str(exc)})
                st.error(str(exc))
        if c3.button("■ Cancel",key="yue2_cancel",disabled=not busy,use_container_width=True):
            try:
                yue2.cancel_job(active_yue["id"])
                st.rerun()
            except Exception as exc: st.error(str(exc))
        jid=st.session_state.get("_yue2_job_id") or (active_yue or {}).get("id")
        if jid:
            @st.fragment(run_every=3 if busy else None)
            def show_yue2_status(job_id):
                info=yue2.job_state(job_id)
                if not info: return
                status=info["status"]
                elapsed=max(0,int(info.get("finished_at",time.time())-info["started_at"]))
                st.metric("Elapsed",f"{elapsed//60:02d}:{elapsed%60:02d}")
                st.caption("Status: "+status)
                if info.get("error"): st.error(info["error"])
                log=yue2.log_tail(job_id)
                if log:
                    with st.expander("YuE2 native render log",expanded=True): st.code(log[-6000:],language="text")
                if busy and status not in ("running","cancelling"): st.rerun()
            show_yue2_status(jid)
        st.caption("YuE2 weights have separate licensing conditions. Check the original model terms before commercial use. Cover-from-audio needs the optional transcriber; this integration currently accepts lyrics, style and ABC scores.")
        st.button("Open Export →",key="yue2_go_export",on_click=go_to_stage,args=("producer_stage",PRODUCER_STAGES[3]),disabled=busy)


def render_yue2_export():
    st.subheader("Listening room & export · YuE2")
    if yue2.active_job(): st.info("Render in progress. Monitor or cancel in Vocal engine.")
    else:
        project_id=st.session_state.get("_project_id")
        if project_id and not yue2.active_job():
            try:
                manifest,_,result=load_project(project_id)
                st.caption("Saved project status: "+manifest.get("status","draft"))
                if manifest.get("attempt",{}).get("error"): st.warning(manifest["attempt"]["error"])
                if manifest.get("settings",{}).get("yue2_project") and result.get("ace_song"):
                    st.audio(result["ace_song"],format="audio/wav")
                    download("Download YuE2 WAV",result["ace_song"],"yue2_song.wav","audio/wav","yue2_export")
                generated_score=manifest.get("attempt",{}).get("score")
                if generated_score:
                    with st.expander("Generated ABC score"):
                        st.code(generated_score,language="text")
                        download("Download score",generated_score,"score.abc","text/plain","yue2_abc_download")
            except Exception as exc: st.warning(str(exc))

if st.session_state.get("main_stage")=="04 · YuE2":
    st.session_state["main_stage"]="01 · Producer"
    st.session_state["selected_vocal_engine"]="YuE2 3B (GGUF · local)"
    st.session_state["producer_stage"]="3 · Vocal engine"
    if "yue2_lyrics" in st.session_state: st.session_state["project_lyrics"]=st.session_state["yue2_lyrics"]
    if "yue2_style" in st.session_state: st.session_state["ace_prompt"]=st.session_state["yue2_style"]
    if st.session_state.get("_yue2_project_id"): st.session_state["_project_id"]=st.session_state["_yue2_project_id"]
p1,p2,p3=st.tabs(["01 · Producer","02 · Guitar tab","03 · Library"],key="main_stage",on_change="rerun")
with p1:
    # Migrate the active tab from the previous five-stage workflow after an update.
    previous_stage=st.session_state.get("producer_stage")
    legacy_stages={"2 · Arrangement":PRODUCER_STAGES[1],"3 · Preview":PRODUCER_STAGES[1],"4 · Vocal engine":PRODUCER_STAGES[2],"5 · Export":PRODUCER_STAGES[3]}
    if previous_stage in legacy_stages:
        st.session_state["producer_stage"]=legacy_stages[previous_stage]
    active_job=(st.session_state.get("producer_result") or {}).get("ace_task") or {}
    project_busy=bool(active_job.get("id") and active_job.get("terminal") is None) or bool(yue2.active_job())
    engine_options=["ACE-Step 1.5 (local music generation)","YuE2 3B (GGUF · local)","DiffSinger (ONNX voicebank)","Piper + WORLD (Hungarian)","eSpeak NG + WORLD","DiffSinger (native checkpoint)","OpenUtau (voicebank workflow)"]
    if HOSTED: engine_options=engine_options[:1]
    vocal_engine=st.selectbox("Music model / engine",engine_options,key="selected_vocal_engine",disabled=project_busy,help="Choose ACE-Step, YuE2 or another local vocal engine. Model-specific controls appear in Vocal engine.")
    yue_selected=vocal_engine.startswith("YuE2")
    source_tab,arrangement_tab,engine_tab,export_tab=st.tabs(PRODUCER_STAGES,key="producer_stage",on_change="rerun")
    with source_tab:
        if project_busy: st.info("A generation is running. Source, lyrics and engine remain locked until it finishes.")
        if not HOSTED:
            name_col,new_col=st.columns([3,1])
            name_col.text_input("Project name",key="project_title",placeholder="Automatically named from your source if empty",disabled=project_busy)
            new_col.button("＋ New project",key="new_music_project",on_click=new_project,disabled=project_busy,use_container_width=True)
            if st.session_state.get("_project_id"): st.caption("Local project · saved in Library")
        st.markdown("#### Musical style & vocal performance")
        if "ace_prompt" not in st.session_state: st.session_state["ace_prompt"]=""
        st.text_area("Musical style / vocal instructions",key="ace_prompt",height=100,disabled=project_busy,placeholder="e.g. progressive metal, expressive male clean vocals, aggressive growls, dark atmosphere",on_change=sync_style,args=("ace_prompt","ace_prompt_review"))
        st.caption("The selected music engine uses these instructions. ACE-Step also allows editing in Create music & status.")
        if not HOSTED:
            with st.expander("Reusable style presets (not cloned voices)"):
                try:
                    personas=load_personas()
                    persona=st.selectbox("Saved style",[""]+sorted(personas),format_func=lambda x:x or "Choose saved style")
                    if persona:
                        st.button("Apply style",key="apply_persona",on_click=lambda value: st.session_state.update(ace_prompt=value,ace_prompt_review=value),args=(personas[persona],),disabled=project_busy)
                    persona_name=st.text_input("New style preset name")
                    if st.button("Save style preset",disabled=not persona_name.strip() or not st.session_state.get("ace_prompt","").strip()):
                        save_persona(persona_name,st.session_state["ace_prompt"])
                        st.success("Style preset saved.")
                except Exception as exc: st.error(str(exc))
        col1,col2=st.columns([1,1])
        with col1:
            uploaded_audio=st.file_uploader("Original instrumental / song (optional for ACE-Step)",type=["wav","mp3","flac","ogg","m4a"],key="song_"+str(st.session_state.get("project_epoch",0)),disabled=project_busy)
            if uploaded_audio: st.session_state.pop("_saved_source",None)
            audio=uploaded_audio or st.session_state.get("_saved_source")
            if audio: st.audio(audio.getvalue())
            if not uploaded_audio and audio:
                st.caption("Restored source: "+audio.name)
                st.button("Remove saved source",key="remove_saved_source",on_click=remove_restored_source,disabled=project_busy)
            instrumental=st.checkbox("Instrumental / no vocals",key="ace_instrumental",disabled=project_busy)
            auto_lyrics=st.checkbox("Write lyrics from a description (optional ACE language model)",key="ace_auto_lyrics",disabled=project_busy or bool(audio) or instrumental or HOSTED or yue_selected) and not audio and not instrumental and not HOSTED and not yue_selected
            typed_lyrics=st.text_area("Song description" if auto_lyrics else "Finished lyrics — kept verbatim",height=240,key="project_lyrics",placeholder="Describe the song and lyric theme..." if auto_lyrics else "Paste full lyrics here...",disabled=project_busy or instrumental)
            lyrics="[Instrumental]" if instrumental else typed_lyrics
            lang=st.selectbox("Lyric language",["hu","en"],key="project_language",format_func=lambda x:{"hu":"Hungarian","en":"English"}[x],disabled=project_busy)
            if lyrics.strip() and not instrumental and not auto_lyrics:
                with st.expander("Check syllabification before rendering",expanded=False):
                    st.text("\n".join(" · ".join(line) for line in lyric_lines(lyrics,lang)))
                    st.caption("Use middle dots inside words to override syllable boundaries, e.g. sze·re·tet. Standalone punctuation is not sung.")
        with col2:
            manual_arrangement=st.checkbox("Manually edit arrangement / create MIDI guide",value=False,key="manual_arrangement",disabled=project_busy or yue_selected,help="Optional with ACE-Step. Other engines require a timing and melody guide.")
            with st.expander("Advanced arrangement settings"):
                density=st.slider("Maximum syllables per beat",1,4,2,key="project_density")
                variant=st.slider("Melody variant",0,12,0,key="project_variant")
                low,high=st.slider("Vocal pitch range (MIDI notes)",36,96,(55,76),key="project_pitch")
                tempo_ratio=st.slider("Arrangement tempo ratio",0.75,1.25,1.0,0.05,key="project_tempo")
                auto=st.checkbox("Automatically repeat a section if lyrics do not fit",False,key="project_repeat")
                st.caption("Higher variant values explore alternate pitches. This baseline uses local audio chroma and rhythmic constraints, not a trained composition model.")
        ace_selected=vocal_engine.startswith("ACE-Step")
        direct=ace_selected and (not manual_arrangement or audio is None)
        source_ready=bool(yue_selected or direct or (lyrics.strip() and audio)) and (not auto_lyrics or ace_selected)
        if direct:
            st.caption("ACE-Step direct mode: write lyrics and style, optionally upload audio. No artificial melody or section repetition is required.")
        stage_navigation("producer_stage",PRODUCER_STAGES,0,next_disabled=not source_ready)
        if direct or yue_selected:
            st.button("Go directly to generation →",type="primary",key="direct_create",disabled=not source_ready,on_click=go_to_stage,args=("producer_stage",PRODUCER_STAGES[2]))
    if yue_selected:
        with arrangement_tab:
            st.info("YuE2 plans its own composition. Use Vocal engine to supply an optional ABC score and generate music.")
            stage_navigation("producer_stage",PRODUCER_STAGES,1)
        with engine_tab:
            render_yue2_controls(audio,lyrics,instrumental,auto_lyrics)
        with export_tab:
            render_yue2_export()
    elif audio or direct:
        try:
            blob=audio.getvalue() if audio else None
            suffix=Path(audio.name).suffix.lower() if audio else ""
            ident=hashlib.sha256(blob).hexdigest()[:16] if blob else "text-only"
            if direct:
                previous=st.session_state.get("producer_result")
                valid_previous=previous and previous.get("source")==ident and previous.get("lyrics")==lyrics and previous.get("language")==lang and previous.get("direct") and previous.get("lyric_version")==LYRIC_PIPELINE_VERSION and (not blob or bool(previous.get("arranged")))
                if not valid_previous:
                    backing,duration=native_backing(blob,suffix) if blob else (None,60.)
                    st.session_state.producer_result={"source":ident,"lyrics":lyrics,"language":lang,"timings":[],"lyric_version":LYRIC_PIPELINE_VERSION,"direct":True,"arranged":backing,"duration":duration,"bpm":None,"extra":0,"mapping":[]}
                with arrangement_tab:
                    st.info("Direct ACE-Step mode: the model composes its own vocals. The manual MIDI guide is optional and is not an ACE-Step input.")
                    if blob:
                        st.audio(blob)
                        st.caption("Original recording, without rearrangement or tempo changes.")
                    else: st.caption("No recording required: create a new song from lyrics and style.")
            else:
                with st.spinner("Analysing audio locally..."):
                    y,sr=decode(blob,suffix); bpm,beats,chroma=inspect_audio(blob,suffix)
                duration=y.shape[-1]/sr
                key_est=int(np.argmax(chroma.mean(axis=1)))
                with arrangement_tab:
                    st.write(f"Estimated tempo: **{bpm:.1f} BPM** · length: **{duration:.1f} s** · strongest pitch class: **{librosa.midi_to_note(60+key_est,octave=False)}**")
                    st.caption("Section boundaries are approximate eight-bar blocks (assumes 4/4). Edit, reorder, trim, repeat or delete rows. The strongest pitch class is not a full key or chord analysis.")
                    sections=st.data_editor(pd.DataFrame(default_sections(duration,beats)),num_rows="dynamic",key="sections_"+ident,
                        column_config={"start":st.column_config.NumberColumn("Source start (s)",min_value=0.,max_value=round(duration,3),format="%.3f"),
                                       "end":st.column_config.NumberColumn("Source end (s)",min_value=0.,max_value=round(duration,3),format="%.3f"),
                                       "repeats":st.column_config.NumberColumn("Repeats",min_value=1,max_value=32,step=1)},hide_index=True)
                    index=st.number_input("Section to repeat automatically (1-based)",min_value=1,max_value=max(1,len(sections)),value=1)
                    if st.button("Create arrangement & preview",type="primary",key="generate",disabled=not lyrics.strip() or project_busy):
                        st.session_state.pop("producer_result",None)
                        with st.spinner("Arranging audio and fitting syllables..."):
                            try:
                                rows=sections.to_dict("records")
                                lines=lyric_lines(lyrics,lang)
                                needed=sum(map(len,lines))+max(0,len(lines)-1)
                                if not rows or not lines: raise ValueError("Supply both sections and lyrics.")
                                extra=0
                                while True:
                                    arranged,mapping=arrange(y,sr,rows,tempo_ratio,extra,int(index)-1)
                                    mapped=[]
                                    for seg in mapping:
                                        source=beats[(beats>=seg["source_start"])&(beats<seg["source_end"])]
                                        mapped.extend(seg["start"]+(source-seg["source_start"])/tempo_ratio)
                                    try:
                                        midi,timings=make_melody(arranged,sr,lyrics,lang,bpm*tempo_ratio,mapped,density,variant,low,high)
                                        break
                                    except ValueError as exc:
                                        if not auto or not str(exc).startswith("Only ") or extra>=16: raise
                                        extra+=1
                                guide=guide_audio(midi,sr,arranged.shape[-1]/sr)
                                mixed=arranged*.75+guide*.8
                                st.session_state.producer_result={"source":ident,"lyrics":lyrics,"language":lang,"timings":timings,"lyric_version":LYRIC_PIPELINE_VERSION,
                                    "midi":midi_bytes(midi),"arranged":wav_bytes(arranged,sr),"guide":wav_bytes(guide,sr),
                                    "mix":wav_bytes(np.clip(mixed,-1,1),sr),"mapping":mapping,"extra":extra,
                                    "bpm":bpm*tempo_ratio,"duration":len(guide)/sr,"ust":ust_text(timings,bpm*tempo_ratio)}
                            except Exception as exc: st.exception(exc)
            r=st.session_state.get("producer_result")
            if r and (r.get("lyric_version")!=LYRIC_PIPELINE_VERSION or r.get("lyrics")!=lyrics or r.get("language")!=lang or bool(r.get("direct"))!=direct):
                st.session_state.pop("producer_result",None)
                r=None
                with arrangement_tab: st.warning("Lyrics changed. Create the arrangement again in this tab.")
            if r and r["source"]==ident:
                if not direct:
                    with arrangement_tab:
                        st.success(f"Arrangement ready · {r['duration']:.1f} s · {len(r['timings'])} syllables · {r['extra']} extra repeats")
                        if lyrics!=r["lyrics"]: st.warning("Lyrics changed after generation. Generate again before exporting.")
                        st.subheader("Listen & review")
                        c1,c2,c3=st.columns(3)
                        for c,k,label in [(c1,"arranged","Backing"),(c2,"guide","Vocal melody (tone only)"),(c3,"mix","Backing + guide")]:
                            with c: st.write(label); st.audio(r[k],format="audio/wav")
                with engine_tab:
                    st.subheader("Singing synthesis · offline")
                    from neural_vocal import (find_engine,model_names,dictionary_mapping,syllable_mapping,
                        ds_project,project_bytes,render_diffsinger,launch_openutau,mix_vocal)
                    st.caption("Selected engine: "+vocal_engine+" · Change it in Source & lyrics.")
                    gain=st.slider("Vocal level",0.0,1.5,0.65,0.05) if not vocal_engine.startswith("ACE-Step") else 0.65
                    if vocal_engine=="eSpeak NG + WORLD":
                        st.caption("Robotic formant-vocoder singing; no neural voicebank needed.")
                        voice_style=st.selectbox("Voice",["Neutral","Male","Female"])
                        vibrato=st.slider("Vibrato (cents)",0,80,20)
                        executable=st.text_input("eSpeak NG executable (optional if installed)",placeholder=r"C:\Program Files\eSpeak NG\espeak-ng.exe")
                        st.markdown("[Install eSpeak NG for Windows](https://github.com/espeak-ng/espeak-ng/releases)")
                        if st.button("Synthesize sung lyrics",type="primary",key="sing"):
                            r.pop("sung",None); r.pop("sung_mix",None)
                            progress=st.progress(0.0,text="Rendering syllables...")
                            try:
                                from vocal_synth import synthesize
                                vocals,vsr=synthesize(r["timings"],r["duration"],r.get("language",lang),voice_style,executable,vibrato,
                                    progress=lambda p:progress.progress(float(p),text="Rendering syllables..."))
                                r["sung"],r["sung_mix"]=mix_vocal(r["arranged"],vocals,vsr,gain)
                                r["sung_engine"]=vocal_engine
                            except Exception as exc: st.exception(exc)
                            finally: progress.empty()
                    elif vocal_engine=="Piper + WORLD (Hungarian)":
                        from extra_vocal import piper_models,piper_sing
                        st.caption("Hungarian neural speech retuned to the generated melody. This is speech-to-singing, not a trained singing voice.")
                        root=st.text_input("Piper voice models folder",r"D:\music_maker_studio\piper-voices")
                        models=piper_models(root)
                        model=st.selectbox("Piper voice",[""]+models,format_func=lambda x:Path(x).stem if x else "Select a model")
                        if not models: st.warning("Run setup-extra-engines.ps1 to download Hungarian Piper voices.")
                        vibrato=st.slider("Piper vibrato (cents)",0,80,15)
                        if model and st.button("Render Hungarian Piper vocals",type="primary"):
                            r.pop("sung",None); r.pop("sung_mix",None)
                            progress=st.progress(0.0,text="Rendering Piper syllables...")
                            try:
                                vocals,vsr=piper_sing(r["timings"],r["duration"],model,vibrato,lambda p:progress.progress(float(p),text="Rendering Piper syllables..."))
                                r["sung"],r["sung_mix"]=mix_vocal(r["arranged"],vocals,vsr,gain)
                                r["sung_engine"]=vocal_engine
                            except Exception as exc: st.exception(exc)
                            finally: progress.empty()
                    elif vocal_engine=="ACE-Step 1.5 (local music generation)":
                        from extra_vocal import ace_inventory,ace_health,ace_initialize,ace_submit,ace_status,ace_audio,ace_progress,discover_ace_server,start_ace_server,ace_process_state,stop_managed_ace_server,ace_system_info,ace_default_cache,ace_storage_preflight,ace_clip_audio,ace_current_task,ace_running_config,stop_verified_ace_server,ace_memory_env,ace_external_host,ace_url,ACE_DEFAULT_PROFILE,ACE_DEFAULT_TEST_SECONDS,format_timecode,timecode_in_range,ace_log_tail,ace_log_history,ACE_VOCAL_BASE_MODEL,ace_supports_lego,ace_mix_vocal_stem,ace_text_encoding_error,ace_quality_profile,ACE_TRACK_NAMES,ace_supports_base_task,ace_installed_lm_models,ace_result_lyrics,ace_eta_seconds,ace_eta_label
                        st.caption("Choose whether to add a separate vocal stem or regenerate the recording. Only stem mode preserves your backing.")
                        mode_choices=["text2music","lego","cover","repaint","extend","extract","complete"]
                        if "ace_task_mode" not in st.session_state:
                            previous_mode=st.session_state.get("ace_task_mode_source" if r.get("arranged") else "ace_task_mode_text")
                            st.session_state["ace_task_mode"]=previous_mode if previous_mode in mode_choices else ("lego" if r.get("arranged") and not instrumental else "text2music")
                        selected_task=st.selectbox("Generation mode",mode_choices,key="ace_task_mode",disabled=project_busy,format_func=lambda x:{"lego":"Add vocals only · keep backing (Base model)","cover":"Cover / reinterpret entire recording","repaint":"Replace section","extend":"Extend song (experimental)","extract":"Extract a stem (Base)","complete":"Complete arrangement (Base)","text2music":"Generate new song"}[x])
                        extend_mode=selected_task=="extend"
                        task="repaint" if extend_mode else selected_task
                        missing_source=task!="text2music" and not r.get("arranged")
                        if r.get("arranged"):
                            st.success("Reference audio ready: "+(audio.name if audio else "prepared recording")+" · "+format_timecode(float(r["duration"])))
                        elif audio:
                            st.error("An uploaded file exists but has not been prepared as a reference. Turn off manual arrangement or rebuild the arrangement.")
                        else:
                            st.caption("No reference audio is currently available to the engine.")
                        incompatible_mode=(instrumental and task=="lego") or (auto_lyrics and task!="text2music")
                        if missing_source:
                            st.warning("This mode requires a reference audio file. Upload it in Source & lyrics; your selected mode will stay selected.")
                            st.button("Upload reference audio →",key="ace_upload_reference",on_click=go_to_stage,args=("producer_stage",PRODUCER_STAGES[0]))
                        if incompatible_mode:
                            st.warning("This mode is incompatible with the current Instrumental or automatic lyrics setting. Change it in Source & lyrics.")
                        if task=="lego": st.caption("Uses ACE-Step LEGO. The generated track is intended to contain vocals only, but vocal quality and isolation are not guaranteed.")
                        ace_server_tab,ace_generate_tab=st.tabs(ACE_STAGES,key="ace_stage",on_change="rerun")
                        with ace_server_tab:
                            for key,value in st.session_state.pop("_hardware_saved",{}).items():
                                if key not in st.session_state: st.session_state[key]=value
                            external=bool(ace_external_host()) or os.environ.get("MUSIC_DEPLOY_MODE")=="1"
                            st.subheader("1 · Server & model")
                            if not external:
                                st.button("Restore safe defaults",key="ace_safe_defaults",on_click=restore_safe_ace_defaults,help="CPU only, FP32, no Flash Attention or compilation, 10-second test. Prepare & continue applies these settings.")
                            with st.expander("Hardware & precision",expanded=not external):
                                if external: st.caption("Hardware settings are managed by the deployed ACE-Step service; local selections do not change it.")
                                st.markdown("#### Hardware & precision")
                                profile=st.selectbox("Memory preset",[ACE_DEFAULT_PROFILE,"low_vram","balanced","performance"],format_func=lambda x:{"low_vram":"GPU low VRAM (FP32)","balanced":"Balanced","performance":"GPU performance","cpu":"Safe default · CPU only"}[x],key="ace_memory_profile")
                                defaults=ace_memory_env(profile)
                                h1,h2=st.columns(2)
                                with h1:
                                    devices=["auto","cuda","cpu"]
                                    device=st.selectbox("Compute device",devices,index=devices.index(defaults["ACESTEP_DEVICE"]),format_func=lambda x:{"auto":"Auto (detect GPU)","cuda":"NVIDIA GPU / CUDA","cpu":"CPU only"}[x],key="ace_device_"+profile)
                                with h2:
                                    precision_options=["float32","auto"] if device=="cpu" else ["float32","auto","float16"]
                                    precision=st.selectbox("Numerical precision",precision_options,format_func=lambda x:{"float32":"FP32 (recommended for GTX 16 series)","auto":"Automatic","float16":"FP16 (risk of overflow on GTX 16)"}[x],key="ace_precision_"+profile+"_"+device)
                                m1,m2=st.columns(2)
                                with m1:
                                    offload=st.checkbox("CPU offload (VAE / text encoder)",value=defaults["ACESTEP_OFFLOAD_TO_CPU"]=="true",disabled=device=="cpu",key="ace_manual_offload_"+profile)
                                    dit_offload=st.checkbox("CPU offload (DiT music model)",value=defaults["ACESTEP_OFFLOAD_DIT_TO_CPU"]=="true",disabled=device=="cpu",key="ace_manual_dit_"+profile)
                                with m2:
                                    flash=st.checkbox("Flash Attention",value=defaults["ACESTEP_USE_FLASH_ATTENTION"]=="true",disabled=device=="cpu",key="ace_manual_flash_"+profile)
                                    compile_model=st.checkbox("Compile model",value=False,key="ace_manual_compile_"+profile)
                                manual={"device":device,"offload":offload,"dit_offload":dit_offload,"flash":flash,"compile":compile_model}
                                desired=ace_memory_env(profile,precision,manual)
                                if precision=="float16": st.warning("FP16 previously produced NaN latents on your GTX 1660 Ti. FP32 is recommended.")
                                st.caption("Safe default uses CPU and FP32 to avoid CUDA/FP16 failures. It may be slow and needs sufficient RAM. Prepare & continue applies changed settings.")
                            with st.expander("Advanced server settings",expanded=False):
                                ace_folder=st.text_input("ACE-Step installation folder",os.environ.get("MUSIC_ACE_DIR",r"D:\music_maker_studio\ACE-Step-1.5" if os.name=="nt" else "/opt/ACE-Step-1.5"),key="ace_install_folder",disabled=external)
                                cache_root=st.text_input("ACE-Step cache and temporary files",ace_default_cache(),key="ace_cache_root",disabled=external)
                                st.json(desired)
                            try:
                                disk_rows=ace_storage_preflight(cache_root,ace_folder)
                                disk_ok=all(row["ok"] for row in disk_rows)
                                disk_cols=st.columns(len(disk_rows))
                                for col,disk in zip(disk_cols,disk_rows):
                                    with col:
                                        free=disk["free_gb"]
                                        st.metric(disk["location"],f"{free:.1f} GB" if free is not None else "Unavailable")
                                if not disk_ok:
                                    st.error("Insufficient free disk space. Start, model initialization and new generation are disabled until space is available. The safety minimums are 2 GiB on the system/installation drive and 5 GiB at the cache location; downloading models can require much more.")
                                with st.expander("Disk safety details"):
                                    st.dataframe(pd.DataFrame(disk_rows),hide_index=True)
                                    st.caption("Cache path applies only after restarting ACE-Step. Model weights may also be stored in its installation folder.")
                            except Exception as exc:
                                disk_ok=False
                                st.error("Disk space check failed: "+str(exc))
                            with st.expander("Manual server control & diagnostics"):
                                launch_col,check_col,stop_col,restart_col=st.columns(4)
                                with launch_col:
                                    launch=st.button("▶ Start ACE-Step server",key="ace_start_server",use_container_width=True,disabled=bool(yue2.active_job()) or not disk_ok or external)
                                with check_col:
                                    check=st.button("Check ACE-Step server",key="ace_check_server",use_container_width=True)
                                with stop_col:
                                    stop=st.button("Stop ACE-Step",key="ace_stop_server",use_container_width=True,disabled=external,help="Stops the managed or verified ACE-Step process. Running generation will be interrupted.")
                                with restart_col:
                                    restart=st.button("Apply & restart ACE-Step",key="ace_apply_restart",use_container_width=True,disabled=bool(yue2.active_job()) or not disk_ok or external,help="Stops the verified ACE-Step process and interrupts any running generation, then applies these settings.")
                            if stop:
                                try:
                                    stopped=stop_managed_ace_server()
                                    if stopped:
                                        st.success("Stopped ACE-Step on port(s) "+", ".join(map(str,stopped)))
                                        for key in ("ace_ready","ace_models_port","ace_inventory","ace_lm_session"): r.pop(key,None)
                                    else:
                                        found=discover_ace_server()
                                        if found is None: st.info("No responding ACE-Step server found.")
                                        else:
                                            stop_verified_ace_server(found,ace_folder)
                                            stopped=[found]
                                            st.success(f"Stopped verified ACE-Step on port {found}.")
                                    current_job=r.get("ace_task")
                                    if current_job and current_job.get("port") in stopped and current_job.get("terminal") is None:
                                        current_job.update(terminal="cancelled",finished_at=time.time())
                                        persist_attempt("cancelled",current_job)
                                    for key in ("ace_ready","ace_models_port","ace_inventory","ace_lm_session"): r.pop(key,None)
                                except Exception as exc: st.error(str(exc))
                            with st.expander("System diagnostics"):
                                if st.button("Check RAM, VRAM and disk space",key="ace_diagnostics"):
                                    try: st.json(ace_system_info(cache_root))
                                    except Exception as exc: st.warning(str(exc))
                            if launch or restart:
                                try:
                                    if restart:
                                        found=discover_ace_server()
                                        stopped=stop_managed_ace_server()
                                        if found is not None and found not in stopped:
                                            stop_verified_ace_server(found,ace_folder)
                                        if r.get("ace_task") and r["ace_task"].get("terminal") is None:
                                            r["ace_task"].update(terminal="cancelled",finished_at=time.time())
                                            persist_attempt("cancelled",r["ace_task"])
                                        for key in ("ace_ready","ace_models","ace_models_port","ace_inventory"): r.pop(key,None)
                                    info=start_ace_server(ace_folder,profile,cache_root,precision,manual)
                                    if info["state"]=="running": st.success(f'Found running ACE-Step on port {info["port"]}. Existing server settings are unchanged.')
                                    else: st.info(f'ACE-Step starting on port {info["port"]}. First launch may load/download models.')
                                except Exception as exc: st.error(str(exc))
                            port=discover_ace_server()
                            needs_restart=False
                            r["ace_ready"]=False
                            if port is not None:
                                st.success("ACE-Step connected: "+ace_url(port))
                                try:
                                    running=ace_running_config(port,ace_folder) if not external else None
                                    if running and running.get("settings"):
                                        current=running["settings"]
                                        mismatch=[key for key,value in current.items() if value is None or value.lower()!=desired[key].lower()]
                                        if not running.get("hf_home") or Path(running["hf_home"]).resolve()!= (Path(cache_root).expanduser().resolve()/"huggingface"):
                                            mismatch.append("Cache path")
                                        needs_restart=bool(mismatch)
                                        if mismatch: st.warning("Prepare & continue will apply changed or unverified settings: "+", ".join(mismatch))
                                        if any(value is None for value in current.values()): st.caption("Some settings of the running server are not verifiable; restart to apply your selections.")
                                        with st.expander(f"Running process configuration (PID {running['pid']})"):
                                            st.json({**current,"HF_HOME":running.get("hf_home")})
                                            st.caption("Process environment only; actual tensor dtype is confirmed by the server initialization log.")
                                    elif external: st.caption("Hardware configuration is managed by the deployed ACE-Step service.")
                                    else:
                                        needs_restart=True
                                        st.info("Running settings cannot be verified. Prepare & continue will attempt to restart the verified server.")
                                except Exception as exc: st.caption("Running process configuration unavailable: "+str(exc))
                                try:
                                    health=ace_health(port)
                                    r["ace_ready"]=health.get("models_initialized")
                                    if check or launch or r.get("ace_models_port")!=port or not r.get("ace_models"):
                                        inventory=ace_inventory(port)
                                        r["ace_models"]=[m["name"] for m in inventory["models"] if m.get("name")]
                                        r["ace_models_port"]=port
                                        r["ace_inventory"]=inventory
                                    if r["ace_ready"] is False:
                                        st.info("Model initialization is required. Prepare & continue loads the selected model.")
                                    elif not r.get("ace_models"):
                                        st.info("No models listed. Check initialization or use Server default.")
                                except Exception as exc: st.warning("Model status unavailable: "+str(exc))
                            else:
                                state=ace_process_state()
                                if state and state["state"]=="starting":
                                    st.info(f'ACE-Step process is running (PID {state["pid"]}, port {state["port"]}); waiting for the API. Prepare & continue waits for readiness.')
                                elif state and state["state"]=="exited":
                                    st.error(f'ACE-Step exited with code {state["exit_code"]}. See the server log.')
                                else: st.caption("ACE-Step service unavailable. Contact the deployment operator." if external else "No ACE-Step API detected. Prepare & continue starts it.")
                                if state:
                                    st.caption("Server log: "+state["log"])
                                    with st.expander("ACE-Step startup log"):
                                        try:
                                            with open(state["log"],"rb") as logfile:
                                                logfile.seek(0,2)
                                                logfile.seek(max(0,logfile.tell()-16000))
                                                st.code(logfile.read().decode("utf-8",errors="replace"))
                                        except OSError as exc: st.warning(str(exc))
                            available=r.get("ace_models",[])
                            if not external:
                                checkpoint_root=Path(ace_folder).expanduser()/"checkpoints"
                                if checkpoint_root.is_dir():
                                    available=list(dict.fromkeys(available+[p.name for p in checkpoint_root.glob("acestep-v15*") if p.is_dir() and (p/"config.json").is_file()]))
                            if task in ("lego","extract","complete"):
                                model_options=list(dict.fromkeys([ACE_VOCAL_BASE_MODEL]+[m for m in available if ace_supports_base_task(m,task,r.get("ace_inventory"))]))
                                model=st.selectbox("ACE-Step vocal model",model_options,key="ace_lego_model")
                                st.caption("This task requires a Base model. First initialization may download additional weights.")
                            else:
                                model=st.selectbox("ACE-Step model",[""]+available,format_func=lambda x:x or "Server default",key="ace_general_model")
                            if task in ("lego","extract","complete") and r.get("ace_ready") and not ace_supports_base_task(model,task,r.get("ace_inventory")):
                                st.warning("The selected model does not advertise support for this task.")
                            lm_model=None
                            if auto_lyrics:
                                local_lms=ace_installed_lm_models(ace_folder) if not external else []
                                if local_lms:
                                    lm_model=st.selectbox("Installed lyrics language model",local_lms,key="ace_lyrics_lm")
                                else:
                                    st.warning("No installed ACE-Step language model found. Description mode needs an ACE 5Hz LM checkpoint. No model will be downloaded automatically.")
                            def prepare_render_server(port,needs_restart):
                                with st.status("Preparing ACE-Step...",expanded=True) as status:
                                    if needs_restart and not external:
                                        status.write("Applying selected hardware settings...")
                                        stopped=stop_managed_ace_server()
                                        if port is not None and port not in stopped: stop_verified_ace_server(port,ace_folder)
                                        port=None
                                    if port is None:
                                        if external: raise RuntimeError("External ACE-Step is unavailable.")
                                        status.write("Starting ACE-Step...")
                                        info=start_ace_server(ace_folder,profile,cache_root,precision,manual)
                                        deadline=time.monotonic()+120
                                        while time.monotonic()<deadline:
                                            try:
                                                ace_health(info["port"],timeout=2)
                                                port=info["port"]
                                                break
                                            except Exception:
                                                state=ace_process_state()
                                                if state and state["state"]=="exited": raise RuntimeError("ACE-Step exited. See diagnostics.")
                                                time.sleep(2)
                                        if port is None: raise RuntimeError("Server startup timed out. Check diagnostics.")
                                    status.write("Checking model readiness...")
                                    health=ace_health(port)
                                    inventory=ace_inventory(port)
                                    loaded=any(m.get("name")==model and m.get("is_loaded") for m in inventory["models"])
                                    if health.get("models_initialized") is not True or (model and not loaded) or auto_lyrics:
                                        status.write("Initializing model; first use may download weights...")
                                        initialized=ace_initialize(port,model,lm_model=lm_model)
                                        if auto_lyrics:
                                            if not initialized.get("llm_initialized"): raise RuntimeError("ACE-Step language model did not report readiness.")
                                            process=ace_running_config(port,ace_folder)
                                            r["ace_lm_session"]=(port,process.get("pid") if process else None,lm_model)
                                    else: initialized={"loaded_model":model or "Server default"}
                                    status.update(label="Model preparation completed",state="complete")
                                    inventory=ace_inventory(port)
                                    r["ace_models"]=[m["name"] for m in inventory["models"] if m.get("name")]
                                    r["ace_models_port"]=port
                                    r["ace_inventory"]=inventory
                                    r["ace_ready"]=ace_health(port).get("models_initialized")
                                if r.get("ace_ready") is not True: raise RuntimeError("Model did not report readiness.")
                                if model and not any(m.get("name")==model and m.get("is_loaded") for m in r["ace_inventory"]["models"]):
                                    raise RuntimeError("The selected model did not report readiness.")
                                return port
                            if st.button("Prepare & continue →",type="primary",disabled=bool(yue2.active_job()) or missing_source or incompatible_mode or not disk_ok or (external and port is None) or (auto_lyrics and not lm_model) or bool(r.get("ace_task") and not r["ace_task"].get("terminal")),key="ace_init_model"):
                                try:
                                    port=prepare_render_server(port,needs_restart)
                                    advance_stage("ace_stage",ACE_STAGES[1])
                                except Exception as exc:
                                    r["ace_ready"]=False
                                    st.error("Model initialization failed: "+str(exc))
                                    state=ace_process_state()
                                    if state: st.caption("Inspect server log: "+state["log"])
                                    st.info("A connection reset can mean the server exited. Check diagnostics/log, stop the managed server, and launch with a lower-memory profile.")
                            if port is not None and r.get("ace_ready") is False:
                                st.caption("Prepare & continue initializes the model.")
                            stage_navigation("ace_stage",ACE_STAGES,0,show_next=False)
                        with ace_generate_tab:
                            st.subheader("2 · Create music")
                            tracks=[]
                            if task=="extract":
                                tracks=[st.selectbox("Stem to isolate",ACE_TRACK_NAMES,key="ace_extract_track")]
                                st.info("Extracts one stem per generation. Separation may contain artifacts.")
                            elif task=="complete":
                                tracks=st.multiselect("Instruments to add",ACE_TRACK_NAMES,default=["drums","bass","guitar"],key="ace_complete_tracks")
                                st.info("Completes the arrangement with selected instruments; does not extend song duration.")
                            if task=="lego":
                                st.info("Vocal stem mode · backing is not regenerated.")
                                strength=1.
                            else:
                                strength=st.slider("Source audio influence",0.,1.,1.,.05,key="ace_source_strength",disabled=task=="text2music")
                                if task=="cover": st.warning("Cover can change riffs, drums, tempo and arrangement even at maximum source influence.")
                            if "ace_prompt_review" not in st.session_state:
                                st.session_state["ace_prompt_review"]=st.session_state.get("ace_prompt","")
                            style_text=st.text_area("Musical style / vocal instructions",key="ace_prompt_review",height=100,placeholder="Genre, mood, vocal technique...",on_change=sync_style,args=("ace_prompt_review","ace_prompt"))
                            prompt=style_text.strip()
                            if task=="lego":
                                prompt=(prompt+"; " if prompt else "")+"Isolated lead vocals only, sung in the specified lyric language, following the rhythm and harmony of the source recording. No new instruments or backing accompaniment."
                            elif not prompt:
                                prompt="Preserve the musical style and instrumentation of the reference recording, expressive sung vocals" if task!="text2music" else "Expressive vocals, melodic song arrangement"
                            if instrumental and task!="extract": prompt=(prompt+"; " if prompt else "")+"Instrumental music, no vocals or sung lyrics."
                            st.caption("Synced with Source & lyrics. In vocal-only mode, ACE-Step also receives an instruction to preserve the backing and generate isolated vocals.")
                            length_options=["Compatibility test (10 s)","Quick test (30 s)","Custom duration"]+(["Full arrangement"] if task!="text2music" else ["Song draft (60 s)"])
                            length_key="ace_length_mode" if task!="text2music" else "ace_text_length_mode"
                            length_mode="Extend" if extend_mode else st.radio("Generation length",length_options,index=0 if task!="text2music" else 1,horizontal=True,key=length_key)
                            extension_seconds=st.slider("Add seconds",10,90,30,5,key="ace_extend_length") if extend_mode else 0
                            if extend_mode: st.info("Experimental: repaint a silent continuation after the last 30 seconds; append only the newly generated tail to the original recording.")
                            source_duration=float(r["duration"]) if r.get("arranged") else 0.
                            # Test mode cuts the actual input, not only the API duration hint.
                            source_limit=min(600.,source_duration) if task!="text2music" else 600.
                            validation_issues=[]
                            valid_length=source_limit>=10.
                            import math
                            source_limit=math.floor(source_limit*1000)/1000
                            target_duration=source_limit
                            clip_start=0.
                            if extend_mode:
                                target_duration=min(30.,source_duration)+extension_seconds
                                valid_length=source_duration>=1.
                            elif valid_length:
                                if length_mode=="Compatibility test (10 s)": target_duration=min(ACE_DEFAULT_TEST_SECONDS,source_limit)
                                elif length_mode=="Quick test (30 s)": target_duration=min(30.,source_limit)
                                elif length_mode=="Song draft (60 s)": target_duration=min(60.,source_limit)
                                elif length_mode=="Custom duration":
                                    duration_text=st.text_input("Duration (MM:SS.mmm)",value=format_timecode(min(30.,source_limit)),key="ace_custom_timecode_"+str(source_limit),help="Minutes:seconds.milliseconds. Example: 01:23.456")
                                    try: target_duration=timecode_in_range(duration_text,10.,source_limit)
                                    except ValueError as exc:
                                        valid_length=False
                                        validation_issues.append("Duration: "+str(exc))
                                        target_duration=min(30.,source_limit)
                                        st.error(str(exc))
                                elif length_mode=="Full arrangement": target_duration=min(600.,source_duration)
                                if task!="text2music" and length_mode!="Full arrangement" and source_duration-target_duration>=.001:
                                    max_start=math.floor(max(0.,source_duration-target_duration)*1000)/1000
                                    clip_text=st.text_input("Source excerpt starts at (MM:SS.mmm)",value="00:00.000",key="ace_clip_timecode_"+r["source"],help="Minutes:seconds.milliseconds; latest start: "+format_timecode(max_start))
                                    try: clip_start=timecode_in_range(clip_text,0.,max_start)
                                    except ValueError as exc:
                                        valid_length=False
                                        validation_issues.append("Source excerpt: "+str(exc))
                                        st.error(str(exc))
                            else:
                                validation_issues.append("Source audio must be at least 10 seconds long.")
                                st.warning("ACE-Step requires at least 10 seconds of source audio.")
                            if source_duration>600. and length_mode=="Full arrangement":
                                st.warning("ACE-Step is limited to 600 seconds. The source will be cropped.")
                            st.caption("Requested generation: "+format_timecode(target_duration)+(" · Source excerpt: "+format_timecode(clip_start)+"–"+format_timecode(clip_start+target_duration) if task!="text2music" else ""))
                            selected_lyrics=r["lyrics"]
                            if not extend_mode and task!="text2music" and length_mode!="Full arrangement" and not r.get("direct"):
                                matching=set(int(t["line"]) for t in r["timings"] if float(t["start"])<clip_start+target_duration and float(t["end"])>clip_start)
                                raw_lines=[line for line in r["lyrics"].splitlines() if lyric_lines(line,r["language"])]
                                suggested="\n".join(line for i,line in enumerate(raw_lines,1) if i in matching)
                                if not suggested: suggested="\n".join(raw_lines[:2 if length_mode=="Compatibility test (10 s)" else 4])
                                if length_mode=="Compatibility test (10 s)": suggested="\n".join(suggested.splitlines()[:2])
                                lyric_key=hashlib.sha256((r["lyrics"]+str(clip_start)+str(target_duration)).encode()).hexdigest()[:16]
                                selected_lyrics=st.text_area("Lyrics for this test (editable)",value=suggested,height=100,key="ace_test_lyrics_"+lyric_key)
                                st.caption("Suggested lines follow the approximate guide timing. Edit for the selected excerpt; original lyrics are unchanged.")
                            elif not extend_mode and task!="text2music" and length_mode!="Full arrangement" and r.get("direct"):
                                excerpt_key=hashlib.sha256((r["lyrics"]+str(clip_start)+str(target_duration)).encode()).hexdigest()[:16]
                                selected_lyrics=st.text_area("Lyrics for selected excerpt (editable)",value=r["lyrics"],height=120,key="ace_direct_excerpt_"+excerpt_key)
                                st.caption("Select the lines you want sung in this excerpt. The original lyrics and section tags are not automatically truncated.")
                            if extend_mode and not instrumental:
                                selected_lyrics=st.text_area("Lyrics for continuation",value=r["lyrics"],height=100,key="ace_extend_lyrics")
                            if instrumental or task=="extract": selected_lyrics="[Instrumental]" if instrumental else ""
                            sample_query=None
                            if auto_lyrics:
                                sample_query=r["lyrics"].strip()+"; lyrics language: "+("Hungarian" if r["language"]=="hu" else "English")+(("; musical style: "+style_text.strip()) if style_text.strip() else "")
                                selected_lyrics=""
                                process=ace_running_config(port,ace_folder) if port is not None and not external else None
                                lm_ready=bool(process and lm_model and r.get("ace_lm_session")== (port,process.get("pid"),lm_model))
                                if not lm_ready:
                                    if not lm_model:
                                        valid_length=False
                                        validation_issues.append("No installed ACE-Step language model for automatic lyrics.")
                                    st.info("Generate will initialize the installed language model if needed.")
                            if not selected_lyrics.strip() and not auto_lyrics and task not in ("cover","extract","complete"):
                                valid_length=False
                                validation_issues.append("Enter lyrics or enable Instrumental.")
                            if auto_lyrics and not r["lyrics"].strip():
                                valid_length=False
                                validation_issues.append("Enter a song description.")
                            if missing_source:
                                valid_length=False
                                validation_issues.append("This generation mode requires source audio.")
                            if incompatible_mode:
                                valid_length=False
                                validation_issues.append("Change the Instrumental or automatic lyrics setting to match this mode.")
                            if task=="complete" and not tracks:
                                valid_length=False
                                validation_issues.append("Select at least one instrument.")
                            for label,value in (("Lyrics",selected_lyrics),("Style",prompt)):
                                issue=ace_text_encoding_error(value)
                                if issue:
                                    valid_length=False
                                    validation_issues.append(f"{label}: {issue}")
                                    st.error(f"{label}: {issue}")
                            with st.expander("Exact lyrics sent to ACE-Step",expanded=False):
                                st.text(selected_lyrics)
                                st.caption("Original Unicode text before API transport. Internal model logs may include token markers.")
                            if target_duration<=30 and len(lyric_lines(selected_lyrics,r["language"]))>6:
                                st.warning("A short generation may not fit all these lines. Use a short excerpt or a longer duration; lyrics are not silently shortened.")
                            effective_model=model or (r.get("ace_inventory") or {}).get("default_model") or ""
                            quality=st.selectbox("Generation quality",["Preview","Balanced","Studio"],index=1,key="ace_quality_profile",help="Preview: fast test. Balanced: practical local draft. Studio: slower quality-oriented sampling; not equivalent to Suno.")
                            preset=ace_quality_profile(effective_model,task,quality)
                            st.caption(f"{preset['steps']} sampling steps · shift {preset['shift']}"+(" · adaptive guidance" if preset["use_adg"] else ""))
                            if quality=="Studio" and profile=="cpu":
                                st.warning("Studio mode on CPU can take tens of minutes or exceed the server deadline. Start with a short excerpt.")
                            start,end=0.,-1.
                            with st.expander("Advanced generation settings"):
                                manual_bpm=st.checkbox("Specify BPM",value=False,key="ace_bpm_override")
                                bpm_input=st.number_input("BPM",min_value=30,max_value=300,value=int(round(r.get("bpm") or 120)),disabled=not manual_bpm,key="ace_bpm_input")
                                seed_fixed=st.checkbox("Use a fixed seed",value=False,key="ace_seed_fixed")
                                seed=st.number_input("Seed",min_value=0,max_value=2147483647,value=42,disabled=not seed_fixed,key="ace_seed")
                                manual_quality=st.checkbox("Override quality preset",key="ace_override_quality")
                                base_model=task=="lego" or "base" in str(effective_model).lower()
                                turbo="turbo" in str(effective_model).lower()
                                steps=preset["steps"]
                                guidance=preset["guidance"]
                                shift=preset["shift"]
                                infer_method=preset["infer_method"]
                                use_adg=preset["use_adg"]
                                if manual_quality:
                                    steps=st.slider("Inference steps",1 if turbo else 10,100,preset["steps"],key="ace_custom_steps_"+quality+str(turbo))
                                    if not turbo:
                                        guidance=st.slider("Prompt guidance",1.,15.,float(guidance or 7.),.5,key="ace_custom_guidance_"+quality)
                                        shift=st.slider("Timestep shift",1.,5.,float(shift),.5,key="ace_custom_shift_"+quality)
                                        infer_method=st.selectbox("Sampling method",["ode","sde"],key="ace_sampling_method")
                                        if base_model:
                                            use_adg=st.checkbox("Adaptive Dual Guidance (slower)",value=use_adg,key="ace_adg_"+quality)
                                if task=="repaint" and not extend_mode:
                                    start_text=st.text_input("Repaint start (MM:SS.mmm)",value="00:00.000",key="ace_repaint_start_timecode")
                                    end_text=st.text_input("Repaint end (MM:SS.mmm)",value="",placeholder="End of excerpt",key="ace_repaint_end_timecode",help="Leave empty to use the end of the selected excerpt.")
                                    try:
                                        start=timecode_in_range(start_text,0.,max(0.,target_duration-.001))
                                        end=timecode_in_range(end_text,0.,target_duration) if end_text.strip() else -1.
                                        if end!=-1 and end<=start: raise ValueError("Repaint end must be after its start.")
                                    except ValueError as exc:
                                        valid_length=False
                                        validation_issues.append("Replace section: "+str(exc))
                                        st.error(str(exc))
                            if task in ("lego","extract","complete"):
                                loaded_lego=any(item.get("name")==model and item.get("is_loaded") for item in (r.get("ace_inventory") or {}).get("models",[])) and ace_supports_base_task(model,task,r.get("ace_inventory"))
                                if not loaded_lego: st.info("Generate will initialize the selected Base model if needed.")
                            else: loaded_lego=not model or any(item.get("name")==model and item.get("is_loaded") for item in (r.get("ace_inventory") or {}).get("models",[]))
                            if not loaded_lego and task!="lego": st.info("Generate will load the selected local model if needed.")
                            existing=r.get("ace_task")
                            active=bool(existing and existing.get("terminal") is None and not r.get("ace_song"))
                            if not external: st.caption("Local inference timeout: 2 hours. Slow hardware may still require shorter previews.")
                            if not HOSTED and not external:
                                if st.button("Save project draft",key="save_project_draft",disabled=active):
                                    try:
                                        persist_project_snapshot(audio,r)
                                        st.success("Project saved to Library.")
                                    except Exception as exc: st.error("Project save failed: "+str(exc))
                            render_col,cancel_col=st.columns([3,1])
                            can_cancel=bool(existing and existing.get("id") and existing.get("terminal") not in ("success","cancelled") and not external)
                            cancel_col.button("■ Cancel render",key="ace_generate_cancel",on_click=cancel_export_generation,args=((existing or {}).get("id"),),disabled=not can_cancel,use_container_width=True,help="Stops the verified local ACE-Step server and its current render. Completed versions remain available. The next Generate click starts the server if needed.")
                            if existing and existing.get("stop_error"): st.error(existing["stop_error"])
                            blockers=list(validation_issues)
                            if yue2.active_job(): blockers.append("YuE2 is currently rendering. Wait or cancel it first.")
                            if active: blockers.append("A render is already running. Click Cancel render or Reset render first.")
                            if not disk_ok: blockers.append("Insufficient disk space or failed disk check. See Server & hardware for the exact drive.")
                            if external and (port is None or r.get("ace_ready") is not True or not loaded_lego):
                                blockers.append("The external server or selected model is not ready.")
                            if not valid_length and not validation_issues:
                                blockers.append("Invalid generation duration or source audio.")
                            if blockers:
                                st.warning("Cannot start render:\n\n"+"\n".join("- "+reason for reason in dict.fromkeys(blockers)))
                            else:
                                st.caption("Ready to render. The local server and model start automatically if needed.")
                            if render_col.button("▶ Generate song with ACE-Step",key="ace_generate_song",type="primary",use_container_width=True,disabled=bool(blockers)):
                                attempt_project=None
                                try:
                                    if not HOSTED and not external:
                                        attempt_project=persist_project_snapshot(audio,r,"preparing",{"model":effective_model,"task_type":selected_task,"duration":target_duration,"steps":steps,"quality":quality})
                                    with st.spinner("Submitting audio and lyrics to ACE-Step..."):
                                        if not all(row["ok"] for row in ace_storage_preflight(cache_root,ace_folder)): raise RuntimeError("Not enough disk space for generation.")
                                        if not external:
                                            # Retry after an error may still have a live diffusion thread. Restart the verified server.
                                            if existing and existing.get("terminal") in ("failed","abandoned") and port==existing.get("port"):
                                                from extra_vocal import ace_stop_generation_server
                                                ace_stop_generation_server(port,existing.get("server_folder") or ace_folder)
                                                existing.update(terminal="cancelled",finished_at=time.time())
                                                port=None
                                            port=prepare_render_server(port,needs_restart)
                                            if not model and not manual_quality:
                                                effective_model=(r.get("ace_inventory") or {}).get("default_model") or effective_model
                                                preset=ace_quality_profile(effective_model,task,quality)
                                                steps,guidance,shift,infer_method,use_adg=(preset[k] for k in ("steps","guidance","shift","infer_method","use_adg"))
                                        backing=r["arranged"]
                                        actual_duration=target_duration
                                        if extend_mode:
                                            backing,start,actual_duration=prepare_extension(backing,extension_seconds)
                                            end=-1.
                                        elif task!="text2music" and (clip_start>0 or target_duration<source_duration):
                                            backing,actual_duration=ace_clip_audio(backing,clip_start,target_duration)
                                        task_id=ace_submit(port,backing,selected_lyrics,r["language"],prompt,task,actual_duration,bpm_input if manual_bpm else None,model,strength,steps,start,end,seed=seed if seed_fixed else None,guidance=guidance,shift=shift,infer_method=infer_method,use_adg=use_adg,instrumental=instrumental and task!="extract",tracks=tracks,sample_query=sample_query)
                                    r["ace_task"]={"port":port,"id":task_id,"submitted_at":time.time(),"duration":actual_duration,"clip_start":clip_start,"mode":length_mode,"task_type":selected_task,"model":effective_model,"seed":int(seed) if seed_fixed else None,"style":style_text,"lyrics":selected_lyrics,"steps":steps,"quality":quality,"guidance":guidance,"shift":shift,"strength":strength,"bpm":bpm_input if manual_bpm else None,"server_folder":ace_folder,"tracks":tracks,"auto_lyrics":auto_lyrics,"project_id":attempt_project}
                                    if extend_mode:
                                        r["ace_task"].update(extension_seconds=extension_seconds,extension_context=start)
                                    if task=="lego": r["ace_task"]["backing"]=backing
                                    for key in ("ace_song","ace_vocals","ace_stem_backing","ace_raw_vocals","studio_mix","mastered","encoded_audio","generated_lyrics"): r.pop(key,None)
                                    persist_attempt("rendering",r["ace_task"])
                                    advance_stage("producer_stage",PRODUCER_STAGES[3])
                                except Exception as exc:
                                    if attempt_project:
                                        failed={"project_id":attempt_project,"error":str(exc),"model":effective_model,"task_type":selected_task,"duration":target_duration,"steps":steps,"quality":quality,"server_folder":ace_folder,"port":port}
                                        # Only terminate local compute once the project was safely persisted.
                                        fail_render(r,failed,cache_root,ace_folder)
                                    st.exception(exc)
                            if r.get("ace_task"):
                                job=r["ace_task"]
                                job.setdefault("submitted_at",time.time())
                                @st.fragment(run_every=3 if active else None)
                                def ace_live_status(expected_id):
                                    result=st.session_state.get("producer_result")
                                    job=ace_current_task(result,expected_id)
                                    if job is None:
                                        st.rerun()
                                        return
                                    job.setdefault("submitted_at",time.time())
                                    def show_activity():
                                        local=ace_log_tail(job["port"],cache_root,10)
                                        history=job.get("log_history",[])
                                        lines=local or history
                                        with st.expander("Latest server activity · last 10 lines",expanded=True):
                                            if lines:
                                                st.code("\n".join(lines),language="text")
                                                st.caption("Local server log" if local else "API activity history")
                                            else:
                                                st.caption("No meaningful server log lines available yet.")
                                            if len(lines)<5:
                                                st.caption("Fewer than five lines are currently available; new messages appear automatically.")
                                    with st.container(border=True):
                                        st.markdown("#### Generation status")
                                        elapsed=max(0,int(job.get("finished_at",time.time())-job["submitted_at"]))
                                        mins,secs=divmod(elapsed,60)
                                        c1,c2,c3=st.columns(3)
                                        with c1: st.metric("Elapsed",f"{mins:02d}:{secs:02d}")
                                        with c2:
                                            eta_slot=st.empty()
                                            terminal=job.get("terminal")
                                            if terminal=="success": eta_slot.metric("Estimated remaining","0 min")
                                            elif terminal: eta_slot.metric("Estimated remaining","—")
                                            else: eta_slot.metric("Estimated remaining","Estimating…")
                                        with c3: st.metric("Server",f":{job['port']}")
                                        if job.get("terminal")=="success":
                                            st.progress(1.0,text="100% · Completed")
                                            st.success("Your song is ready in the Export tab.")
                                            show_activity()
                                            return
                                        if job.get("terminal")=="failed":
                                            st.error("Generation failed: "+job.get("error","Unknown error"))
                                            if job.get("auto_stopped"):
                                                cleaned=job.get("cleanup",{})
                                                st.info(f'Server stopped automatically. Unsaved history cleared; {cleaned.get("bytes",0)/1024**2:.1f} MiB of temporary files removed. Project settings remain in Library.')
                                            if job.get("cleanup_error"): st.warning("Automatic cleanup incomplete: "+job["cleanup_error"])
                                            show_activity()
                                            if job.get("server_log"):
                                                with st.expander("ACE-Step server log",expanded=True): st.code(job["server_log"])
                                            diagnostic=(job.get("error","")+job.get("server_log","")).lower()
                                            if "timed out" in diagnostic or "exceeded 600s timeout" in diagnostic:
                                                st.warning("The generation exceeded the server deadline. Its compute thread may still be running. Use Apply & restart ACE-Step before retrying. Normal local launches now allow up to 2 hours; the 10-second test or fewer inference steps can reduce runtime.")
                                            if "nan or inf" in (job.get("error","")+job.get("server_log","")).lower():
                                                st.warning("Numerical overflow. Open Server & hardware, select FP32, then Prepare & continue. If GPU memory is insufficient, select CPU only.")
                                            return
                                        if job.get("terminal")=="cancelled":
                                            st.warning("Generation stopped. Return to Create music and click Generate to restart the server and render.")
                                            show_activity()
                                            return
                                        if job.get("terminal")=="abandoned":
                                            st.warning("Monitoring stopped. The local server may still be processing this task.")
                                            show_activity()
                                            return
                                        if external and st.button("Stop monitoring (does not cancel server task)",key="ace_abandon"):
                                            job["terminal"]="abandoned"
                                            job["finished_at"]=time.time()
                                            persist_attempt("interrupted",job)
                                            st.rerun()
                                        st.caption("Automatically checks the task every 3 seconds.")
                                        st.caption("Task ID: "+job["id"])
                                        if job.get("duration") is not None: st.caption(f'Requested length: {job["duration"]:.1f} s · {job.get("mode","")} ')
                                        try:
                                            row=ace_status(job["port"],job["id"])
                                            p=ace_progress(row)
                                            if ace_current_task(st.session_state.get("producer_result"),expected_id) is not job:
                                                st.rerun()
                                                return
                                            job["last_contact"]=time.time()
                                            job["last_progress"]=p
                                            remaining=ace_eta_seconds(job,p,job["last_contact"])
                                            if p["status"]==0 and "queued" in p["stage"].lower():
                                                eta_slot.metric("Estimated remaining","Queued")
                                            else:
                                                eta_slot.metric("Estimated remaining",ace_eta_label(remaining))
                                            if remaining is not None and p["status"]==0:
                                                st.caption("Estimated from observed render progress; time may change during audio decoding.")
                                            job["log_history"]=ace_log_history(job.get("log_history"),p["log"],10)
                                            if p["status"]==1:
                                                with st.spinner("Downloading completed audio from the local server..."):
                                                    audio_result=ace_audio(job["port"],row)
                                                current=st.session_state.get("producer_result")
                                                if ace_current_task(current,expected_id) is not job:
                                                    st.rerun()
                                                    return
                                                if job.get("task_type")=="lego":
                                                    vocal_stem,mix=ace_mix_vocal_stem(job["backing"],audio_result)
                                                    current["ace_raw_vocals"]=audio_result
                                                    current["ace_vocals"]=vocal_stem
                                                    current["ace_stem_backing"]=job["backing"]
                                                    current["ace_song"]=mix
                                                elif job.get("task_type")=="extend":
                                                    current["ace_song"]=finish_extension(current["arranged"],audio_result,job["extension_context"],job["extension_seconds"])
                                                else: current["ace_song"]=audio_result
                                                if job.get("auto_lyrics"):
                                                    generated_lyrics=ace_result_lyrics(row)
                                                    if generated_lyrics:
                                                        current["generated_lyrics"]=generated_lyrics
                                                        job["lyrics"]=generated_lyrics
                                                if job.get("task_type")=="extract" and job.get("tracks"):
                                                    current.setdefault("ace_stems",{})[job["tracks"][0]]=audio_result
                                                history=current.setdefault("ace_variants",[])
                                                if not any(item["id"]==job["id"] for item in history):
                                                    history.append({"id":job["id"],"audio":current["ace_song"],"model":job.get("model",""),"style":job.get("style",""),"seed":job.get("seed"),"task":job.get("task_type",""),"duration":job.get("duration")})
                                                    del history[:-3]
                                                job["terminal"]="success"
                                                job["finished_at"]=time.time()
                                                persist_attempt("success",job,current["ace_song"])
                                                if st.session_state.get("producer_stage")==PRODUCER_STAGES[2] and st.session_state.get("ace_stage")==ACE_STAGES[1]:
                                                    advance_stage("producer_stage",PRODUCER_STAGES[3])
                                                st.rerun()
                                            if p["status"]==2:
                                                job["terminal"]="failed"
                                                job["error"]=p["error"] or "ACE-Step reported failure."
                                                try:
                                                    candidates=[Path(cache_root)/"ace-step"/f"server-{job['port']}.log",Path(r"D:\music_maker_studio\cache")/"ace-step"/f"server-{job['port']}.log",Path(r"F:\music_maker_studio\cache")/"ace-step"/f"server-{job['port']}.log"]
                                                    available=[p for p in candidates if p.is_file()]
                                                    if available:
                                                        logfile=max(available,key=lambda p:p.stat().st_mtime)
                                                        with logfile.open("rb") as stream:
                                                            stream.seek(0,2)
                                                            stream.seek(max(0,stream.tell()-24000))
                                                            job["server_log"]=stream.read().decode("utf-8",errors="replace")
                                                except OSError: pass
                                                fail_render(result,job,cache_root,ace_folder)
                                                st.rerun()
                                            stage=p["stage"].replace("_"," ").capitalize()
                                            if p["stage"].lower()=="queued":
                                                st.info("Queued — waiting for a worker.")
                                            elif p["stage"].lower()=="queued or running":
                                                st.info("Server acknowledged task — waiting for detailed status.")
                                            else:
                                                st.info("Working · "+stage)
                                            if p["progress"] is not None:
                                                value=p["progress"]
                                                st.progress(value,text=f"{value:.0%} · {stage}")
                                            else:
                                                st.caption("The server has not supplied a percentage yet.")
                                            show_activity()
                                            st.caption("Last response: "+time.strftime("%H:%M:%S",time.localtime(job["last_contact"])))
                                        except ValueError as exc:
                                            job["error"]=str(exc)
                                            fail_render(result,job,cache_root,ace_folder)
                                            st.rerun()
                                        except Exception as exc:
                                            process_state=ace_process_state() if not external else None
                                            if (process_state and process_state.get("port")==job["port"] and process_state.get("state")=="exited") or (not external and time.time()-job["submitted_at"]>7500):
                                                job["error"]="ACE-Step process exited or the API deadline elapsed: "+str(exc)
                                                fail_render(result,job,cache_root,ace_folder)
                                                st.rerun()
                                            eta_slot.metric("Estimated remaining","Waiting…")
                                            st.warning("Waiting for server response / audio. Retrying automatically: "+str(exc))
                                            old=job.get("last_progress") or {}
                                            if old.get("progress") is not None:
                                                st.progress(old["progress"],text=f"Last reported: {old['progress']:.0%}")
                                            if job.get("last_contact"):
                                                st.caption("Last successful response: "+time.strftime("%H:%M:%S",time.localtime(job["last_contact"])))
                                            show_activity()
                                st.caption("Live generation status is in Export. Cancel render is available on both pages.")
                            stage_navigation("ace_stage",ACE_STAGES,1)
                            if r.get("ace_song"):
                                st.button("Open Export →",key="ace_go_export",on_click=go_to_stage,args=("producer_stage",PRODUCER_STAGES[3]),type="primary")
                    elif vocal_engine=="DiffSinger (ONNX voicebank)":
                        from onnx_vocal import (scan_voicebanks,find_vocoder,dictionary_for_bank,token_map,yaml_config,render_onnx)
                        st.caption("Local direct ONNX acoustic + vocoder rendering; no native checkpoint or OpenUtau window required. Uses explicit phoneme durations and generated melody; learned duration/pitch/variance prediction is not implemented.")
                        root=st.text_input("Extracted voicebanks folder",r"D:\music_maker_studio\voicebanks")
                        banks=sorted(set(scan_voicebanks(root)+scan_voicebanks(r"D:\music_maker_studio\OpenUtau\Singers")+scan_voicebanks(str(Path(os.environ.get("APPDATA","."))/"OpenUtau"/"Singers"))))
                        bank=st.selectbox("Acoustic voicebank",[""]+banks)
                        manual=st.text_input("Or enter full path to voicebank dsconfig.yaml")
                        bank=manual.strip().strip('"') or bank
                        if not bank:
                            st.warning("Extract a trusted DiffSinger ONNX voicebank ZIP into the voicebanks directory. Its dsconfig.yaml and acoustic ONNX are required.")
                        else:
                            try:
                                cfg=yaml_config(bank)
                                tok=token_map(bank)
                                default_vocoder=find_vocoder(bank,[r"D:\music_maker_studio\vocoders",r"D:\music_maker_studio\OpenUtau",str(Path(os.environ.get("APPDATA","."))/"OpenUtau")])
                                vocoder=st.text_input("Compatible vocoder.yaml (extract .oudep as ZIP first)",default_vocoder)
                                st.write("Declared vocoder:",cfg.get("vocoder","bundled/unspecified"))
                                if not vocoder: st.warning("Missing compatible vocoder. Extract its .oudep and enter the path to vocoder.yaml.")
                                import onnxruntime as ort
                                providers=[p for p in ort.get_available_providers() if p in ("CPUExecutionProvider","CUDAExecutionProvider","DmlExecutionProvider")]
                                provider=st.selectbox("ONNX device",providers)
                                speakers=cfg.get("speakers") or [""]
                                speaker=st.selectbox("Voicebank speaker",speakers)
                                language_id=st.text_input("Voicebank dictionary language ID",r.get("language",lang))
                                steps=st.slider("ONNX sampling steps",5,100,20)
                                gender=st.slider("ONNX formant shift",-1.,1.,0.,.1)
                                vibrato=st.slider("ONNX vibrato (cents)",0,80,15)
                                from onnx_vocal import VARIANCES
                                variance_values={}
                                with st.expander("Advanced: manually supplied variance features (only for models that require them)"):
                                    st.caption("Values are model-specific absolute features, not generic percentages. Without known valid values, use the OpenUtau workflow for banks requiring learned variance prediction.")
                                    for name in VARIANCES:
                                        v=st.text_input(name,value="",key="onnx_var_"+name)
                                        if v.strip(): variance_values[name]=float(v)
                                approximation=st.selectbox("Hungarian phoneme matching",["Exact only","Cross-language approximation"],key="cross_lang")
                                mapping=syllable_mapping(r["timings"],dictionary_for_bank(bank,language_id),tok,language_id,approximation=="Cross-language approximation")
                                if approximation!="Exact only": st.warning("Approximate pronunciation may have an accent or lose Hungarian vowel distinctions. Review the editable phonemes.")
                                unresolved=sum(not row["phonemes"] for row in mapping)
                                st.write(f"Automatic phoneme mapping: {len(mapping)-unresolved}/{len(mapping)} unique syllables.")
                                if unresolved: st.info("Missing entries require the model’s actual phonemes. A bank without Hungarian vowels/consonants cannot faithfully pronounce Hungarian.")
                                with st.expander("Supported phoneme tokens"):
                                    st.write(" ".join(tok))
                                    download("Export voicebank phonemes",json.dumps(tok,ensure_ascii=False,indent=2),"phonemes.json","application/json","bank_tokens")
                                table=st.data_editor(pd.DataFrame(mapping),hide_index=True,disabled=["syllable"],key="onnx_map_"+hashlib.sha256((bank+language_id+r["lyrics"]+LYRIC_PIPELINE_VERSION+approximation).encode()).hexdigest()[:16])
                                st.caption("Enter the voicebank's exact phoneme tokens for unmapped syllables. Hungarian support depends on the bank, not the engine.")
                                external_ds=st.file_uploader("Optional: use an already phonemized DiffSinger DS file instead of the generated phoneme table",type=["ds"],key="external_ds")
                                if external_ds:
                                    project=json.loads(external_ds.getvalue().decode("utf-8-sig"))
                                    if isinstance(project,dict): project=[project]
                                    if not isinstance(project,list) or not project or not all(isinstance(p,dict) and {"ph_seq","ph_dur","f0_seq","f0_timestep"}<=set(p) for p in project):
                                        raise ValueError("DS input needs phonemes, phoneme durations, and F0.")
                                    st.caption("Imported DS timing and pitch override the generated guide; check alignment with the backing track.")
                                else:
                                    project=ds_project(r["timings"],table.fillna("").to_dict("records"),language_id)
                                download("Export ONNX DS project",project_bytes(project),"vocal.ds","application/json","onnx_ds")
                                if st.button("Render ONNX vocals",type="primary",disabled=not vocoder):
                                    r.pop("sung",None); r.pop("sung_mix",None)
                                    progress=st.progress(0.0,text="Rendering ONNX phrases...")
                                    try:
                                        vocals,vsr=render_onnx(bank,vocoder,project,provider,speaker,steps,gender,vibrato,variance_values,progress=lambda p:progress.progress(float(p),text="Rendering ONNX phrases..."))
                                        r["sung"],r["sung_mix"]=mix_vocal(r["arranged"],vocals,vsr,gain)
                                        r["sung_engine"]=vocal_engine
                                    finally: progress.empty()
                            except (ValueError,FileNotFoundError) as exc: st.warning(str(exc))
                            except ImportError: st.error("Install ONNX Runtime: python -m pip install -r requirements.txt")
                            except Exception as exc: st.exception(exc)
                    elif vocal_engine=="DiffSinger (native checkpoint)":
                        st.caption("Direct local neural rendering. Requires trusted native acoustic checkpoints, matching vocoder and phoneme dictionary. ONNX OpenUtau voicebanks belong in the OpenUtau mode.")
                        folder=st.text_input("DiffSinger repository",find_engine("DiffSinger"))
                        names=model_names(folder)
                        if not names:
                            st.warning("No native model found. Install the engine and put the model config.yaml and .ckpt in DiffSinger/checkpoints/<model>. Install its compatible vocoder as specified by config.yaml.")
                        acoustic=st.selectbox("Acoustic checkpoint",[""]+names)
                        variance=st.selectbox("Optional variance checkpoint",[""]+names)
                        dlang=st.text_input("Model language ID (blank for single-language default)",value="")
                        speaker=st.text_input("Model speaker name (optional)")
                        steps=st.slider("Diffusion steps",5,100,20)
                        gender=st.slider("Formant shift (model dependent)",-1.0,1.0,0.0,.1)
                        if acoustic:
                            mapping=syllable_mapping(r["timings"],dictionary_mapping(folder,acoustic,dlang))
                            table=st.data_editor(pd.DataFrame(mapping),hide_index=True,disabled=["syllable"],
                                key="ds_map_"+hashlib.sha256((r["lyrics"]+folder+acoustic+dlang).encode()).hexdigest()[:16])
                            st.caption("Fill empty phoneme sequences using the exact symbols of the selected model. A Hungarian-capable model is required for Hungarian pronunciation. This app does not guess unsupported phonemes.")
                            try:
                                project=ds_project(r["timings"],table.fillna("").to_dict("records"),dlang)
                                download("Export DiffSinger DS",project_bytes(project),"vocal.ds","application/json","ds_export")
                                if st.button("Render neural vocals",type="primary",key="ds_render"):
                                    r.pop("sung",None); r.pop("sung_mix",None)
                                    with st.spinner("Running native DiffSinger inference locally..."):
                                        vocals,vsr,logs=render_diffsinger(folder,project,acoustic,variance,speaker,dlang,steps,gender)
                                        r["sung"],r["sung_mix"]=mix_vocal(r["arranged"],vocals,vsr,gain)
                                        r["sung_engine"]=vocal_engine
                                        r["ds_log"]=logs
                                if r.get("ds_log"):
                                    with st.expander("DiffSinger inference log"): st.code(r["ds_log"][-14000:])
                            except ValueError as exc: st.warning(str(exc))
                            except Exception as exc: st.exception(exc)
                    else:
                        st.caption("OpenUtau renders compatible installed DiffSinger/UTAU voicebanks. The editor runs externally; render/export its vocal WAV and use Import rendered vocal WAV in this tab.")
                        ou=st.text_input("OpenUtau executable or folder",find_engine("OpenUtau"))
                        download("Download vocal UST",r["ust"],"vocal.ust","text/plain","ou_ust")
                        if st.button("Open vocal project in OpenUtau"):
                            try:
                                folder=launch_openutau(ou,r["ust"],r["arranged"])
                                st.success("Project files saved to "+str(folder)+". If the UST did not open automatically, import vocal.ust manually.")
                            except Exception as exc: st.exception(exc)
                        st.markdown("[OpenUtau releases](https://github.com/stakira/OpenUtau/releases) · [OpenVPI vocoders](https://github.com/openvpi/vocoders/releases)")
                        ov=st.file_uploader("Import rendered vocal WAV",type=["wav"],key="openutau_wav")
                        offset=st.number_input("Vocal WAV offset (seconds; use 0 for a full timeline export)",value=0.0,step=.05)
                        if ov and st.button("Align and mix imported vocals"):
                            try:
                                vocals,vsr=sf.read(io.BytesIO(ov.getvalue()),dtype="float32",always_2d=True)
                                r["sung"],r["sung_mix"]=mix_vocal(r["arranged"],vocals.mean(axis=1),vsr,gain,offset)
                                r["sung_engine"]=vocal_engine
                            except Exception as exc: st.exception(exc)
                with export_tab:
                    st.subheader("Listening room & export")
                    if vocal_engine.startswith("ACE-Step") and r.get("ace_task"):
                        export_job=r["ace_task"]
                        if export_job.get("terminal") in ("success","cancelled","failed"):
                            st.button("↻ New render",key="ace_export_retry",on_click=go_to_stage,args=("producer_stage",PRODUCER_STAGES[2]),use_container_width=True)
                        if not external and export_job.get("terminal") not in ("success","cancelled"):
                            st.button("■ Stop generation / ACE-Step server",key="ace_export_stop",on_click=cancel_export_generation,args=(export_job["id"],),type="primary",use_container_width=True,help="Stops the verified local ACE-Step process, including any lingering generation. Completed versions are retained; unfinished audio is lost.")
                            if export_job.get("stop_error"): st.error(export_job["stop_error"])
                        ace_live_status(export_job["id"])
                    with st.container(border=True):
                        left,right=st.columns(2)
                        with left:
                            st.markdown("**Original arrangement**")
                            if r.get("arranged"):
                                st.audio(r["arranged"],format="audio/wav")
                                download("Download arrangement WAV",r["arranged"],"original_arrangement.wav","audio/wav","export_original")
                            else: st.caption("New song from lyrics and style; no source recording.")
                        with right:
                            st.markdown("**ACE-Step result**")
                            if r.get("ace_song"):
                                st.caption("Generated audio · "+r.get("ace_task",{}).get("mode","Full song"))
                                st.audio(r["ace_song"],format="audio/wav")
                                download("Download generated WAV",r["ace_song"],"ace_step_song.wav","audio/wav","export_ace_song")
                            else:
                                st.caption("Generated music will appear here after completion.")
                    if r.get("ace_stems"):
                        st.subheader("Extracted stems")
                        for track,wav in r["ace_stems"].items():
                            st.markdown("**"+track.replace("_"," ").title()+"**")
                            st.audio(wav,format="audio/wav")
                            download("Download stem WAV",wav,track+".wav","audio/wav","export_stem_"+track)
                    if r.get("ace_variants"):
                        with st.expander("Compare generated versions · last 3",expanded=len(r["ace_variants"])>1):
                            for i,version in enumerate(reversed(r["ace_variants"]),1):
                                st.markdown("**Version "+str(len(r["ace_variants"])-i+1)+"** · "+str(version.get("task",""))+" · "+str(version.get("model","")))
                                if version.get("seed") is not None: st.caption("Fixed seed: "+str(version["seed"]))
                                if version.get("style"): st.caption(version["style"])
                                st.audio(version["audio"],format="audio/wav")
                                download("Download version WAV",version["audio"],"ace_version_"+str(len(r["ace_variants"])-i+1)+".wav","audio/wav","ace_history_"+version["id"])
                    if r.get("ace_raw_vocals") and r.get("ace_stem_backing"):
                        st.markdown("**Independent ACE-Step vocal stem**")
                        st.audio(r["ace_vocals"],format="audio/wav")
                        download("Download vocal stem WAV",r["ace_vocals"],"ace_step_vocals.wav","audio/wav","export_ace_vocals")
                        download("Download unmodified backing excerpt WAV",r["ace_stem_backing"],"ace_step_backing.wav","audio/wav","export_ace_backing")
                        from extra_vocal import ace_mix_vocal_stem
                        m1,m2=st.columns(2)
                        with m1: mix_gain=st.slider("Vocal gain",0.,1.5,.65,.05,key="ace_mix_gain")
                        with m2: mix_offset=st.number_input("Vocal timing offset (seconds)",min_value=-10.,max_value=10.,value=0.,step=.01,key="ace_mix_offset")
                        _,adjusted_mix=ace_mix_vocal_stem(r["ace_stem_backing"],r["ace_raw_vocals"],mix_gain,mix_offset)
                        st.audio(adjusted_mix,format="audio/wav")
                        download("Download adjusted mix WAV",adjusted_mix,"ace_step_adjusted_mix.wav","audio/wav","export_ace_adjusted")
                    if "sung" in r:
                        st.markdown("**Rendered vocals** · "+r.get("sung_engine",""))
                        vleft,vright=st.columns(2)
                        with vleft:
                            st.audio(r["sung"],format="audio/wav")
                            download("Export vocal WAV",r["sung"],"sung_vocal.wav","audio/wav","sung_wav")
                        with vright:
                            st.audio(r["sung_mix"],format="audio/wav")
                            download("Export song WAV",r["sung_mix"],"song_with_vocals.wav","audio/wav","sung_mix")
                    if r.get("timings"):
                        st.subheader("Syllable timing and pitch")
                        st.dataframe(pd.DataFrame(r["timings"]),hide_index=True,use_container_width=True)
                    if r.get("generated_lyrics"):
                        with st.expander("AI-written lyrics",expanded=True):
                            st.text(r["generated_lyrics"])
                            download("Download generated lyrics",r["generated_lyrics"].encode("utf-8"),"generated_lyrics.txt","text/plain","auto_lyrics_download")
                    st.subheader("Studio · mixing & mastering")
                    studio_tracks={}
                    if r.get("ace_stem_backing") and r.get("ace_vocals"):
                        studio_tracks.update(backing=r["ace_stem_backing"],vocals=r["ace_vocals"])
                    elif r.get("ace_stems"):
                        studio_tracks.update(r["ace_stems"])
                    extra_tracks=st.file_uploader("Add WAV / FLAC tracks to mixer",type=["wav","flac"],accept_multiple_files=True,key="studio_add_tracks")
                    for idx,track in enumerate(extra_tracks or []):
                        studio_tracks["upload_"+str(idx+1)+"_"+track.name]=track.getvalue()
                    if studio_tracks:
                        controls=[]
                        for idx,(name,wav) in enumerate(studio_tracks.items()):
                            c1,c2,c3=st.columns([2,2,2])
                            with c1: enabled=st.checkbox(name.replace("_"," "),True,key="studio_mute_"+str(idx))
                            with c2: gain_db=st.slider("Gain (dB)",-30.,6.,0.,1.,key="studio_gain_"+str(idx))
                            with c3: offset=st.number_input("Offset (s)",-10.,10.,0.,.01,key="studio_offset_"+str(idx))
                            controls.append((wav,gain_db,offset,enabled))
                        if st.button("Render multitrack mix",key="studio_render"):
                            try:
                                r["studio_mix"]=mix_tracks(controls)
                                r.pop("mastered",None)
                                r.pop("encoded_audio",None)
                            except Exception as exc: st.error(str(exc))
                        if r.get("studio_mix"):
                            st.audio(r["studio_mix"],format="audio/wav")
                            download("Download multitrack mix",r["studio_mix"],"studio_mix.wav","audio/wav","studio_mix_download")
                    final_audio=r.get("studio_mix") or r.get("ace_song") or r.get("sung_mix")
                    if final_audio:
                        with st.expander("Mastering · compression and peak normalization"):
                            compression=st.slider("Soft compression",0.,1.,.25,.05,key="master_comp")
                            peak_db=st.slider("Peak level (dBFS)",-6.,-.1,-1.,.1,key="master_peak")
                            if st.button("Render mastered audio",key="master_render"):
                                try:
                                    r["mastered"]=master_audio(final_audio,compression,peak_db)
                                    r.pop("encoded_audio",None)
                                except Exception as exc: st.error(str(exc))
                            if r.get("mastered"):
                                st.audio(r["mastered"],format="audio/wav")
                                download("Download mastered WAV",r["mastered"],"mastered.wav","audio/wav","master_download")
                        final_audio=r.get("mastered") or final_audio
                        fmt=st.selectbox("Additional export format",["FLAC","MP3"],key="studio_format")
                        if st.button("Encode "+fmt,key="studio_encode"):
                            try: r["encoded_audio"]=(fmt,export_audio(final_audio,fmt))
                            except Exception as exc: st.error(str(exc))
                        if r.get("encoded_audio"):
                            encoded_fmt,encoded_bytes=r["encoded_audio"]
                            download("Download "+encoded_fmt,encoded_bytes,"song."+encoded_fmt.lower(),"audio/flac" if encoded_fmt=="FLAC" else "audio/mpeg","studio_encoded_download")
                        if not HOSTED:
                            title=st.text_input("Song title",key="library_save_title")
                            if st.button("Save song to local library",key="library_save",disabled=not title.strip()):
                                try:
                                    job_metadata=r.get("ace_task") or {}
                                    metadata={key:job_metadata.get(key) for key in ("model","style","lyrics","seed","quality","task_type","duration")}
                                    metadata["language"]=r.get("language")
                                    saved=save_song(title,final_audio,metadata,{**r.get("ace_stems",{}),**({"vocals":r["ace_vocals"]} if r.get("ace_vocals") else {})})
                                    st.success("Saved: "+str(saved))
                                except Exception as exc: st.error(str(exc))
                    st.subheader("Downloads")
                    for k,name,mime in [("arranged","arrangement.wav","audio/wav"),("guide","vocal_guide.wav","audio/wav"),("mix","preview_mix.wav","audio/wav"),("midi","vocal_melody.mid","audio/midi"),("ust","vocal_guide.ust","text/plain")]:
                        if r.get(k): download(name,r[k],name,mime,"prod_"+k)
                    download("Exact lyrics TXT",r["lyrics"].encode("utf-8"),"lyrics.txt","text/plain","lyrics")
                    if r.get("timings"): download("Syllable timing CSV",csv_bytes(r["timings"]),"syllables.csv","text/csv","syllables")
                    if r.get("mapping"): download("Arrangement mapping JSON",json.dumps(r["mapping"],indent=2),"arrangement.json","application/json","mapping")
            else:
                for pane in (engine_tab,export_tab):
                    with pane: st.info("Open Arrangement & preview and select Create arrangement & preview.")
        except Exception as exc:
            with arrangement_tab: st.exception(exc)
    else:
        for pane in (arrangement_tab,engine_tab,export_tab):
            with pane: st.info("Open Source & lyrics and upload a recording.")

    result=st.session_state.get("producer_result")
    arrangement_ready=bool(source_ready and result and bool(result.get("direct"))==direct and result.get("source")== (hashlib.sha256(audio.getvalue()).hexdigest()[:16] if audio else "text-only") and result.get("lyrics")==lyrics and result.get("language")==lang and result.get("lyric_version")==LYRIC_PIPELINE_VERSION)
    for index,pane in enumerate((arrangement_tab,engine_tab,export_tab),1):
        with pane:
            stage_navigation("producer_stage",PRODUCER_STAGES,index,next_disabled=not arrangement_ready,show_next=index!=1 or arrangement_ready)

with p2:
    st.header("Guitar tablature")
    st.caption("Use an isolated guitar stem for pitch estimation. For chords and polyphonic riffs, use a MIDI transcription, preferably from the Tsumugi guitar model.")
    guitar_sources=["Guitar MIDI","Isolated guitar audio (monophonic estimate)","Isolated guitar audio (Tsumugi engine)","Full song (Tsumugi engine)"]
    if HOSTED: guitar_sources=guitar_sources[:2]
    source=st.radio("Source",guitar_sources,horizontal=False)
    f=st.file_uploader("Guitar source file",type=["mid","midi"] if source=="Guitar MIDI" else ["wav","mp3","flac","ogg","m4a"],key="guitar_"+str(st.session_state.get("project_epoch",0)))
    tuning_label=st.selectbox("Tuning",["Standard E","Drop D","D standard","Drop C","Custom"])
    tunings={"Standard E":[64,59,55,50,45,40],"Drop D":[64,59,55,50,45,38],"D standard":[62,57,53,48,43,38],"Drop C":[62,57,53,48,43,36]}
    tuning=tunings.get(tuning_label)
    if tuning is None:
        raw=st.text_input("Six open-string MIDI pitches, high to low","64,59,55,50,45,40")
        try:
            tuning=[int(x) for x in raw.split(",")]
            if len(tuning)!=6 or not all(0<=x<=100 for x in tuning): raise ValueError()
        except ValueError: st.error("Enter six valid MIDI pitches."); tuning=None
    max_fret=st.slider("Maximum fret",12,24,24)
    engine_default=Path(__file__).resolve().parents[1]/"tsumugi-studio"/"engine"
    engine=None
    if source.endswith("(Tsumugi engine)"):
        engine=st.text_input("Installed Tsumugi engine folder",str(engine_default))
        st.caption("Install Tsumugi using the sibling Tsumugi Studio app first. The isolated mode calls guitar_v1_5; full-song mode separates and transcribes the music first.")
    selected=None
    if f and source=="Guitar MIDI":
        try:
            pm=pretty_midi.PrettyMIDI(io.BytesIO(f.getvalue()))
            tracks=[(i,x) for i,x in enumerate(pm.instruments) if not x.is_drum and x.notes]
            if tracks: selected=st.selectbox("MIDI track",[i for i,x in tracks],format_func=lambda i:f"{i}: {pm.instruments[i].name or pretty_midi.program_to_instrument_name(pm.instruments[i].program)}")
            else: st.error("No melodic MIDI tracks found.")
        except Exception as exc: st.error(str(exc))
    if f and tuning and st.button("Generate guitar tab",type="primary",key="tabgen"):
        st.session_state.pop("tab_result",None)
        try:
            with st.spinner("Transcribing and finding playable string positions..."):
                if source=="Guitar MIDI":
                    if selected is None: raise ValueError("Choose a valid MIDI track.")
                    notes=pm.instruments[selected].notes
                elif source.endswith("(Tsumugi engine)"):
                    folder=Path(engine).expanduser().resolve()
                    python=folder/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
                    if not python.is_file(): raise ValueError("Tsumugi environment not installed at this path.")
                    with tempfile.TemporaryDirectory() as d:
                        path=Path(d)/("guitar"+Path(f.name).suffix); path.write_bytes(f.getvalue())
                        mid=Path(d)/"guitar.mid"
                        if source.startswith("Full song"):
                            cmd=[str(python),str(Path(__file__).with_name("tsumugi_guitar.py").resolve()),str(path),str(mid),str(Path(d)/"stems")]
                        else:
                            cmd=[str(python),"-m","instrument_agnostic_amt.amt.cli.infer","--audio",str(path),"--type","guitar_v1_5","--output-midi",str(mid)]
                        run=subprocess.run(cmd,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=1800)
                        if run.returncode or not mid.is_file(): raise RuntimeError(run.stdout[-5000:])
                        pm=pretty_midi.PrettyMIDI(str(mid))
                        notes=[n for tr in pm.instruments if not tr.is_drum for n in tr.notes]
                else:
                    gy,gsr=decode(f.getvalue(),Path(f.name).suffix)
                    notes=estimate_guitar(gy,gsr)
                rows=guitar_tab(notes,tuning,max_fret)
                gm=pretty_midi.PrettyMIDI()
                instrument=pretty_midi.Instrument(27,name="Guitar transcription")
                instrument.notes=list(notes); gm.instruments.append(instrument)
                st.session_state.tab_result={"rows":rows,"tab":ascii_tab(rows,tuning),"midi":midi_bytes(gm),"source":hashlib.sha256(f.getvalue()).hexdigest(),"tuning":tuning,"method":source,"max_fret":max_fret,"track":selected}
        except Exception as exc: st.exception(exc)
    r=st.session_state.get("tab_result")
    if f and r and r["source"]==hashlib.sha256(f.getvalue()).hexdigest() and r["tuning"]==tuning and r["method"]==source and r["max_fret"]==max_fret and r["track"]==selected:
        st.write(f'{len(r["rows"])} notes · {sum(x["string"] is None for x in r["rows"])} unassigned')
        st.code(r["tab"],language="text")
        st.dataframe(pd.DataFrame(r["rows"]),hide_index=True,use_container_width=True)
        download("Guitar tab TXT",r["tab"],"guitar_tab.txt","text/plain","tabtxt")
        download("Tab timing CSV",csv_bytes(r["rows"]),"guitar_tab.csv","text/csv","tabcsv")
        download("Guitar MIDI",r["midi"],"guitar.mid","audio/midi","tabmidi")
        st.caption("Fretting is heuristic, not validated for hand stretch, sustained overlapping notes or original fingering. Review before playing.")


with p3:
    st.header("Local project & song library")
    if HOSTED:
        st.info("Persistent library is available on the local workstation.")
    else:
        st.caption(str(library_root()))
        st.subheader("Projects · reopen and continue")
        projects=list_projects()
        library_busy=bool(((st.session_state.get("producer_result") or {}).get("ace_task") or {}).get("id") and ((st.session_state.get("producer_result") or {}).get("ace_task") or {}).get("terminal") is None)
        if projects:
            for project in projects:
                with st.container(border=True):
                    c1,c2=st.columns([3,1])
                    c1.markdown("**"+project["title"]+"**")
                    status=project.get("status","draft")
                    label="Interrupted / not confirmed" if status in ("rendering","preparing") and not library_busy else status.title()
                    c1.caption(label+" · "+project.get("updated","")[:16].replace("T"," "))
                    if project.get("attempt",{}).get("error"): c1.caption(str(project["attempt"]["error"])[:250])
                    c2.button("Open project →",key="open_project_"+project["id"],on_click=reopen_project,args=(project["id"],),disabled=library_busy or bool(yue2.active_job()),use_container_width=True)
                    c1.caption("YuE2 · GGUF" if project.get("settings",{}).get("yue2_project") else "ACE-Step")
        else: st.info("Start a render or save a project draft to create your first project.")
        st.divider()
        st.subheader("Separately saved songs")
        entries=list_songs()
        if not entries: st.info("Save a completed song from Export.")
        else:
            chosen=st.selectbox("Saved songs",list(range(len(entries))),format_func=lambda i:entries[i][1].get("title","Untitled")+" · "+entries[i][1].get("created","")[:10],key="library_pick")
            folder,manifest=entries[chosen]
            song_bytes=(folder/"song.wav").read_bytes()
            st.audio(song_bytes,format="audio/wav")
            download("Download saved song",song_bytes,"saved_song.wav","audio/wav","library_song")
            st.json(manifest.get("metadata",{}))
            for track in manifest.get("stems",[]):
                path=folder/(track+".wav")
                if path.is_file() and path.parent==folder:
                    data=path.read_bytes()
                    st.markdown("**"+track+"**")
                    st.audio(data,format="audio/wav")
                    download("Download "+track,data,track+".wav","audio/wav","library_track_"+track)


