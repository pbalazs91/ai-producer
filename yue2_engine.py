"""Local YuE2 GGUF CLI runner, independent of ACE-Step and its Python environment."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
import re
from project_library import update_project_status

TIMEOUT=7200
_LOCK=threading.RLock()
_JOBS={}
QUANTS=("Q5_K_M","Q6_K","Q8_0","BF16")

def default_root():
    return os.environ.get("MUSIC_YUE2_DIR",r"D:\music_maker_studio\yue2.cpp" if os.name=="nt" else "/opt/yue2.cpp")

def resolve_runtime(folder,quant):
    root=Path(folder).expanduser().resolve()
    if quant not in QUANTS: raise ValueError("Invalid YuE2 quantization.")
    suffix=".exe" if os.name=="nt" else ""
    exe=next((p for p in (root/"build"/"Release"/("yue-synth"+suffix),root/"build"/("yue-synth"+suffix),root/("yue-synth"+suffix)) if p.is_file()),None)
    model=root/"models"/("YuE2-3B-"+quant+".gguf")
    vae=root/"models"/"YuE2-Vae-F32.gguf"
    missing=[]
    if not exe: missing.append("yue-synth executable")
    for p in (model,vae):
        if not p.is_file() or p.stat().st_size<100_000_000: missing.append(p.name)
    return root,exe,model,vae,missing

def make_request(style,lyrics,duration,steps,seed,score="",cot="full"):
    if not style.strip() and not lyrics.strip(): raise ValueError("Enter style or lyrics.")
    if not 10<=float(duration)<=360: raise ValueError("Use 10–360 seconds.")
    if not 1<=int(steps)<=100: raise ValueError("Use 1–100 steps.")
    if cot not in ("full","melody","off"): raise ValueError("Invalid score mode.")
    return {"style":style,"lyrics":lyrics,"duration":float(duration),"steps":int(steps),"seed":int(seed),"lm_seed":int(seed),
            "abc":score,"cot":cot,"lm_batch_size":1,"synth_batch_size":1,"output_format":"wav24"}

def active_job():
    with _LOCK:
        return next((dict(j) for j in _JOBS.values() if j["status"] in ("running","cancelling")),None)

def job_state(job_id):
    with _LOCK:
        j=_JOBS.get(job_id)
        return dict(j) if j else None

def _tail(path,n=12000):
    try:
        with Path(path).open("rb") as f:
            f.seek(0,2); f.seek(max(0,f.tell()-n))
            return f.read().decode("utf-8",errors="replace")
    except OSError: return ""

def log_tail(job_id):
    j=job_state(job_id)
    if not j: return ""
    return _tail(j["log"]) or j.get("log_tail","")

def _terminate(proc):
    if proc.poll() is not None: return
    proc.terminate()
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)

def cancel_job(job_id):
    with _LOCK:
        job=_JOBS.get(job_id)
        if not job or job["status"]!="running": return
        job["cancel_requested"]=True
        job["status"]="cancelling"
        proc=job["proc"]
    _terminate(proc)

def _worker(job_id):
    with _LOCK: job=_JOBS[job_id]; proc=job["proc"]
    status="failed"; error=""; song=None; score=""
    try:
        try: rc=proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            _terminate(proc)
            raise RuntimeError("YuE2 exceeded the two-hour timeout.")
        if job.get("cancel_requested"):
            status="cancelled"
        elif rc!=0:
            raise RuntimeError("YuE2 exited with code "+str(rc))
        else:
            out=Path(job["folder"])/"song.wav"
            if not out.is_file() or out.stat().st_size<100: raise RuntimeError("YuE2 produced no valid WAV.")
            song=out.read_bytes()
            from local_studio import audio_read
            audio_read(song)
            abc=Path(job["folder"])/"score.abc"
            if abc.is_file(): score=abc.read_text(encoding="utf-8",errors="replace")
            status="success"
    except Exception as exc:
        error=str(exc)
        try: _terminate(proc)
        except Exception as stop_exc: error+="; stop failed: "+str(stop_exc)
    tail=_tail(job["log"])
    attempt={"id":job_id,"engine":"YuE2","error":error,"log_tail":tail[-5000:],"score":score,"finished_at":time.time()}
    try:
        update_project_status(job["project_id"],status,attempt,song)
    except Exception as exc:
        status="failed"; error="Could not save result: "+str(exc)
        # Keep the temporary WAV if the persistent save failed.
        with _LOCK: job.update(status=status,error=error,log_tail=tail,finished_at=time.time())
        return
    # Delete only this job's unique scratch directory, never weights or project media.
    try: shutil.rmtree(job["folder"])
    except OSError as exc: error+=("; " if error else "")+"Temporary cleanup incomplete: "+str(exc)
    with _LOCK:
        job.update(status=status,error=error,log_tail=tail,finished_at=time.time())

def start_job(folder,quant,device,max_seq,no_fa,request,project_id,scratch):
    root,exe,model,vae,missing=resolve_runtime(folder,quant)
    if missing: raise FileNotFoundError("Missing: "+", ".join(missing))
    if device not in ("Auto","CUDA0","Vulkan0","CPU"): raise ValueError("Invalid device.")
    if int(max_seq) not in (8192,12288,16384,24576): raise ValueError("Invalid context length.")
    if not project_id: raise ValueError("Save the project before rendering.")
    scratch=Path(scratch).expanduser().resolve()/"yue2-renders"
    scratch.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(scratch).free<512*1024**2: raise RuntimeError("YuE2 scratch location needs at least 512 MiB free.")
    with _LOCK:
        if active_job(): raise RuntimeError("A YuE2 job is already running.")
        jid=uuid.uuid4().hex; work=scratch/jid; work.mkdir()
        request_path=work/"request.json"; log=work/"render.log"
        request_path.write_text(json.dumps(request,ensure_ascii=False),encoding="utf-8")
        command=[str(exe),"--model",str(model),"--vae",str(vae),"--request",str(request_path),
                 "--out",str(work/"song.wav"),"--score",str(work/"score.abc"),"--max-seq",str(int(max_seq))]
        if device!="Auto": command+=["--device",device]
        if no_fa: command+=["--no-fa"]
        env=dict(os.environ); env["PATH"]=str(exe.parent)+os.pathsep+env.get("PATH","")
        env["TEMP"]=env["TMP"]=str(work)
        try:
            with log.open("wb") as stream:
                proc=subprocess.Popen(command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        except Exception:
            shutil.rmtree(work,ignore_errors=True)
            raise
        _JOBS[jid]={"id":jid,"proc":proc,"status":"running","started_at":time.time(),"project_id":project_id,"folder":str(work),"log":str(log)}
        # Write rendering state before the worker can finish.
        try: update_project_status(project_id,"rendering",{"id":jid,"engine":"YuE2","duration":request["duration"],"steps":request["steps"]})
        except Exception:
            _terminate(proc); shutil.rmtree(work,ignore_errors=True); _JOBS.pop(jid,None); raise
        threading.Thread(target=_worker,args=(jid,),daemon=True,name="YuE2-render-"+jid[:8]).start()
        return jid
