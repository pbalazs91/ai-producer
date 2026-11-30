"""Local Piper speech-to-singing and ACE-Step 1.5 loopback API integration."""
import io
import json
import os
import re
import shutil
import socket
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import soundfile as sf

def piper_models(root):
    root=Path(root).expanduser()
    if not root.is_dir(): return []
    return sorted(str(p) for p in root.rglob("*.onnx") if Path(str(p)+".json").is_file())

def piper_sing(timings,duration,model,vibrato=15.,progress=None):
    import wave
    import librosa
    from piper import PiperVoice
    from vocal_synth import analyse_syllable,render_syllable
    model=Path(model).expanduser().resolve()
    if not model.is_file() or not Path(str(model)+".json").is_file():
        raise FileNotFoundError("Piper needs the .onnx and .onnx.json files together.")
    voice=PiperVoice.load(str(model))
    sr=24000
    output=np.zeros(round(duration*sr),dtype=np.float64)
    cache={}
    for i,row in enumerate(timings):
        token=str(row["syllable"]).strip()
        a=max(0,round(float(row["start"])*sr))
        b=min(len(output),round(float(row["end"])*sr))
        if token and b>a:
            if token not in cache:
                buf=io.BytesIO()
                with wave.open(buf,"wb") as w: voice.synthesize_wav(token,w)
                buf.seek(0)
                y,source_sr=sf.read(buf,dtype="float64",always_2d=True)
                y=y.mean(axis=1)
                if source_sr!=sr: y=librosa.resample(y,orig_sr=source_sr,target_sr=sr)
                y,_=librosa.effects.trim(y,top_db=35)
                if len(y)<1200: y=np.pad(y,(0,1200-len(y)))
                cache[token]=analyse_syllable(np.ascontiguousarray(y,dtype=np.float64),sr)
            output[a:b]+=render_syllable(cache[token],row["pitch"],(b-a)/sr,vibrato,sr)
        if progress: progress((i+1)/len(timings))
    peak=float(np.max(np.abs(output))) if len(output) else 0
    if peak<1e-8: raise RuntimeError("Piper/WORLD produced silence.")
    return (output/peak*.85).astype(np.float32),sr

def ace_external_host():
    # Trusted deployment configuration only; never supplied by a browser widget.
    host=os.environ.get("MUSIC_ACE_HOST","").strip()
    if host:
        import re
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*",host):
            raise ValueError("MUSIC_ACE_HOST must be a hostname or IPv4 address.")
    return host

def ace_external_port():
    port=int(os.environ.get("MUSIC_ACE_PORT","8001"))
    if not 1<=port<=65535: raise ValueError("Invalid MUSIC_ACE_PORT.")
    return port

def ace_url(port):
    port=int(port)
    if not 1<=port<=65535: raise ValueError("Invalid local ACE-Step port.")
    host=ace_external_host()
    if host and port!=ace_external_port(): raise ValueError("Only the configured ACE-Step endpoint is allowed.")
    return f"http://{host or '127.0.0.1'}:{port}"

def ace_request(port,path,method="GET",**kwargs):
    import requests
    # Fixed local or operator-configured private endpoint. Never follow redirects.
    with requests.Session() as session:
        session.trust_env=False
        response=session.request(method,ace_url(port)+path,timeout=kwargs.pop("timeout",60),allow_redirects=False,**kwargs)
        if response.status_code!=200: raise RuntimeError(f"ACE-Step HTTP {response.status_code}: {response.text[:1000]}")
        return response

def unwrap(response):
    payload=response.json()
    if payload.get("code")!=200 or payload.get("error"):
        raise RuntimeError(str(payload.get("error") or payload))
    return payload["data"]

def ace_health(port,timeout=2):
    data=unwrap(ace_request(port,"/health",timeout=timeout))
    if not isinstance(data,dict) or data.get("status")!="ok" or "ace-step" not in str(data.get("service","")).lower():
        raise RuntimeError("The selected port did not return an ACE-Step health response.")
    return data

_ACE_LOCK=threading.RLock()
_ACE_PROCESSES={}

def ace_port_busy(port):
    ace_url(port)
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.settimeout(.2)
        return sock.connect_ex(("127.0.0.1",int(port)))==0

def ace_process_state():
    with _ACE_LOCK:
        for port,(proc,log) in reversed(list(_ACE_PROCESSES.items())):
            if proc.poll() is None: return {"port":port,"pid":proc.pid,"state":"starting","log":str(log)}
        if _ACE_PROCESSES:
            port,(proc,log)=list(_ACE_PROCESSES.items())[-1]
            return {"port":port,"pid":proc.pid,"state":"exited","exit_code":proc.poll(),"log":str(log)}
        return None

def ace_candidate_ports():
    ports=[8001,8000,8002,8003,8004,8080,7860]
    with _ACE_LOCK:
        ports=list(_ACE_PROCESSES)+ports
    try:
        import psutil
        for c in psutil.net_connections(kind="tcp"):
            if c.status!=psutil.CONN_LISTEN or not c.laddr: continue
            if c.laddr.ip not in ("127.0.0.1","0.0.0.0","::","::1"): continue
            if c.laddr.port==8501: continue
            try:
                proc=psutil.Process(c.pid) if c.pid else None
                if proc:
                    name=proc.name().lower()
                    if any(x in name for x in ("python","uv","acestep","ace-step")):
                        ports.append(c.laddr.port)
            except (psutil.Error,OSError): continue
    except (ImportError,OSError): pass
    except Exception: pass
    return list(dict.fromkeys(p for p in ports if p!=8501))

def discover_ace_server():
    if ace_external_host():
        port=ace_external_port()
        try: ace_health(port); return port
        except Exception: return None
    if os.environ.get("MUSIC_DEPLOY_MODE")=="1": return None
    from concurrent.futures import ThreadPoolExecutor
    def probe(port):
        try:
            if ace_port_busy(port):
                ace_health(port)
                return port
        except Exception: pass
        return None
    ports=ace_candidate_ports()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(probe,ports))
    return next((p for p in results if p is not None),None)

def choose_ace_port():
    for port in range(8001,8101):
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
                if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
                    s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
                s.bind(("127.0.0.1",port))
                return port
        except OSError: continue
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]

ACE_DEFAULT_PROFILE="cpu"
ACE_DEFAULT_PRECISION="float32"
ACE_DEFAULT_TEST_SECONDS=10.0
ACE_GENERATION_TIMEOUT_SECONDS=7200  # Two-hour generation limit.

ACE_MEMORY_PROFILES={
    "low_vram":{"ACESTEP_DEVICE":"auto","ACESTEP_OFFLOAD_TO_CPU":"true","ACESTEP_OFFLOAD_DIT_TO_CPU":"true","ACESTEP_USE_FLASH_ATTENTION":"false","ACESTEP_COMPILE_MODEL":"false"},
    "balanced":{"ACESTEP_DEVICE":"auto","ACESTEP_OFFLOAD_TO_CPU":"true","ACESTEP_OFFLOAD_DIT_TO_CPU":"false","ACESTEP_USE_FLASH_ATTENTION":"false","ACESTEP_COMPILE_MODEL":"false"},
    "performance":{"ACESTEP_DEVICE":"auto","ACESTEP_OFFLOAD_TO_CPU":"false","ACESTEP_OFFLOAD_DIT_TO_CPU":"false","ACESTEP_USE_FLASH_ATTENTION":"true","ACESTEP_COMPILE_MODEL":"false"},
    "cpu":{"ACESTEP_DEVICE":"cpu","ACESTEP_OFFLOAD_TO_CPU":"false","ACESTEP_OFFLOAD_DIT_TO_CPU":"false","ACESTEP_USE_FLASH_ATTENTION":"false","ACESTEP_COMPILE_MODEL":"false"},
}

def ace_memory_env(profile=ACE_DEFAULT_PROFILE,precision=ACE_DEFAULT_PRECISION,manual=None):
    if profile not in ACE_MEMORY_PROFILES: raise ValueError("Invalid ACE-Step memory profile.")
    if precision not in ("auto","float32","float16"): raise ValueError("Invalid ACE-Step precision.")
    settings=dict(ACE_MEMORY_PROFILES[profile])
    if manual is not None:
        device=manual.get("device",settings["ACESTEP_DEVICE"])
        if device not in ("auto","cuda","cpu"): raise ValueError("Invalid ACE-Step device.")
        if device=="cpu" and precision=="float16": raise ValueError("Use FP32 or Auto for CPU mode.")
        settings["ACESTEP_DEVICE"]=device
        for key,option in (("ACESTEP_OFFLOAD_TO_CPU","offload"),("ACESTEP_OFFLOAD_DIT_TO_CPU","dit_offload"),("ACESTEP_USE_FLASH_ATTENTION","flash"),("ACESTEP_COMPILE_MODEL","compile")):
            if option in manual: settings[key]=str(bool(manual[option])).lower()
        if device=="cpu":
            for key in ("ACESTEP_OFFLOAD_TO_CPU","ACESTEP_OFFLOAD_DIT_TO_CPU","ACESTEP_USE_FLASH_ATTENTION"): settings[key]="false"
    if settings["ACESTEP_DEVICE"]=="cpu":
        if precision=="float16": raise ValueError("Use FP32 or Auto for CPU mode.")
        settings["CUDA_VISIBLE_DEVICES"]=""  # CPU fallback must not allocate CUDA memory.
    return {**settings,"ACESTEP_DTYPE":precision,"ACESTEP_INIT_LLM":"false","ACESTEP_NO_INIT":"true",
            "ACESTEP_QUEUE_WORKERS":"1","ACESTEP_LM_BACKEND":"pt","ACESTEP_GENERATION_TIMEOUT":str(ACE_GENERATION_TIMEOUT_SECONDS),
            "PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8",
            "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMBA_NUM_THREADS":"1"}

def ace_system_info(cache_root):
    import psutil
    vm=psutil.virtual_memory()
    swap=psutil.swap_memory()
    gb=1024**3
    disks={}
    for root in ("C:/","D:/","F:/",str(Path(cache_root).anchor)):
        if root and Path(root).exists():
            d=shutil.disk_usage(root)
            disks[root]=round(d.free/gb,2)
    result={"RAM available GB":round(vm.available/gb,2),"RAM total GB":round(vm.total/gb,2),
            "Swap free GB":round(swap.free/gb,2),"Disk free GB":disks}
    smi=shutil.which("nvidia-smi")
    if smi:
        try:
            p=subprocess.run([smi,"--query-gpu=name,memory.total,memory.free","--format=csv,noheader,nounits"],
                capture_output=True,text=True,timeout=5,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            if p.returncode==0: result["NVIDIA GPUs (name, total MiB, free MiB)"]=p.stdout.strip()
        except (OSError,subprocess.TimeoutExpired): pass
    return result

def stop_managed_ace_server(target_port=None):
    """Only stop processes launched and still tracked by this Producer instance."""
    import psutil
    with _ACE_LOCK:
        stopped=[]
        for port,(proc,log) in list(_ACE_PROCESSES.items()):
            if target_port is not None and port!=int(target_port): continue
            if proc.poll() is not None: continue
            try:
                parent=psutil.Process(proc.pid)
                children=parent.children(recursive=True)
                for child in children:
                    try: child.terminate()
                    except psutil.NoSuchProcess: pass
                try: parent.terminate()
                except psutil.NoSuchProcess: pass
                _,alive=psutil.wait_procs(children+[parent],timeout=5)
                for p in alive:
                    try: p.kill()
                    except psutil.NoSuchProcess: pass
                _,alive=psutil.wait_procs(alive,timeout=5)
                if alive: raise RuntimeError("ACE-Step process tree did not stop.")
                stopped.append(port)
            except psutil.NoSuchProcess: continue
        return stopped

def ace_listener(port,folder):
    """Find a verified ACE-Step listener only; refuse unrelated local processes."""
    import psutil
    port=int(port)
    root=Path(folder).expanduser().resolve()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.status!=psutil.CONN_LISTEN or not conn.laddr or conn.laddr.port!=port or not conn.pid:
            continue
        try:
            proc=psutil.Process(conn.pid)
            args=proc.cmdline()
            cwd=Path(proc.cwd()).resolve()
            executable=Path(proc.exe()).resolve()
            rooted=(cwd==root or root in cwd.parents or root in executable.parents)
            marker=any(Path(arg).name.lower() in ("ace_compat.py","acestep-api","acestep-api.exe","api_server.py") or arg=="acestep.api_server" for arg in args)
            if rooted and marker: return proc
        except (psutil.Error,OSError,ValueError): continue
    return None

def ace_running_config(port,folder):
    import psutil
    proc=ace_listener(port,folder)
    if proc is None: return None
    try:
        env=proc.environ()
        keys=("ACESTEP_DEVICE","ACESTEP_DTYPE","ACESTEP_OFFLOAD_TO_CPU","ACESTEP_OFFLOAD_DIT_TO_CPU","ACESTEP_USE_FLASH_ATTENTION","ACESTEP_COMPILE_MODEL","ACESTEP_GENERATION_TIMEOUT","PYTHONUTF8","PYTHONIOENCODING")
        return {"pid":proc.pid,"settings":{key:env.get(key) for key in keys},"hf_home":env.get("HF_HOME")}
    except (psutil.Error,OSError): return {"pid":proc.pid,"settings":None}

def stop_verified_ace_server(port,folder):
    """Explicit stop of the identified ACE-Step server, including one launched outside Producer."""
    import psutil
    with _ACE_LOCK:
        proc=ace_listener(port,folder)
        if proc is None: raise RuntimeError("Cannot verify ACE-Step process identity. Stop its original terminal instead.")
        started=proc.create_time()
        current=ace_listener(port,folder)
        if current is None or current.pid!=proc.pid or current.create_time()!=started:
            raise RuntimeError("Listener changed; no process was stopped.")
        current.terminate()
        try: current.wait(timeout=10)
        except psutil.TimeoutExpired: raise RuntimeError("ACE-Step did not stop; close its original terminal.")
        if ace_port_busy(port): raise RuntimeError("Port is still occupied; restart cancelled.")
        return port

def ace_stop_generation_server(port,folder):
    """Stop only this local task's server; never pretend to cancel a remote job."""
    if ace_external_host() or os.environ.get("MUSIC_DEPLOY_MODE")=="1":
        raise RuntimeError("The external server must be stopped by its operator.")
    port=int(port)
    with _ACE_LOCK:
        stopped=stop_managed_ace_server(port)
        if port not in stopped and ace_port_busy(port):
            stop_verified_ace_server(port,folder)
        if ace_port_busy(port):
            raise RuntimeError("ACE-Step port is still occupied; stop not confirmed.")
        return port

def ace_clear_render_files(cache_root,folder):
    """Empty dedicated ACE temporary directories, not general caches or saved songs."""
    if ace_external_host() or os.environ.get("MUSIC_DEPLOY_MODE")=="1":
        raise RuntimeError("The external server's files are not accessible.")
    from local_studio import library_root
    cache=Path(cache_root or ace_default_cache()).expanduser().resolve()
    install=Path(folder).expanduser().resolve()
    # ACESTEP_TMPDIR is explicitly set by ace_cache_environment. The general
    # TEMP directory is shared, so only its dedicated API audio subfolder is eligible.
    roots=[cache/"acestep-temp",cache/"temp"/"api_audio"]
    if (install/"pyproject.toml").is_file():
        roots.append(install/".cache"/"acestep"/"tmp")
    protected=[library_root().resolve(),install/"checkpoints",cache/"huggingface",cache/"torch",cache/"pip",cache/"uv"]
    def linklike(p):
        return p.is_symlink() or bool(getattr(p,"is_junction",lambda:False)())
    def overlaps(p,q):
        return p==q or p in q.parents or q in p.parents
    count=0
    freed=0
    errors=[]
    with _ACE_LOCK:
        # A timed-out job may still be running. Never clear live server files.
        responding=discover_ace_server()
        if responding is not None:
            ace_stop_generation_server(responding,install)
        stop_managed_ace_server()
        if discover_ace_server() is not None:
            raise RuntimeError("An ACE-Step server is still running; no files deleted.")
        for root in dict.fromkeys(roots):
            if not root.is_dir(): continue
            if root.resolve()!=root or any(linklike(p) for p in (root,*root.parents)):
                errors.append(f"Skipped linked directory: {root}")
                continue
            if any(overlaps(root,p) for p in protected):
                errors.append(f"Skipped directory overlapping protected storage: {root}")
                continue
            for directory,dirs,files in os.walk(root,topdown=False,followlinks=False):
                base=Path(directory)
                # os.walk may follow Windows junctions on some Python versions;
                # refuse to touch any redirected subtree or its descendants.
                if base.resolve()!=base or any(linklike(p) for p in (base,*base.parents)):
                    continue
                for name in files:
                    p=base/name
                    if linklike(p): continue
                    try:
                        if not p.is_file() or root not in p.resolve().parents: continue
                        size=p.stat().st_size
                        p.unlink()
                        count+=1
                        freed+=size
                    except OSError as exc: errors.append(str(exc))
                for name in dirs:
                    p=base/name
                    if linklike(p): continue
                    try:
                        if p.is_dir() and root in p.resolve().parents: p.rmdir()
                    except OSError: pass
        return {"files":count,"bytes":freed,"errors":errors,"roots":[str(x) for x in roots]}

def ace_installed_command(root,precision,device):
    """Use the installed environment directly: no uv run, dependency sync or installs."""
    root=Path(root).expanduser().resolve()
    scripts=root/".venv"/("Scripts" if os.name=="nt" else "bin")
    python=scripts/("python.exe" if os.name=="nt" else "python")
    entry=scripts/("acestep-api.exe" if os.name=="nt" else "acestep-api")
    if not python.is_file() or not entry.is_file():
        raise FileNotFoundError(f"ACE-Step environment incomplete at {scripts}. Run setup-extra-engines.ps1 -SkipPiper once, or use the explicit update action. Normal startup never installs packages.")
    launcher=Path(__file__).with_name("ace_compat.py").resolve()
    return [str(python),str(launcher)]

def ace_cache_environment(cache_root,env=None):
    cache=Path(cache_root or ace_default_cache()).expanduser().resolve()
    env=dict(os.environ if env is None else env)
    for key,sub in {"TEMP":"acestep-temp","TMP":"acestep-temp","HF_HOME":"huggingface","TORCH_HOME":"torch","PIP_CACHE_DIR":"pip","UV_CACHE_DIR":"uv","XDG_CACHE_HOME":"xdg","ACESTEP_TMPDIR":"acestep-temp"}.items():
        dest=cache/sub
        dest.mkdir(parents=True,exist_ok=True)
        env[key]=str(dest)
    return cache,env

def start_ace_server(folder=r"D:\music_maker_studio\ACE-Step-1.5",profile=ACE_DEFAULT_PROFILE,cache_root=None,precision=ACE_DEFAULT_PRECISION,manual=None):
    if ace_external_host() or os.environ.get("MUSIC_DEPLOY_MODE")=="1": raise RuntimeError("ACE-Step is managed outside this application; use the configured private service.")
    with _ACE_LOCK:
        port=discover_ace_server()
        if port is not None: return {"state":"running","port":port}
        active=ace_process_state()
        if active and active["state"]=="starting": return active
        root=Path(folder).expanduser().resolve()
        if not (root/"pyproject.toml").is_file():
            raise FileNotFoundError(f"ACE-Step not installed at {root}. Run setup-extra-engines.ps1 -SkipPiper or select its installed folder.")
        port=choose_ace_port()
        settings=ace_memory_env(profile,precision,manual)
        command=ace_installed_command(root,precision,settings["ACESTEP_DEVICE"])
        cache,env=ace_cache_environment(cache_root,dict(os.environ,**settings))
        env.update(ACESTEP_API_HOST="127.0.0.1",ACESTEP_API_PORT=str(port),PYTHONUNBUFFERED="1")
        # Use the ACE environment, not the Producer application's inherited environment.
        env["VIRTUAL_ENV"]=str(root/".venv")
        env["PATH"]=str(Path(command[0]).parent)+os.pathsep+env.get("PATH","")
        env.pop("PYTHONHOME",None)
        env.pop("PYTHONPATH",None)
        log=cache/"ace-step"/f"server-{port}.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        flags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0
        with log.open("ab") as output:
            output.write(("\n--- ACE-Step launch: "+profile+" | port "+str(port)+" ---\n"+json.dumps(settings,sort_keys=True)+"\n").encode("utf-8"))
            output.flush()
            output.write(("[AI Producer] Existing environment: "+str(command[0])+" (no package sync)\n").encode("utf-8"))
            output.flush()
            proc=subprocess.Popen(command,cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=flags,start_new_session=os.name!="nt")
        _ACE_PROCESSES[port]=(proc,log)
        return {"state":"starting","port":port,"pid":proc.pid,"log":str(log)}


def parse_ace_inventory(payload):
    """Support the native inventory and OpenRouter-compatible response."""
    if not isinstance(payload,dict): raise ValueError("Invalid ACE-Step inventory.")
    if payload.get("object")=="list" and isinstance(payload.get("data"),list):
        models=[]
        for item in payload["data"]:
            name=str(item.get("id","")).removeprefix("acestep/")
            if name: models.append({"name":name,"is_loaded":True})
        return {"models":models,"default_model":None}
    if payload.get("code")!=200 or payload.get("error"):
        raise RuntimeError(str(payload.get("error") or payload))
    data=payload.get("data")
    if not isinstance(data,dict) or not isinstance(data.get("models"),list):
        raise ValueError("Invalid native ACE-Step inventory.")
    return data

def ace_inventory(port):
    # Modern ACE-Step registers an OpenRouter /v1/models before its native
    # route. The dedicated inventory endpoint exposes installed/unloaded models.
    try:
        response=ace_request(port,"/v1/model_inventory",timeout=10)
    except RuntimeError as exc:
        if not str(exc).startswith("ACE-Step HTTP 404:"): raise
        response=ace_request(port,"/v1/models",timeout=10)
    return parse_ace_inventory(response.json())

def ace_models(port):
    return [m["name"] for m in ace_inventory(port).get("models",[]) if m.get("name")]

def ace_initialize(port,model="",lm_model=None):
    data={"slot":1,"init_llm":bool(lm_model)}
    if lm_model: data["lm_model_path"]=lm_model
    if model: data["model"]=model
    return unwrap(ace_request(port,"/v1/init","POST",json=data,timeout=1800))

def ace_installed_lm_models(folder):
    root=Path(folder).expanduser()/"checkpoints"
    if not root.is_dir(): return []
    return sorted(p.name for p in root.glob("acestep-5Hz-lm-*") if p.is_dir() and (p/"config.json").is_file() and any(f.stat().st_size>100_000_000 for pattern in ("*.safetensors","pytorch_model*.bin") for f in p.glob(pattern)))

def ace_result_lyrics(row):
    detail=row.get("result")
    if isinstance(detail,str):
        try: detail=json.loads(detail)
        except ValueError: return ""
    if isinstance(detail,list) and detail and isinstance(detail[0],dict):
        return str(detail[0].get("lyrics") or "")
    return ""

def ace_default_cache():
    """Windows uses the C: user profile by default; deployment can override."""
    if os.name=="nt":
        default=Path(os.environ.get("LOCALAPPDATA",str(Path.home()/"AppData"/"Local")))/"MusicMaker"/"cache"
    else:
        default=Path.home()/".cache"/"music-maker"
    return os.environ.get("MUSIC_CACHE_ROOT") or str(default)

def ace_storage_preflight(cache_root,install_folder):
    """Conservative local disk-space guard; this is not a model size estimate."""
    targets={"System drive":Path(os.environ.get("SystemDrive","C:")+"/") if os.name=="nt" else Path("/"),
             "ACE-Step cache":Path(cache_root).expanduser().resolve(),
             "ACE-Step installation":Path(install_folder).expanduser().resolve()}
    limits={"System drive":2,"ACE-Step cache":5,"ACE-Step installation":2}
    rows=[]
    for label,path in targets.items():
        probe=path
        while not probe.exists() and probe.parent!=probe: probe=probe.parent
        if not probe.exists():
            rows.append({"location":label,"path":str(path),"free_gb":None,"minimum_gb":limits[label],"ok":False})
            continue
        free=shutil.disk_usage(probe).free/(1024**3)
        rows.append({"location":label,"path":str(path),"free_gb":round(free,2),"minimum_gb":limits[label],"ok":free>=limits[label]})
    return rows

def format_timecode(seconds):
    """Format nonnegative audio time as MM:SS.mmm, with millisecond carry."""
    import math
    value=float(seconds)
    if not math.isfinite(value) or value<0: raise ValueError("Invalid audio time.")
    minutes,rest=divmod(round(value*1000),60000)
    secs,millis=divmod(rest,1000)
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"

def parse_timecode(text):
    """Accept MM:SS, MM:SS.d, MM:SS.dd or MM:SS.ddd (also decimal comma)."""
    import re
    match=re.fullmatch(r"([0-9]{1,6}):([0-5][0-9])(?:[.,]([0-9]{1,3}))?",str(text).strip())
    if not match: raise ValueError("Use MM:SS.mmm, e.g. 01:23.456.")
    minutes,seconds,fraction=match.groups()
    millis=int((fraction or "").ljust(3,"0"))
    return (int(minutes)*60000+int(seconds)*1000+millis)/1000

def timecode_in_range(text,minimum,maximum):
    value=parse_timecode(text)
    if not minimum<=value<=maximum+1e-9:
        raise ValueError("Time must be between "+format_timecode(minimum)+" and "+format_timecode(maximum)+".")
    return value

def ace_clip_audio(backing,start,duration):
    """Actually crop the source before uploading to ACE-Step, not just its duration hint."""
    from producer import wav_bytes
    y,sr=sf.read(io.BytesIO(backing),dtype="float32",always_2d=True)
    a=max(0,round(float(start)*sr)); b=min(len(y),a+round(float(duration)*sr))
    if b<=a or (b-a)/sr<9.999: raise ValueError("Selected source excerpt must contain at least 10 seconds.")
    return wav_bytes(y[a:b].T,sr),(b-a)/sr

ACE_VOCAL_BASE_MODEL="acestep-v15-base"

ACE_TRACK_NAMES=("vocals","backing_vocals","guitar","bass","drums","keyboard","synth","strings","percussion","woodwinds","brass","fx")

def ace_supports_base_task(model,task,inventory=None):
    if not model: return False
    for item in (inventory or {}).get("models",[]):
        if item.get("name")==model and "supported_task_types" in item:
            return task in item["supported_task_types"]
    return model==ACE_VOCAL_BASE_MODEL

def ace_supports_lego(model,inventory=None):
    if not model: return False
    for item in (inventory or {}).get("models",[]):
        if item.get("name")==model and "supported_task_types" in item:
            return "lego" in item["supported_task_types"]
    return model==ACE_VOCAL_BASE_MODEL

def ace_mix_vocal_stem(backing_bytes,vocal_bytes,gain=.65,offset=0.):
    """Mix an independently generated stem into an un-rearranged backing excerpt.
    Preserve the backing's samples/timeline in its separate export. No time stretch.
    """
    import librosa
    from producer import wav_bytes
    backing,sr=sf.read(io.BytesIO(backing_bytes),dtype="float32",always_2d=True)
    vocal,vsr=sf.read(io.BytesIO(vocal_bytes),dtype="float32",always_2d=True)
    if not np.isfinite(backing).all() or not np.isfinite(vocal).all():
        raise ValueError("Non-finite audio cannot be mixed.")
    if vsr!=sr:
        vocal=librosa.resample(vocal.T,orig_sr=vsr,target_sr=sr).T
    if vocal.shape[1]!=backing.shape[1]:
        vocal=np.repeat(vocal.mean(axis=1,keepdims=True),backing.shape[1],axis=1)
    shift=round(float(offset)*sr)
    if shift<0:
        vocal=vocal[-shift:]
        shift=0
    aligned=np.zeros_like(backing)
    n=min(len(vocal),max(0,len(backing)-shift))
    if n: aligned[shift:shift+n]=vocal[:n]
    mix=backing+aligned*float(gain)
    peak=float(np.max(np.abs(mix))) if mix.size else 0.
    if peak>1: mix=mix/peak
    return wav_bytes(aligned.T,sr),wav_bytes(mix.T,sr)

def ace_text_encoding_error(value):
    """Do not silently guess missing letters or change exact lyrics."""
    if "\ufffd" in value:
        return "Text contains the Unicode replacement character (�). Paste the original, correctly accented text."
    if re.search(r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})",value):
        return "Text contains a literal Unicode escape. Paste actual accented letters instead."
    if "<|endoftext|>" in value:
        return "Remove the model's internal end-of-text token from the input."
    try:
        value.encode("utf-8",errors="strict")
    except UnicodeEncodeError:
        return "Text contains invalid Unicode. Paste the original text again."
    return None

def ace_quality_profile(model,task,profile):
    """Inference presets, not training. Keep slow CPU previews practical."""
    name=str(model or "").lower()
    turbo="turbo" in name
    base=task=="lego" or "base" in name
    if profile not in ("Preview","Balanced","Studio"): raise ValueError("Unknown quality preset.")
    if turbo:
        return {"steps":8,"guidance":None,"shift":3.0,"infer_method":"ode","use_adg":False}
    steps={"Preview":12,"Balanced":24,"Studio":50}[profile]
    return {"steps":steps,"guidance":7.0 if profile!="Studio" else 8.0,
            "shift":3.0 if profile=="Studio" else 1.0,"infer_method":"ode",
            "use_adg":bool(base and profile=="Studio")}

def ace_submit(port,backing,lyrics,language,prompt,task,duration,bpm,model="",strength=.8,steps=8,start=0.,end=-1.,*,seed=None,guidance=None,shift=None,infer_method=None,use_adg=None,instrumental=False,tracks=None,sample_query=None):
    for label,value in (("Lyrics",lyrics),("Style",prompt)):
        issue=ace_text_encoding_error(value)
        if issue: raise ValueError(f"{label}: {issue}")
    if task not in ("text2music","cover","repaint","lego","extract","complete"): raise ValueError("Unsupported ACE-Step task.")
    if not 10<=float(duration)<=600: raise ValueError("ACE-Step requires 10–600 seconds.")
    data={"prompt":prompt,"lyrics":lyrics,"vocal_language":language,"audio_format":"wav",
          "task_type":task,"thinking":False,"use_format":False,"use_cot_caption":False,"use_cot_language":False,
          "batch_size":1,"inference_steps":int(steps),
          "audio_duration":float(duration),"audio_cover_strength":float(strength)}
    if sample_query:
        if task!="text2music": raise ValueError("Description mode requires text-to-music.")
        issue=ace_text_encoding_error(sample_query)
        if issue: raise ValueError(issue)
        data.update(sample_query=sample_query,sample_mode=True,thinking=True,lyrics="")
    if instrumental:
        data["lyrics"]="[Instrumental]"
        data["instrumental"]=True
    if task in ("extract","complete"):
        if not model: raise ValueError("This mode requires a Base model.")
        selected=list(dict.fromkeys(tracks or []))
        if not selected or any(t not in ACE_TRACK_NAMES for t in selected): raise ValueError("Select supported instruments.")
        if task=="extract":
            if len(selected)!=1: raise ValueError("Extract one stem at a time.")
            data["instruction"]=f"Extract the {selected[0]} track from the audio:"
        else:
            data["instruction"]="Complete the input track with "+", ".join(selected)+":"
    if bpm is not None: data["bpm"]=max(30,min(300,round(bpm)))
    if seed is not None:
        data.update(use_random_seed=False,seed=int(seed))
    if guidance is not None: data["guidance_scale"]=float(guidance)
    if shift is not None: data["shift"]=float(shift)
    if infer_method is not None: data["infer_method"]=infer_method
    if use_adg is not None: data["use_adg"]=bool(use_adg)
    if task!="text2music" and not backing: raise ValueError("This mode requires source audio.")
    if task=="lego":
        if not model: raise ValueError("LEGO requires an explicit compatible base model.")
        data.update(instruction="Generate the vocals track based on the audio context:",repainting_start=0.,repainting_end=-1)
    if model: data["model"]=model
    if task=="repaint":
        if not 0<=start<duration or (end!=-1 and not start<end<=duration): raise ValueError("Invalid repaint interval.")
        data.update(repainting_start=float(start),repainting_end=float(end),chunk_mask_mode="explicit")
    if task=="text2music":
        response=ace_request(port,"/release_task","POST",json=data)
    else:
        response=ace_request(port,"/release_task","POST",data={k:str(v).lower() if isinstance(v,bool) else str(v) for k,v in data.items()},files={"src_audio":("backing.wav",backing,"audio/wav")},timeout=180)
    return unwrap(response)["task_id"]

def ace_status(port,task_id):
    rows=unwrap(ace_request(port,"/query_result","POST",json={"task_id_list":[task_id]},timeout=8))
    if not rows: raise RuntimeError("No matching task found.")
    row=next((x for x in rows if x.get("task_id")==task_id),None)
    if row is None: raise RuntimeError("Task ID not found.")
    return row

def ace_current_task(result,expected_id):
    """Reject stale fragment callbacks after an arrangement or job is replaced."""
    if not isinstance(result,dict): return None
    job=result.get("ace_task")
    if not isinstance(job,dict) or not expected_id or job.get("id")!=expected_id:
        return None
    if "port" not in job: return None
    return job

def ace_log_lines(text):
    """Remove polling access logs and decorative separators, retaining actual messages."""
    import re
    lines=[]
    for raw in str(text or "").splitlines():
        line=raw.strip()
        if not line: continue
        if re.search(r'"(?:GET|POST) /(?:health|query_result|v1/model_inventory|v1/models)(?:[ ?])',line):
            continue
        if re.fullmatch(r"[=\-_*\s]+",line): continue
        if re.search(r"[|\-]\s*[=\-_*]{8,}\s*$",line): continue
        lines.append(line)
    return lines

def ace_log_tail(port,cache_root,max_lines=10):
    """Read bounded tail from the actual local log; never read unrelated remote files."""
    if ace_external_host(): return []
    with _ACE_LOCK:
        tracked=_ACE_PROCESSES.get(port)
    candidates=[Path(cache_root)/"ace-step"/f"server-{port}.log",
                Path(ace_default_cache())/"ace-step"/f"server-{port}.log"]
    if os.name=="nt":
        candidates.extend(Path(root)/"ace-step"/f"server-{port}.log" for root in (r"D:\music_maker_studio\cache",r"F:\music_maker_studio\cache"))
    try:
        # Prefer the actual managed process log over an older file on another drive.
        path=tracked[1] if tracked and tracked[1].is_file() else max((p for p in candidates if p.is_file()),key=lambda p:p.stat().st_mtime,default=None)
        if path is None: return []
        with path.open("rb") as stream:
            stream.seek(0,2)
            offset=max(0,stream.tell()-65536)
            stream.seek(offset)
            if offset: stream.readline()
            return ace_log_lines(stream.read().decode("utf-8",errors="replace"))[-max_lines:]
    except OSError: return []

def ace_log_history(previous,current,max_lines=10):
    """Accumulate distinct API lines for servers without an accessible log file."""
    history=list(previous or [])
    for line in ace_log_lines(current):
        if line not in history: history.append(line)
    return history[-max_lines:]

def ace_progress(row):
    """Read task-local progress in [0,1] and stage, never estimate a percentage."""
    import math
    status=int(row["status"])
    raw=row.get("result")
    if isinstance(raw,str):
        try: raw=json.loads(raw)
        except (ValueError,TypeError): raw=None
    detail=raw[0] if isinstance(raw,list) and raw and isinstance(raw[0],dict) else {}
    p=detail.get("progress",row.get("progress"))
    try:
        p=float(p)
        if not math.isfinite(p) or not 0<=p<=1: p=None
    except (TypeError,ValueError): p=None
    if status==1: p=1.0
    stage=detail.get("stage") or row.get("stage")
    if not stage: stage={0:"queued or running",1:"succeeded",2:"failed"}.get(status,"unknown")
    if status==1: stage="succeeded"
    if status==2: stage="failed"
    return {"status":status,"progress":p,"stage":str(stage),"log":str(row.get("progress_text") or ""),
            "error":str(detail.get("error") or (row.get("error") or (raw if status==2 else "")))}

def ace_eta_seconds(job,progress,now):
    """Estimate from observed task-local progress changes, not queue time."""
    import math
    if progress.get("status")==1: return 0.
    if progress.get("status")!=0 or "queued" in str(progress.get("stage","")).lower(): return None
    p=progress.get("progress")
    if p is None or not math.isfinite(p) or not 0<p<1: return None
    samples=job.setdefault("eta_samples",[])
    if samples and (p<samples[-1][1] or now<samples[-1][0]):
        samples.clear()
    if not samples or p>samples[-1][1]+1e-6:
        samples.append((float(now),float(p)))
        del samples[:-8]
    if len(samples)<2: return None
    first,last=samples[0],samples[-1]
    elapsed=last[0]-first[0]
    change=last[1]-first[1]
    if elapsed<5. or change<.015: return None
    cadence=elapsed/(len(samples)-1)
    if now-last[0]>max(90.,3.*cadence): return None
    eta=(1.-last[1])*elapsed/change
    return max(0.,eta) if math.isfinite(eta) else None

def ace_eta_label(seconds):
    import math
    if seconds is None: return "Estimating…"
    if seconds<=0: return "0 min"
    if seconds<60: return "< 1 min"
    minutes=math.ceil(seconds/60.)
    return f"~{minutes} min"

def ace_audio(port,row):
    if int(row["status"])!=1: raise ValueError("ACE-Step task has not succeeded.")
    result=row["result"]
    if isinstance(result,str): result=json.loads(result)
    if not isinstance(result,list) or not result: raise RuntimeError("No ACE-Step audio result.")
    url=urlsplit(result[0]["file"])
    if url.path!="/v1/audio" or not url.query: raise RuntimeError("Unexpected ACE-Step audio URL.")
    response=ace_request(port,url.path+"?"+url.query,timeout=180)
    blob=response.content
    # Decode and re-encode so the returned data is a valid WAV.
    y,sr=sf.read(io.BytesIO(blob),dtype="float32",always_2d=True)
    if not len(y) or not np.isfinite(y).all(): raise ValueError("ACE-Step returned empty or invalid audio.")
    if float(np.max(np.abs(y)))<1e-5: raise ValueError("ACE-Step returned silence.")
    from producer import wav_bytes
    return wav_bytes(y.T,sr)
