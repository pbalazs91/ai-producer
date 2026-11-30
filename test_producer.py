import numpy as np
import pretty_midi
from producer import syllables,lyric_lines,arrange,make_melody,guitar_tab,ascii_tab,midi_bytes,guide_audio

def test_hungarian_syllabification():
    cases={"szerelem":["sze","re","lem"],"árvíztűrő":["ár","víz","tű","rő"],
           "hosszú":["hosz","szú"],"asszony":["asz","szony"],"vissza":["visz","sza"],
           "magyar":["ma","gyar"],"meggyes":["megy","gyes"],"gép":["gép"],"újra":["új","ra"]}
    for word,expected in cases.items():
        assert syllables(word)==expected
    assert lyric_lines("egy!\nkettő ...","hu")==[["egy"],["ket","tő"]]
    assert syllables("sze·re·tet")==["sze","re","tet"]

def test_arrange():
    y=np.ones((2,22050),dtype=np.float32)
    result,mapping=arrange(y,22050,[{"start":0,"end":1,"repeats":2}])
    assert result.shape==(2,44100)
    assert len(mapping)==2

def test_guitar():
    notes=[pretty_midi.Note(80,40,0,.4),pretty_midi.Note(80,45,0,.4)]
    rows=guitar_tab(notes)
    assert len({r["string"] for r in rows})==2
    assert all(r["fret"] is not None for r in rows)
    assert ascii_tab(rows)

def test_melody():
    sr=22050;t=np.arange(sr*4)/sr
    y=np.sin(2*np.pi*220*t).astype(np.float32)
    midi,timings=make_melody(y,sr,"A gép áll","hu",120,np.arange(0,4,.5))
    assert len(timings)==3
    assert len(midi_bytes(midi))>0
    assert guide_audio(midi,sr,4).shape==(sr*4,)


def test_hungarian_midi_utf8_roundtrip():
    import io
    sr=22050
    y=np.sin(2*np.pi*220*np.arange(sr*4)/sr).astype(np.float32)
    midi,timings=make_melody(y,sr,"Ő tűr, fű nő","hu",120,np.arange(0,4,.5))
    restored=pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes(midi)),charset="utf-8")
    assert [l.text for l in restored.lyrics]==[r["syllable"] for r in timings]


def test_local_singing_render_duration():
    import pytest
    pytest.importorskip("pyworld")
    from vocal_synth import analyse_syllable,render_syllable
    sr=24000
    t=np.arange(sr//2)/sr
    y=np.ascontiguousarray(.2*np.sin(2*np.pi*160*t)+.06*np.sin(2*np.pi*320*t),dtype=np.float64)
    features=analyse_syllable(y,sr)
    f0, spectrum, aperiodicity = features
    assert spectrum.shape == aperiodicity.shape
    assert spectrum.shape[0] == len(f0)
    assert spectrum.shape[1] == 1025  # 24 kHz with CheapTrick f0_floor=65 Hz
    result=render_syllable(features,69,.3,0.,sr)
    assert result.shape==(7200,)
    assert np.isfinite(result).all()
    assert np.max(np.abs(result))>0


def test_ds_project_timing_and_phonemes():
    from neural_vocal import ds_project
    import pytest
    timing=[{"line":1,"syllable":"ő","start":.5,"end":.9,"pitch":69},
            {"line":1,"syllable":"tű","start":1.0,"end":1.4,"pitch":71}]
    with pytest.raises(ValueError): ds_project(timing,[])
    p=ds_project(timing,[{"syllable":"ő","phonemes":"oe"},{"syllable":"tű","phonemes":"t ue"}],"hu")[0]
    assert p["offset"]==.5 and p["lang"]=="hu"
    assert p["ph_seq"]=="oe SP t ue"
    assert p["note_seq"]=="A4 rest B4"
    assert abs(sum(map(float,p["ph_dur"].split()))-.9)<1e-5
    assert float(p["f0_seq"].split()[0])==440.


def test_world_legacy_mismatched_frequency_grid():
    import numpy as np
    import pytest
    pytest.importorskip("pyworld")
    from vocal_synth import match_frequency_grid, render_syllable
    f0=np.full(21,220.,dtype=np.float64)
    sp=np.full((21,1025),0.01,dtype=np.float64)
    ap=np.full((21,513),0.2,dtype=np.float64)
    spec,aper=match_frequency_grid(sp,ap)
    assert spec.shape == aper.shape == (21,1025)
    result=render_syllable((f0,sp,ap),69,0.2,0.,24000)
    assert result.shape == (4800,)
    assert np.isfinite(result).all()


def test_onnx_phrase_and_vocoder_validation():
    import pytest
    import numpy as np
    from onnx_vocal import phrase_inputs,verify_vocoder
    p={"ph_seq":"SP a","ph_dur":"0.1 0.4","f0_seq":"0 220 220 220 220","f0_timestep":0.1}
    inp,phones=phrase_inputs(p,{"SP":1,"a":2},24000,240)
    assert inp["tokens"].tolist()==[[1,2]]
    assert inp["durations"].tolist()==[[10,40]]
    assert inp["f0"].shape==(1,50)
    with pytest.raises(ValueError): phrase_inputs(p,{"SP":1},24000,240)
    with pytest.raises(ValueError): verify_vocoder({"sample_rate":44100},{"sample_rate":24000})
    assert verify_vocoder({"mel_base":10},{"mel_base":"e"})[0]["mel_base"]=="10"


def test_performance_directions_not_sung():
    assert lyric_lines("[Scream]\nLe, rólad! [Chorus]", "hu")==[["Le","ró","lad"]]

def test_hungarian_mapping_checks_actual_inventory():
    from neural_vocal import syllable_mapping
    rows=[{"syllable":"Le,"},{"syllable":"nyúz"},{"syllable":"bő"}]
    tokens={"l":1,"ɛ":2,"ɲ":3,"uː":4,"z":5,"b":6,"øː":7}
    mapped=syllable_mapping(rows,{},tokens,"hu")
    assert [r["phonemes"] for r in mapped]==["l ɛ","ɲ uː z","b øː"]
    assert syllable_mapping(rows,{},{"l":1},"hu")[0]["phonemes"]==""
    assert syllable_mapping(rows,{"le":"BAD"},tokens,"hu")[0]["phonemes"]=="l ɛ"
    assert syllable_mapping(rows,{},{"hu/l":1,"hu/ɛ":2},"hu")[0]["phonemes"]=="hu/l hu/ɛ"


def test_crosslingual_fallback_opt_in():
    from neural_vocal import syllable_mapping
    rows=[{"syllable":"bő"}]
    tokens={"de/b":1,"de/ø":2}
    assert syllable_mapping(rows,{},tokens,"hu")[0]["phonemes"]==""
    assert syllable_mapping(rows,{},tokens,"hu",True)[0]["phonemes"]=="de/b de/ø"

def test_piper_model_discovery_and_ace_loopback(tmp_path):
    from extra_vocal import piper_models,ace_url
    model=tmp_path/"voice.onnx"
    model.touch()
    assert piper_models(tmp_path)==[]
    (tmp_path/"voice.onnx.json").write_text("{}")
    assert piper_models(tmp_path)==[str(model)]
    assert ace_url(8001)=="http://127.0.0.1:8001"


def test_ace_discovery_verifies_service(monkeypatch):
    import extra_vocal as ace
    monkeypatch.setattr(ace,"ace_candidate_ports",lambda:[8001,8017])
    monkeypatch.setattr(ace,"ace_port_busy",lambda port:True)
    def health(port):
        if port==8001: raise RuntimeError("Not ACE-Step")
        return {"status":"ok","service":"ACE-Step API"}
    monkeypatch.setattr(ace,"ace_health",health)
    assert ace.discover_ace_server()==8017
    monkeypatch.setattr(ace,"ace_port_busy",lambda port:False)
    assert ace.discover_ace_server() is None


def test_ace_inventory_formats():
    from extra_vocal import parse_ace_inventory
    assert parse_ace_inventory({"object":"list","data":[]})["models"]==[]
    assert parse_ace_inventory({"object":"list","data":[{"id":"acestep/acestep-v15-turbo"}]})["models"][0]["name"]=="acestep-v15-turbo"
    native={"models":[{"name":"acestep-v15-turbo","is_loaded":False}],"default_model":"acestep-v15-turbo"}
    assert parse_ace_inventory({"code":200,"data":native,"error":None})==native


def test_ace_memory_profiles():
    import pytest
    from extra_vocal import ace_memory_env
    low=ace_memory_env("low_vram")
    assert low["ACESTEP_OFFLOAD_TO_CPU"]=="true"
    assert low["ACESTEP_OFFLOAD_DIT_TO_CPU"]=="true"
    assert low["ACESTEP_INIT_LLM"]=="false"
    assert ace_memory_env("cpu")["ACESTEP_DEVICE"]=="cpu"
    assert ace_memory_env("performance")["ACESTEP_OFFLOAD_TO_CPU"]=="false"
    with pytest.raises(ValueError): ace_memory_env("invalid")


def test_ace_progress_uses_server_values_not_estimates():
    from extra_vocal import ace_progress
    pending=ace_progress({"status":0,"result":"[]"})
    assert pending["progress"] is None
    assert pending["stage"]=="queued or running"
    running=ace_progress({"status":0,"result":'[{"progress":0.42,"stage":"running"}]',"progress_text":"Denoising"})
    assert running["progress"]==0.42
    assert running["stage"]=="running"
    assert running["log"]=="Denoising"
    invalid=ace_progress({"status":0,"result":'[{"progress":500}]'})
    assert invalid["progress"] is None
    assert ace_progress({"status":1,"result":"[]"})["progress"]==1.0
    failed=ace_progress({"status":2,"result":'[{"error":"CUDA out of memory"}]'})
    assert failed["error"]=="CUDA out of memory"
    assert failed["stage"]=="failed"


def test_ace_current_task_rejects_stale_session():
    from extra_vocal import ace_current_task
    assert ace_current_task(None,"old") is None
    assert ace_current_task({},"old") is None
    assert ace_current_task({"ace_task":None},"old") is None
    new={"id":"new","port":8001}
    result={"ace_task":new}
    assert ace_current_task(result,"old") is None
    assert ace_current_task(result,"new") is new
    assert ace_current_task({"ace_task":{"id":"new"}},"new") is None


def test_ace_float32_compatibility_patch():
    import pytest
    from ace_compat import add_cuda_float32_override
    from extra_vocal import ace_memory_env
    source='''def initialize_service(self, resolved_device):
    if resolved_device == "cuda" and gpu_config.is_rocm_available():
        self.dtype = torch.float32
    elif resolved_device == "cuda":
        self.dtype = torch.float16
    else:
        self.dtype = torch.float32
'''
    patched=add_cuda_float32_override(source)
    assert 'os.environ.get("ACESTEP_DTYPE","")' in patched
    assert add_cuda_float32_override(patched) is None
    with pytest.raises(RuntimeError): add_cuda_float32_override("def changed(): pass")
    assert ace_memory_env()["ACESTEP_DTYPE"]=="float32"
    assert ace_memory_env("low_vram","auto")["ACESTEP_DTYPE"]=="auto"


def test_ace_manual_hardware_settings_override_presets():
    import pytest
    from extra_vocal import ace_memory_env
    gpu=ace_memory_env("low_vram","float32",{"device":"cuda","offload":False,"dit_offload":True,"flash":False,"compile":True})
    assert gpu["ACESTEP_DEVICE"]=="cuda"
    assert gpu["ACESTEP_DTYPE"]=="float32"
    assert gpu["ACESTEP_OFFLOAD_TO_CPU"]=="false"
    assert gpu["ACESTEP_OFFLOAD_DIT_TO_CPU"]=="true"
    assert gpu["ACESTEP_USE_FLASH_ATTENTION"]=="false"
    assert gpu["ACESTEP_COMPILE_MODEL"]=="true"
    cpu=ace_memory_env("performance","float32",{"device":"cpu","offload":True,"dit_offload":True,"flash":True})
    assert cpu["ACESTEP_DEVICE"]=="cpu"
    assert cpu["ACESTEP_OFFLOAD_TO_CPU"]=="false"
    assert cpu["ACESTEP_OFFLOAD_DIT_TO_CPU"]=="false"
    assert cpu["ACESTEP_USE_FLASH_ATTENTION"]=="false"
    with pytest.raises(ValueError):
        ace_memory_env("low_vram","float16",{"device":"cpu"})
    assert ace_memory_env("low_vram","float16",{"device":"cuda"})["ACESTEP_DTYPE"]=="float16"


def test_ace_safe_default_is_cpu_fp32():
    import pytest
    from extra_vocal import ace_memory_env, ACE_DEFAULT_PROFILE, ACE_DEFAULT_TEST_SECONDS
    env=ace_memory_env()
    assert ACE_DEFAULT_PROFILE=="cpu"
    assert ACE_DEFAULT_TEST_SECONDS==10.0
    assert env["ACESTEP_DEVICE"]=="cpu"
    assert env["ACESTEP_DTYPE"]=="float32"
    assert env["CUDA_VISIBLE_DEVICES"]==""
    assert env["ACESTEP_INIT_LLM"]=="false"
    for key in ("ACESTEP_OFFLOAD_TO_CPU","ACESTEP_OFFLOAD_DIT_TO_CPU","ACESTEP_USE_FLASH_ATTENTION","ACESTEP_COMPILE_MODEL"):
        assert env[key]=="false"
    assert "CUDA_VISIBLE_DEVICES" not in ace_memory_env("low_vram")
    with pytest.raises(ValueError):
        ace_memory_env("cpu","float16")


def test_audio_timecode_millisecond_precision():
    import pytest
    from extra_vocal import parse_timecode,format_timecode,timecode_in_range
    assert parse_timecode("01:23.456")==83.456
    assert parse_timecode("00:01.2")==1.2
    assert parse_timecode("00:01.23")==1.23
    assert parse_timecode("00:01,234")==1.234
    assert parse_timecode("02:05")==125
    assert format_timecode(83.456)=="01:23.456"
    assert format_timecode(59.9996)=="01:00.000"
    assert timecode_in_range("00:10.001",10,20)==10.001
    for invalid in ("00:60.000","01:00.0001","-00:01.000","abc"):
        with pytest.raises(ValueError): parse_timecode(invalid)
    with pytest.raises(ValueError): timecode_in_range("00:09.999",10,20)
    with pytest.raises(ValueError): timecode_in_range("00:20.001",10,20)


def test_ace_activity_log_history():
    from extra_vocal import ace_log_lines,ace_log_history
    assert ace_log_lines('17:40:35 | WARNING | ====================\nINFO: 127.0.0.1:1234 - "POST /query_result HTTP/1.1" 200 OK\nPreparing inputs')==["Preparing inputs"]
    previous=[f"Step {i}" for i in range(10)]
    assert ace_log_history(previous,"Step 9\nStep 10")==[f"Step {i}" for i in range(1,11)]


def test_ace_lego_vocal_request(monkeypatch):
    import extra_vocal as e
    import pytest
    sent={}
    def request(port,path,method,**kwargs):
        sent.update(kwargs)
        return object()
    monkeypatch.setattr(e,"ace_request",request)
    monkeypatch.setattr(e,"unwrap",lambda r:{"task_id":"vocal-task"})
    assert e.ace_submit(8001,b"wav","szöveg","hu","metal","lego",30,152,model=e.ACE_VOCAL_BASE_MODEL,steps=50)=="vocal-task"
    assert sent["data"]["task_type"]=="lego"
    assert sent["data"]["instruction"]=="Generate the vocals track based on the audio context:"
    assert sent["data"]["lyrics"]=="szöveg"
    assert sent["files"]["src_audio"][1]==b"wav"
    assert e.ace_supports_lego(e.ACE_VOCAL_BASE_MODEL)
    assert not e.ace_supports_lego("acestep-v15-turbo")
    with pytest.raises(ValueError):
        e.ace_submit(8001,b"wav","szöveg","hu","metal","lego",30,152)

def test_ace_lego_mix_keeps_backing_timeline():
    import io
    import numpy as np
    import soundfile as sf
    from producer import wav_bytes
    from extra_vocal import ace_mix_vocal_stem
    sr=22050
    backing=wav_bytes(np.full((2,sr),.2,dtype=np.float32),sr)
    vocal=wav_bytes(np.full(sr//2,.1,dtype=np.float32),sr)
    stem,mix=ace_mix_vocal_stem(backing,vocal,gain=.5,offset=.25)
    y,_=sf.read(io.BytesIO(mix),dtype="float32",always_2d=True)
    b,_=sf.read(io.BytesIO(backing),dtype="float32",always_2d=True)
    assert y.shape==b.shape==(sr,2)
    assert np.allclose(y[:sr//4],b[:sr//4],atol=1e-4)
    assert np.all(y[sr//4:sr//2]>b[sr//4:sr//2])


def test_ace_text_song_no_source_or_forced_tempo(monkeypatch):
    import extra_vocal as e
    import pytest
    sent={}
    def request(port,path,method,**kwargs):
        sent.clear()
        sent.update(kwargs)
        return object()
    monkeypatch.setattr(e,"ace_request",request)
    monkeypatch.setattr(e,"unwrap",lambda r:{"task_id":"song"})
    lyrics="[Verse]\nŐrzöm a fényt\n[Chorus]\nNem múlik el"
    assert e.ace_submit(8001,None,lyrics,"hu","progressive metal","text2music",60,None,seed=42,guidance=7.)=="song"
    assert sent["json"]["lyrics"]==lyrics
    assert sent["json"]["vocal_language"]=="hu"
    assert sent["json"]["audio_duration"]==60
    assert sent["json"]["seed"]==42
    assert sent["json"]["use_random_seed"] is False
    assert sent["json"]["guidance_scale"]==7.
    assert "bpm" not in sent["json"]
    assert "files" not in sent
    with pytest.raises(ValueError):
        e.ace_submit(8001,None,lyrics,"hu","metal","cover",60,None)

def test_ace_audio_rejects_silence(monkeypatch):
    import extra_vocal as e
    import numpy as np
    import pytest
    from types import SimpleNamespace
    from producer import wav_bytes
    monkeypatch.setattr(e,"ace_request",lambda *a,**k:SimpleNamespace(content=wav_bytes(np.zeros(22050,dtype=np.float32),22050)))
    with pytest.raises(ValueError,match="silence"):
        e.ace_audio(8001,{"status":1,"result":[{"file":"/v1/audio?path=output.wav"}]})


def test_ace_cleanup_only_dedicated_temporary_files(tmp_path,monkeypatch):
    import extra_vocal as e
    cache=tmp_path/"cache"
    install=tmp_path/"ace"
    library=tmp_path/"library"
    monkeypatch.setenv("MUSIC_LIBRARY_ROOT",str(library))
    monkeypatch.setenv("MUSIC_DEPLOY_MODE","0")
    monkeypatch.setattr(e,"ace_external_host",lambda:None)
    monkeypatch.setattr(e,"discover_ace_server",lambda:None)
    monkeypatch.setattr(e,"stop_managed_ace_server",lambda:[])
    remove=[cache/"acestep-temp"/"nested"/"render.wav",cache/"acestep-temp"/"job.json",cache/"temp"/"api_audio"/"old.wav"]
    keep=[cache/"huggingface"/"model.safetensors",cache/"temp"/"other_app.dat",install/"checkpoints"/"model.safetensors",library/"saved.wav"]
    for p in remove+keep:
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(b"abc")
    result=e.ace_clear_render_files(cache,install)
    assert result["files"]==3 and result["bytes"]==9
    assert all(not p.exists() for p in remove)
    assert all(p.exists() for p in keep)


def test_failed_project_reopens_with_source_and_settings(tmp_path,monkeypatch):
    from project_library import save_project,load_project,list_projects,update_project_status
    monkeypatch.setenv("MUSIC_LIBRARY_ROOT",str(tmp_path))
    source=b"reference-audio"
    settings={"project_lyrics":"Őrzöm a fényt","ace_prompt":"metal","ace_prompt_review":"metal",
              "project_language":"hu","ace_task_mode":"cover","ace_quality_profile":"Balanced",
              "ace_custom_timecode_600.0":"03:30.000","ace_source_strength":.85,"ace_seed":42,
              "unrelated_secret":"not saved"}
    arrangement={"source":"test","direct":True,"lyrics":"Őrzöm a fényt","language":"hu","arranged":source,"duration":210.0,"timings":[]}
    project=save_project(None,"Metal demo",settings,source,"demo.wav",arrangement,"preparing")
    update_project_status(project,"rendering",{"id":"job"})
    update_project_status(project,"failed",{"error":"timeout"})
    m,restored,arr=load_project(project)
    assert m["status"]=="failed" and m["attempt"]["error"]=="timeout"
    assert m["settings"]["project_lyrics"]==settings["project_lyrics"]
    assert m["settings"]["ace_prompt"]=="metal" and m["settings"]["ace_task_mode"]=="cover"
    assert "unrelated_secret" not in m["settings"]
    assert restored.name=="demo.wav" and restored.getvalue()==source and arr["arranged"]==source
    assert len(list((tmp_path/"projects"/project).glob("*.wav")))==1
    assert list_projects()[0]["id"]==project
    update_project_status(project,"success",{"id":"job2"},b"generated")
    m,_,arr=load_project(project)
    assert m["status"]=="success" and arr["ace_song"]==b"generated"

def test_ace_two_hour_timeout():
    import extra_vocal as e
    assert e.ace_memory_env("cpu")["ACESTEP_GENERATION_TIMEOUT"]=="7200"


def test_yue2_request_and_project_reload(tmp_path,monkeypatch):
    import pytest
    from yue2_engine import make_request,TIMEOUT
    from project_library import save_project,load_project
    monkeypatch.setenv("MUSIC_LIBRARY_ROOT",str(tmp_path))
    req=make_request("nu metal","Őrzöm a fényt",30,24,42,"","full")
    assert req["lyrics"]=="Őrzöm a fényt" and req["output_format"]=="wav24"
    assert req["lm_seed"]==42 and req["lm_batch_size"]==1 and TIMEOUT==7200
    with pytest.raises(ValueError): make_request("","",30,24,42)
    pid=save_project(None,"YuE2 demo",{"yue2_project":True,"yue2_lyrics":req["lyrics"],"yue2_style":req["style"],"yue2_steps":24,"yue2_generate":True},None,"",None)
    m,source,_=load_project(pid)
    assert source is None and m["settings"]["yue2_project"] is True
    assert m["settings"]["yue2_lyrics"]==req["lyrics"] and "yue2_generate" not in m["settings"]
