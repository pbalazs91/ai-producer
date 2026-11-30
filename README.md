# Music Maker — AI Producer

Windows-first browser UI with an optional private Docker deployment. ACE-Step is the default music engine. No paid API or cloud processing is required for local use. Internet is needed initially to install dependencies and optionally Tsumugi model weights.

## Installation on Windows

1. Install Python 3.12 (winget install -e --id Python.Python.3.12) and Git.
2. Clone this branch (ai-producer).
3. Open this directory and double-click install.bat. It installs the isolated environment and runs syntax and smoke tests.
4. Double-click start.bat and open http://127.0.0.1:7862 if the browser does not open automatically.

If you already cloned the repository, fetch the branch rather than overwrite existing files.
The app uses its own venv and does not change the Tsumugi environment. To use the optional Tsumugi guitar model, install the engine from ../tsumugi-studio/start.bat first.

## Safe defaults
Fresh local sessions use CPU-only FP32, no Flash Attention, no compilation, no language model, and a 10-second compatibility test (8 inference steps). This avoids the known FP16/CUDA overflow on older GTX GPUs; it is not a guarantee of inference success and requires sufficient system RAM, storage, and compatible model weights. CPU inference may be slow. **Restore safe defaults** resets those settings without deleting the current project; then **Prepare & continue** applies them. Select GPU low VRAM (FP32) for faster hardware when appropriate. For an external deployed engine configure its hardware separately.

## Quick workflow
1. **Source & lyrics:** upload and enter the lyrics, then Next.
2. **Arrangement:** select Create arrangement & continue. The Preview tab opens automatically.
3. **Preview:** listen to the guide and continue to Vocal engine.
4. **Vocal engine:** ACE-Step is selected by default. Choose hardware and model, then Prepare & continue. For a local server this starts/restarts the verified server when necessary, checks readiness, and initializes the model. Generate audio; on success the Export tab opens automatically if you are still on the generation tab.
5. **Export:** listen to the original and generated recording, download generated WAV, rendered vocals, arrangement, lyrics and guide files.

Reset project clears the current session's input and results and returns to the first tab. Local ACE-Step and its hardware preferences are retained; reset is disabled while a generation is being monitored.

## Streamlit Community Cloud

Click **Deploy to Streamlit** in the local UI, or [open the prefilled deployment form](https://share.streamlit.io/deploy?repository=pbalazs91%2Fai-producer&branch=main&mainModule=app.py). Sign in and authorize GitHub access to the private repository; the application does not store GitHub credentials.

- Repository: `pbalazs91/ai-producer`
- Branch: `main`
- Main file path: `app.py`
- Python: 3.12 recommended.

The repository includes Python and Linux system dependencies. Choose private app visibility. The hosted UI supports source/lyrics, arrangement, guide and export. ACE-Step requires a separately deployed inference service accessible to the hosted UI, configured by the operator. Do not expose an unauthenticated ACE-Step API directly to the internet; a secure authenticated gateway or private-network hosting is needed. A localhost engine on the Windows workstation cannot be reached by Community Cloud. Without a configured reachable engine, generation is unavailable. The actual Community Cloud build and inference have not been verified.

## Private Docker deployment
From the ai-producer directory:

```sh
docker compose up --build -d
```

Open http://127.0.0.1:7862. The image contains the web UI and CPU-side audio processing dependencies, not ACE-Step model weights, CUDA, or third-party voicebanks. ACE-Step must run separately as an operator-managed service reachable from the container. Before starting Compose, set MUSIC_ACE_HOST and optionally MUSIC_ACE_PORT (default 8001) in the shell or a local .env file. Use a private network hostname; for an engine on the Docker host use host.docker.internal and configure the engine to listen on an interface reachable by the container, restricted by the firewall. The API endpoint is fixed by the operator, not supplied by browser users. Uploaded audio is sent to that configured engine. Hardware options for a separately deployed engine are set on the engine host.

The Compose port is bound to loopback intentionally. For remote private access, use an SSH tunnel or an authenticated HTTPS reverse proxy. Do not expose the app or ACE-Step API directly to the public internet. This is a trusted single-user workstation, not an authenticated multi-tenant SaaS. Optional native desktop/Windows model workflows are not bundled in the container. The Docker configuration is provided as deployment source and has not been built or smoke-tested here.

## Producer workflow
- Upload the music, paste the finished lyrics. Choose Hungarian or English syllabification.
- The app estimates beat and tempo. Edit the source section table, add/delete/duplicate rows, set section repetitions or change tempo while approximately preserving pitch.
- Generate a vocal melody based on local pitch-class energy, rhythm and a configurable vocal range. Choose a different variation to explore alternative melodies.
- If the lyrics do not fit, the app may repeat a selected section up to configured limits. Original text is saved verbatim in TXT; syllabification is approximate.
- Preview backing, guide tone and combined mix. Export WAV, MIDI with lyric events, timing CSV, arrangement mapping JSON and UTF-8 UST for importing in OpenUtau (voicebank dependent).
- Guide audio is a tone. For audible sung words, install [eSpeak NG](https://github.com/espeak-ng/espeak-ng/releases) (Windows x64 MSI), run install.bat again for pyworld, generate an arrangement, and click Synthesize sung lyrics. Select the executable manually if it is not detected. The local WORLD vocoder retunes speech syllables to MIDI notes and aligns their duration. Choose neutral, male or female eSpeak voice variant, vibrato and mix gain. Export vocals or the complete mix as WAV. Output is intentionally robotic and syllable boundaries may sound unnatural; no neural voicebank or realistic metal growls are included. UST remains available for external singing engines.

## Guitar tab
- Choose a guitar MIDI track, isolated guitar audio for monophonic pYIN transcription, optional real Tsumugi guitar_v1_5 inference, or full-song stem separation and guitar transcription with the installed Tsumugi engine.
- Supports standard E, drop D, D standard, drop C, custom six-string tuning, adjustable max fret.
- Exports ASCII tablature, timed string/fret CSV and guitar MIDI. Not a Guitar Pro file, no bends or articulation inference. Fretting is heuristic; verify chords and playability.
- Full-song mode automatically uses the installed Tsumugi engine to separate and transcribe the guitar; it may be slow. The sibling Tsumugi Studio can also export separate stems. Distorted/polyphonic guitar transcription can be inaccurate.

## Scope / limitations
This is a working algorithmic MVP source implementation, not a fully trained AI arranger or Suno clone. No automatic vocal separation, chord progression inference, song-semantic section classification, new riff composition, natural neural singing synthesis, or automatic metal scream generation. No original sample library reconstruction. Section changes operate on backing audio, not individual instruments. The UI offers exports, not a DAW piano roll. Lyrics are not rewritten. Beat detection, English/Hungarian syllabification, vocal melody and tabs are estimates; no guarantee of exact reconstruction.
Smoke tests are provided; Windows execution and model inference were not verified before publishing. Initial analysis can be slow, especially on CPU. The 10-minute input and 30-minute arrangement limits are safeguards. Use only audio and voicebanks you are permitted to process.

Hungarian lyric events are exported as UTF-8 MIDI metadata. Some older MIDI software may display non-ASCII text incorrectly; use the UTF-8 TXT, CSV or UST export for exact text.

## Neural singing integration
Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-engines.ps1` from the ai-producer directory to install the DiffSinger repository and OpenUtau, and list available OpenUtau vocoder packages without gh. The script does not install a voicebank or choose a possibly incompatible vocoder. Use -SkipDiffSinger / -SkipOpenUtau / -SkipVocoders to install components individually. Install GPU-compatible PyTorch in the DiffSinger environment separately if necessary.

Select **DiffSinger (native checkpoint)** after generating the arrangement. Native PyTorch acoustic checkpoint directories require config.yaml, .ckpt, phoneme dictionary, matching vocoder configured by the model, and optional variance checkpoint. Only use trusted models. Select the model and language/speaker IDs; fill missing phoneme mappings with symbols supported by that model. Export DS or render directly. Some acoustic models require variance parameters; choose a compatible variance model. The adapter creates explicit note-aligned phoneme durations and F0 (heuristic), not trained Hungarian G2P. Native rendering requires the upstream CLI and is not compatible with ONNX-only voicebanks. No Hungarian neural voicebank is bundled or verified.

Select **OpenUtau (voicebank workflow)** to save UST + backing WAV and launch the installed editor. Install the matching voicebank and vocoder package in OpenUtau, select its phonemizer, render/export vocals as WAV, then import into Producer for alignment and mixing. This is a desktop bridge, not unattended OpenUtau rendering. The .oudep package is an OpenUtau dependency, not a native DiffSinger PyTorch checkpoint. Check each model's usage restrictions (some community vocoders are noncommercial). The old eSpeak/WORLD mode and Tsumugi guitar module remain available. No Windows end-to-end rendering or actual checkpoint testing has been performed.

## Direct ONNX voicebank mode
Update requirements.txt, then choose DiffSinger (ONNX voicebank). Extract a trusted DiffSinger voicebank ZIP into D:\\music_maker_studio\\voicebanks or enter the full path to its acoustic dsconfig.yaml. Extract the matching .oudep (ZIP format) to a directory and select its vocoder.yaml, unless bundled under dsvocoder. No native .ckpt or OpenUtau process is needed for supported acoustic/vocoder signatures. Select device, speaker, and exact phoneme tokens. The CPU provider is installed by default; optional CUDA or DirectML requires a compatible ONNX Runtime package and drivers (do not install competing runtime packages in the same environment). Direct inference uses explicit heuristic phoneme durations and F0; learned linguistic/duration/pitch/variance predictors are not implemented. Models requiring variance inputs need valid model-specific manual values or the existing OpenUtau workflow. No voicebank is bundled and no real voicebank inference has been tested. Check model and vocoder licenses.

## Additional local voice engines
Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-extra-engines.ps1 -SkipACE` to install Piper and download Anna, Berta and Imre Hungarian voice models. Select **Piper + WORLD (Hungarian)** and a downloaded model in the Vocal engine dropdown. This retunes speech syllables, not a trained singing model. For ACE-Step, run the setup script with -SkipPiper, then start-ace.bat in a separate window. The ACE-Step mode connects exclusively to localhost:8001; check the server, choose its model and cover/repaint/text2music, submit, then check status and export the complete generated song. ACE-Step may change the backing; the original is preserved. Its installation/model initialization is hardware dependent. For ONNX DiffSinger, opt into Cross-language approximation in the phoneme matching dropdown; only actual bank tokens are used, so some syllables may remain unresolved and pronunciation can be inaccurate. Voice/model licenses apply. These integrations have not been tested end-to-end on Windows.

### Start ACE-Step from AI Producer
Choose the ACE-Step engine after generating an arrangement. The Start ACE-Step server button finds an existing verified local ACE-Step API, or launches the installed ACE-Step repository via uv on the first available port starting at 8001. The Check ACE-Step server button re-discovers the service and its models. The UI disables generation until the API responds. The default installation folder is on D: and can be changed. Logs and caches are written below D:\\music_maker_studio\\cache by default. Local port discovery checks common ports and Python/uv listener ports through psutil, subject to OS permissions; it does not scan remote hosts. Port selection is best effort (another program can bind between selection and launch). The first launch may download model weights. Windows runtime verification is still required.


## Standalone repository

Clone `https://github.com/pbalazs91/ai-producer.git`, run `install.bat` once, then `start.bat`. Models and local projects are not tracked. YuE2: run `setup-yue2.ps1` and select the engine in Music model / engine. The local project library survives temporary render cleanup. Render deadline: two hours.
