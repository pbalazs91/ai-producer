"""Run in the upstream Tsumugi virtual environment, not the Producer venv."""
import sys
from pathlib import Path
import pretty_midi
from instrument_agnostic_amt.cli.infer_stem import run_stem_separated_transcription

def main():
    audio, target, root = map(Path, sys.argv[1:4])
    result = run_stem_separated_transcription(
        audio, output_root=root, low_vram_mode=True, window_batch_size=1,
        transcribe_drum_stems=False, refine_instruments=False,
        predict_velocity=False, predict_beat_chord=False, beat_source="tsumugi",
        vocal_melody_source="tsumugi", device="auto", amp=False,
        semi_crf_backend="auto")
    candidates = sorted(p for p in Path(result["stem_midi_dir"]).glob("*.mid")
                        if "guitar" in p.stem.lower())
    if not candidates:
        raise RuntimeError("No guitar MIDI stem found. Try an isolated guitar file.")
    midi = pretty_midi.PrettyMIDI()
    for path in candidates:
        source=pretty_midi.PrettyMIDI(str(path))
        midi.instruments.extend(x for x in source.instruments if not x.is_drum and x.notes)
    if not midi.instruments:
        raise RuntimeError("No guitar notes detected.")
    midi.write(str(target))

if __name__=="__main__":
    main()
