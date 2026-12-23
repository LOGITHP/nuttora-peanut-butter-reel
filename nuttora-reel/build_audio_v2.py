#!/usr/bin/env python3
"""
Nuttora Peanut Butter 48s Reel — Audio & Music Master v2
Synthesizes warm HD voiceover (en-US-AvaMultilingualNeural, fallback Emma),
applies studio vocal polish, ducks a real royalty-free acoustic guitar bed
under speech with smooth sidechain compression + end-card swell/fade, and
masters to assets/audio/audio_master_48s.wav (48 kHz stereo, exact 48.00s).
"""

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "assets" / "audio"
MUSIC_MP3 = AUDIO_DIR / "music_bed.mp3"
VO_BUS_WAV = AUDIO_DIR / "vo_bus_48s.wav"
OUT_MASTER_WAV = AUDIO_DIR / "audio_master_48s.wav"
VO_SCHEDULE_JSON = AUDIO_DIR / "vo_schedule.json"
VO_META_JSON = AUDIO_DIR / "vo_meta.json"

TOTAL_DUR = 48.0
SAMPLE_RATE = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()

PRIMARY_VOICE = "en-US-AvaMultilingualNeural"
FALLBACK_VOICE = "en-US-EmmaMultilingualNeural"

# Adjustable via env or CLI if needed after auditioning music RMS profile
MUSIC_OFFSET = float(os.environ.get("NUTTORA_MUSIC_OFFSET", "0.0"))
# Pre-sidechain music gain relative to -16 LUFS normalized bed (tuned below)
MUSIC_BASE_DB = float(os.environ.get("NUTTORA_MUSIC_BASE_DB", "-3.5"))

LINES = [
    {
        "id": "vo_01",
        "start": 0.25,
        "beat_start": 0.0,
        "beat_end": 3.5,
        "rate": -3,
        "text": "Nuttora. Crafted by nature.",
    },
    {
        "id": "vo_02",
        "start": 3.80,
        "beat_start": 3.5,
        "beat_end": 7.5,
        "rate": -2,
        "text": "Meet our newest creation \u2014 Nuttora Peanut Butter.",
    },
    {
        "id": "vo_03",
        "start": 7.75,
        "beat_start": 7.5,
        "beat_end": 13.0,
        "rate": -3,
        "text": "Clear glass. Matte forest lid. Cotton-feel label.",
    },
    {
        "id": "vo_04",
        "start": 13.45,
        "beat_start": 13.0,
        "beat_end": 17.5,
        "rate": -2,
        "text": "Thoughtfully crafted for your morning table.",
    },
    {
        "id": "vo_05",
        "start": 17.85,
        "beat_start": 17.5,
        "beat_end": 21.5,
        "rate": -2,
        "text": "Small-batch roasted peanuts, with zero palm oil.",
    },
    {
        "id": "vo_06",
        "start": 21.75,
        "beat_start": 21.5,
        "beat_end": 26.3,
        "rate": -3,
        "text": "Rich, silky texture \u2014 naturally sweetened, never heavy.",
    },
    {
        "id": "vo_07",
        "start": 26.60,
        "beat_start": 26.3,
        "beat_end": 30.8,
        "rate": -3,
        "text": "Classic Creamy, Dark Crunch, or Jaggery Gold.",
    },
    {
        "id": "vo_08",
        "start": 31.05,
        "beat_start": 30.8,
        "beat_end": 36.2,
        "rate": -3,
        "text": "Three spreads, one honest name. Nuttora Peanut Butter.",
    },
    {
        "id": "vo_09",
        "start": 36.45,
        "beat_start": 36.2,
        "beat_end": 41.2,
        "rate": -2,
        "text": "Launching at just two ninety-nine for three fifty grams.",
    },
    {
        "id": "vo_10",
        "start": 41.45,
        "beat_start": 41.2,
        "beat_end": 48.0,
        "rate": -4,
        "text": "Purely roasted. Honestly spread. Nuttora.",
    },
]

VOCAL_POLISH_FILTER = ",".join([
    # Gentle leading/trailing silence trim preserving breath/tail
    "silenceremove=start_periods=1:start_silence=0.06:start_threshold=-45dB",
    "areverse",
    "silenceremove=start_periods=1:start_silence=0.14:start_threshold=-45dB",
    "areverse",
    # Studio vocal polish
    "highpass=f=85",
    "equalizer=f=190:t=q:w=1.2:g=2.5",
    "equalizer=f=3400:t=q:w=1.4:g=1.8",
    "equalizer=f=6800:t=q:w=2.0:g=-1.8",
    "treble=g=1.5:f=11000",
    "acompressor=threshold=-20dB:ratio=2.4:attack=15:release=140:makeup=2",
])


def run_ff(args, check=True):
    cmd = [FF, "-hide_banner", "-y"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}):\n{' '.join(cmd)}\n{proc.stderr[-1500:]}")
    return proc


def get_duration(path: Path) -> float:
    proc = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not read duration for {path}:\n{proc.stderr[-500:]}")
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + s


def measure_ebur128(path: Path) -> dict:
    proc = subprocess.run(
        [FF, "-hide_banner", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    err = proc.stderr
    res = {"duration": None, "I": None, "LRA": None, "TP": None, "raw_summary": ""}
    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", err)
    if dm:
        res["duration"] = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
    sm = re.search(r"Summary:(.*)", err, re.S)
    if sm:
        summ = sm.group(1)
        res["raw_summary"] = summ.strip()
        im = re.search(r"\bI:\s*([-\d.]+)\s*LUFS", summ)
        lm = re.search(r"\bLRA:\s*([-\d.]+)\s*LU", summ)
        pm = re.search(r"Peak:\s*([-\d.]+)\s*dBFS", summ)
        if im:
            res["I"] = float(im.group(1))
        if lm:
            res["LRA"] = float(lm.group(1))
        if pm:
            res["TP"] = float(pm.group(1))
    return res


def measure_segment_rms(path: Path, start: float, end: float) -> float:
    dur = max(0.05, end - start)
    proc = subprocess.run(
        [
            FF, "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
            "-i", str(path), "-af", "astats=metadata=0:reset=0", "-f", "null", "-"
        ],
        capture_output=True,
        text=True,
    )
    matches = re.findall(r"RMS level dB:\s*([-\d.inf]+)", proc.stderr)
    if not matches:
        return -99.0
    val = matches[-1]
    if "inf" in val.lower():
        return -99.0
    return float(val)


def fmt_rate(rate_pct: int) -> str:
    return f"{rate_pct:+d}%"


async def synth_line(text: str, out_mp3: Path, voice: str, rate_pct: int, max_attempts: int = 5) -> str:
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=fmt_rate(rate_pct))
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 1500:
                return voice
            raise RuntimeError(f"TTS output too small ({out_mp3.stat().st_size if out_mp3.exists() else 0} bytes)")
        except Exception as exc:
            last_err = exc
            wait_s = min(8, 1.5 * attempt)
            print(f"  [retry {attempt}/{max_attempts}] {voice} failed: {exc} (waiting {wait_s:.1f}s)")
            await asyncio.sleep(wait_s)
    raise RuntimeError(f"TTS failed for {voice} after {max_attempts} attempts: {last_err}")


def polish_clip(raw_mp3: Path, out_wav: Path) -> float:
    run_ff([
        "-i", str(raw_mp3),
        "-af", VOCAL_POLISH_FILTER,
        "-ar", str(SAMPLE_RATE),
        "-ac", "2",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ])
    return get_duration(out_wav)


async def generate_all_vo() -> tuple[str, list[dict]]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    chosen_voice = PRIMARY_VOICE
    # Test primary voice availability on vo_01; fall back only if primary fails persistently
    results = []

    for i, item in enumerate(LINES):
        lid = item["id"]
        text = item["text"]
        rate_pct = item["rate"]
        start = item["start"]
        next_start = LINES[i + 1]["start"] if i + 1 < len(LINES) else 47.60
        max_end = min(item["beat_end"], next_start) - 0.12
        if lid == "vo_10":
            # Leave generous tail for the final logo hold / music swell before 48s fade-out
            max_end = 47.00

        raw_mp3 = AUDIO_DIR / f"{lid}_raw.mp3"
        out_wav = AUDIO_DIR / f"{lid}.wav"

        print(f"[{lid}] Synthesizing ({chosen_voice}, rate={fmt_rate(rate_pct)}): {text}")
        try:
            used_voice = await synth_line(text, raw_mp3, chosen_voice, rate_pct)
        except RuntimeError:
            if chosen_voice == PRIMARY_VOICE and i == 0:
                print(f"  Primary voice {PRIMARY_VOICE} failed; falling back to {FALLBACK_VOICE}")
                chosen_voice = FALLBACK_VOICE
                used_voice = await synth_line(text, raw_mp3, chosen_voice, rate_pct)
            else:
                raise

        dur = polish_clip(raw_mp3, out_wav)
        end = start + dur

        # Adjust rate upward (or nudge start slightly within beat) if clip spills past beat window
        tries = 0
        while end > max_end and tries < 4:
            tries += 1
            rate_pct += 5
            print(f"  [{lid}] Overrun ({end:.2f}s > {max_end:.2f}s), re-synthesizing at rate={fmt_rate(rate_pct)}")
            await synth_line(text, raw_mp3, used_voice, rate_pct)
            dur = polish_clip(raw_mp3, out_wav)
            end = start + dur
            if end > max_end and start > item["beat_start"] + 0.15:
                nudge = min(start - (item["beat_start"] + 0.10), end - max_end + 0.05)
                start = round(start - nudge, 3)
                end = start + dur

        if end > item["beat_end"]:
            raise RuntimeError(f"{lid} still exceeds beat_end ({end:.2f}s > {item['beat_end']:.2f}s)")
        if i + 1 < len(LINES) and end > LINES[i + 1]["start"] - 0.05:
            raise RuntimeError(f"{lid} still crowds next line ({end:.2f}s vs {LINES[i+1]['start']:.2f}s)")

        results.append({
            "id": lid,
            "text": text,
            "voice": used_voice,
            "rate": fmt_rate(rate_pct),
            "duration": round(dur, 3),
            "file": f"assets/audio/{lid}.wav",
            "beat_start": item["beat_start"],
            "beat_end": item["beat_end"],
            "start": round(start, 3),
            "end": round(end, 3),
        })
        print(f"  -> {lid}.wav: {start:.2f}s .. {end:.2f}s (dur {dur:.2f}s, window {item['beat_start']:.1f}-{item['beat_end']:.1f}s)")

    return chosen_voice, results


def build_vo_bus(lines: list[dict], out_wav: Path):
    inputs = []
    fc_parts = []
    mix_labels = []
    for idx, line in enumerate(lines):
        inputs.extend(["-i", str(ROOT / line["file"])])
        delay_ms = int(round(line["start"] * 1000))
        lbl = f"v{idx}"
        # Keep unity gain on every VO clip; resample guard to 48kHz stereo
        fc_parts.append(
            f"[{idx}:a]aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume=1.0[{lbl}]"
        )
        mix_labels.append(f"[{lbl}]")

    fc_parts.append(
        "".join(mix_labels)
        + f"amix=inputs={len(lines)}:normalize=0:duration=longest:dropout_transition=0,"
        + f"apad=whole_dur={TOTAL_DUR:.3f},atrim=0:{TOTAL_DUR:.3f},asetpts=PTS-STARTPTS[vo]"
    )
    run_ff(
        inputs
        + [
            "-filter_complex", ";".join(fc_parts),
            "-map", "[vo]",
            "-t", f"{TOTAL_DUR:.3f}",
            "-ar", str(SAMPLE_RATE),
            "-ac", "2",
            "-c:a", "pcm_f32le",
            str(out_wav),
        ]
    )


def mix_master(vo_bus: Path, music_mp3: Path, out_wav: Path) -> dict:
    if not music_mp3.exists() or music_mp3.stat().st_size < 500_000:
        raise FileNotFoundError(f"Missing or invalid music bed (>500KB required): {music_mp3}")

    music_info = measure_ebur128(music_mp3)
    print(f"Music source: {music_mp3.name} | dur={music_info['duration']:.2f}s | I={music_info['I']} LUFS | TP={music_info['TP']} dBFS")

    # Pre-normalize music to -16 LUFS so MUSIC_BASE_DB gives a consistent warm bed level,
    # then duck smoothly under voiceover via sidechaincompress and add gentle intro/end-card shaping.
    music_norm_wav = AUDIO_DIR / "_music_48s_norm.wav"
    music_duck_wav = AUDIO_DIR / "_music_48s_ducked.wav"
    pre_mix_wav = AUDIO_DIR / "_mix_pre_norm.wav"

    # If music track is shorter than TOTAL_DUR + offset, loop seamlessly
    music_dur = music_info["duration"] or get_duration(music_mp3)
    need_loop = (music_dur - MUSIC_OFFSET) < (TOTAL_DUR + 0.5)
    loop_args = ["-stream_loop", "-1"] if need_loop else []

    # Gentle loudness trim on music so it sits consistently before sidechain
    src_lufs = music_info["I"] if music_info["I"] is not None else -14.0
    gain_to_ref_db = (-15.0 - src_lufs) + MUSIC_BASE_DB

    # Slight end-card warmth swell (44.0-46.2s) before smooth 1.8s fade-out ending at 48.0s
    swell_expr = (
        "if(between(t,44.2,46.2), 1+0.32*(t-44.2)/2.0, "
        "if(gt(t,46.2), 1.32, 1.0))"
    )
    music_chain = (
        f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
        f"atrim=start={MUSIC_OFFSET:.3f}:duration={TOTAL_DUR:.3f},asetpts=PTS-STARTPTS,"
        f"highpass=f=45,"
        # Carve tiny vocal-clarity pocket (2.4 kHz, -2.5 dB) so acoustic guitar hugs VO without masking
        f"equalizer=f=2400:t=q:w=1.1:g=-2.5,"
        f"volume={gain_to_ref_db:.2f}dB,"
        f"volume='{swell_expr}':eval=frame,"
        f"afade=t=in:st=0:d=0.30,"
        f"afade=t=out:st={TOTAL_DUR - 1.8:.3f}:d=1.80"
    )
    run_ff(
        loop_args + [
            "-i", str(music_mp3),
            "-af", music_chain,
            "-t", f"{TOTAL_DUR:.3f}",
            "-ar", str(SAMPLE_RATE),
            "-ac", "2",
            "-c:a", "pcm_f32le",
            str(music_norm_wav),
        ]
    )

    # Apply sidechain compression so music ducks smoothly under Ava's speech and swells in gaps
    run_ff([
        "-i", str(music_norm_wav),
        "-i", str(vo_bus),
        "-filter_complex",
        "[0:a][1:a]sidechaincompress=threshold=0.03:ratio=4:attack=120:release=450:makeup=1[mus]",
        "-map", "[mus]",
        "-t", f"{TOTAL_DUR:.3f}",
        "-ar", str(SAMPLE_RATE),
        "-ac", "2",
        "-c:a", "pcm_f32le",
        str(music_duck_wav),
    ])

    # Combine VO (unity 1.0) + ducked music (unity 1.0)
    run_ff([
        "-i", str(vo_bus),
        "-i", str(music_duck_wav),
        "-filter_complex",
        "[0:a][1:a]amix=inputs=2:normalize=0:duration=first:dropout_transition=0,"
        f"apad=whole_dur={TOTAL_DUR:.3f},atrim=0:{TOTAL_DUR:.3f},asetpts=PTS-STARTPTS[mix]",
        "-map", "[mix]",
        "-t", f"{TOTAL_DUR:.3f}",
        "-ar", str(SAMPLE_RATE),
        "-ac", "2",
        "-c:a", "pcm_f32le",
        str(pre_mix_wav),
    ])

    # Two-pass loudnorm to exact I=-15.5 LUFS, TP=-1.0 dBTP, LRA=8
    p1 = subprocess.run(
        [
            FF, "-hide_banner", "-i", str(pre_mix_wav),
            "-af", "loudnorm=I=-15.5:TP=-1.0:LRA=8:print_format=json",
            "-f", "null", "-"
        ],
        capture_output=True,
        text=True,
    )
    jm = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.S)
    if not jm:
        raise RuntimeError(f"loudnorm pass 1 JSON not found:\n{p1.stderr[-1000:]}")
    stats = json.loads(jm.group(0))
    print("Loudnorm pass 1:", stats)

    ln_filter = (
        f"loudnorm=I=-15.5:TP=-1.0:LRA=8:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true:print_format=summary,"
        f"apad=whole_dur={TOTAL_DUR:.3f},atrim=0:{TOTAL_DUR:.3f}"
    )
    run_ff([
        "-i", str(pre_mix_wav),
        "-af", ln_filter,
        "-t", f"{TOTAL_DUR:.3f}",
        "-ar", str(SAMPLE_RATE),
        "-ac", "2",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ])

    # Measure ducked music levels vs VO levels for balance QA
    # Sample speech window (vo_03 8.0-11.0), gap (12.8-13.4 or intro 0.0-0.25), end card (44.8-46.2)
    vo_rms_speech = measure_segment_rms(vo_bus, 8.0, 11.0)
    mus_rms_speech = measure_segment_rms(music_duck_wav, 8.0, 11.0)
    mus_rms_gap = measure_segment_rms(music_duck_wav, 16.5, 17.5)
    mus_rms_end = measure_segment_rms(music_duck_wav, 44.8, 46.2)
    master_info = measure_ebur128(out_wav)

    # Clean up intermediate temp stems (keep vo_XX.wav, vo_XX_raw.mp3, music_bed.mp3, audio_master_48s.wav)
    for tmp in (music_norm_wav, music_duck_wav, pre_mix_wav, vo_bus):
        if tmp.exists():
            tmp.unlink()

    return {
        "master": master_info,
        "music_source": music_info,
        "levels_pre_loudnorm": {
            "vo_rms_speech_dB": round(vo_rms_speech, 2),
            "music_rms_speech_dB": round(mus_rms_speech, 2),
            "music_rms_gap_dB": round(mus_rms_gap, 2),
            "music_rms_endcard_dB": round(mus_rms_end, 2),
            "vo_minus_music_speech_dB": round(vo_rms_speech - mus_rms_speech, 2),
        },
    }


def write_metadata(voice: str, lines: list[dict], qa: dict):
    vo_meta = [
        {"id": l["id"], "text": l["text"], "duration": l["duration"], "file": l["file"]}
        for l in lines
    ]
    VO_META_JSON.write_text(json.dumps(vo_meta, indent=2) + "\n", encoding="utf-8")

    schedule = {
        "total_duration": TOTAL_DUR,
        "voice": voice,
        "master_file": "assets/audio/audio_master_48s.wav",
        "music_file": "assets/audio/music_bed.mp3",
        "loudness": {
            "I_LUFS": qa["master"]["I"],
            "LRA_LU": qa["master"]["LRA"],
            "TP_dBFS": qa["master"]["TP"],
        },
        "lines": [
            {
                "id": l["id"],
                "text": l["text"],
                "duration": l["duration"],
                "file": l["file"],
                "start": l["start"],
                "end": l["end"],
            }
            for l in lines
        ],
    }
    VO_SCHEDULE_JSON.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")


async def main():
    skip_vo = "--mix-only" in sys.argv
    if skip_vo and VO_SCHEDULE_JSON.exists():
        sched = json.loads(VO_SCHEDULE_JSON.read_text(encoding="utf-8"))
        voice = sched.get("voice", PRIMARY_VOICE)
        lines = sched["lines"]
        print(f"Re-mixing using existing VO clips ({len(lines)} lines, voice={voice})")
    else:
        voice, lines = await generate_all_vo()

    build_vo_bus(lines, VO_BUS_WAV)
    qa = mix_master(VO_BUS_WAV, MUSIC_MP3, OUT_MASTER_WAV)
    write_metadata(voice, lines, qa)

    print("\n=== FINAL VERIFICATION ===")
    print(f"Voice: {voice}")
    print(f"Output: {OUT_MASTER_WAV} ({OUT_MASTER_WAV.stat().st_size:,} bytes)")
    print(f"Duration: {qa['master']['duration']:.3f}s")
    print(f"Loudness: I={qa['master']['I']} LUFS | LRA={qa['master']['LRA']} LU | Peak={qa['master']['TP']} dBFS")
    print(f"Balance (pre-norm): {qa['levels_pre_loudnorm']}")
    print("\nVO Schedule:")
    for l in lines:
        print(f"  {l['id']}: {l['start']:5.2f}s - {l['end']:5.2f}s ({l['duration']:4.2f}s) | {l['text']}")


if __name__ == "__main__":
    asyncio.run(main())
