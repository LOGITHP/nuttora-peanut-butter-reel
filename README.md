# Nuttora Peanut Butter — 4K Vertical Product Launch Reel Pipeline

Reproducible Python + Three.js + FFmpeg pipeline for a **48-second, `2160×3840` (9:16), `30 fps`** product launch reel for **Nuttora Peanut Butter** (*"Purely Roasted. Honestly Spread."*).

> **Final 4K Rendered Video (Google Drive):** [Watch / Download `nuttora_peanut_butter_4k_reel.mp4`](https://drive.google.com/open?id=1V-iumRnrexV-Dhu67vvMs9vJMmggyGbv&usp=drive_fs)

![Final 4K Contact Sheet](nuttora-reel/assets/debug/final_4k_contact_sheet.jpg)

## Reel Structure (10 Beats)

| Beat | Time | Content |
|------|------|---------|
| 1 | `0:00–0:03.5` | Swirl opener + animated `NUTTORA` Fraunces wordmark |
| 2 | `0:03.5–0:07.5` | 360° photoreal Three.js studio jar turntable |
| 3 | `0:07.5–0:13.0` | Exploded 3D anatomy (matte forest lid, freshness seal, glass jar, cotton label) |
| 4 | `0:13.0–0:17.5` | Host lifting & presenting branded jar |
| 5 | `0:17.5–0:21.5` | Roasted peanuts slow-motion pour (*Small-batch roasted · Zero palm oil*) |
| 6 | `0:21.5–0:26.3` | Spoon ribbon pull & toast spread with branded jar |
| 7 | `0:26.3–0:30.8` | Three signature flavour bowls (*Classic Creamy · Dark Crunch · Jaggery Gold*) |
| 8 | `0:30.8–0:36.2` | 3-jar studio lineup + `NUTTORA Peanut Butter` reveal |
| 9 | `0:36.2–0:41.2` | Launch Offer — `₹299 / 350 g` |
| 10 | `0:41.2–0:48.0` | Smiling host → `#2f4a3a` end card (*Purely Roasted. Honestly Spread.*) |

## Project Layout

```text
nuttora-reel/
├── SPEC.md                 # Creative/technical spec & brand tokens
├── STORYLINES.md           # Storyline concepts
├── index.html              # HyperFrames root composition manifest
├── studio3d.html           # Photoreal Three.js scene (PMREM softbox HDRI, PBR textures)
├── generate_labels.py      # Generates print-grade 2048×1024 cotton-paper jar labels
├── track_labels.py         # Keyframe-anchored PCHIP cylinder label VFX tracker
├── render_3d.py            # Deterministic headless Chrome Three.js frame renderer
├── build_audio_v2.py       # Edge TTS (en-US-AvaMultilingualNeural) + EQ + ducked music mix
├── build_reel_4k.py        # Native 4K (2160×3840) compositor & H.264/AAC encoder
├── lib/three.min.js        # Local Three.js runtime (no CDN dependency)
└── assets/
    ├── fonts/              # Bundled Fraunces & Inter fonts
    ├── labels/             # Classic Creamy, Dark Crunch, Jaggery Gold wrap & front PNGs
    ├── audio/              # vo_meta.json, vo_schedule.json (regenerable audio excluded)
    ├── renders/            # exploded_anchors.json (frame sequences excluded)
    └── debug/              # Verified QA sheets (final_4k_contact_sheet, qa_v2_3d_beats, v2_branded_*)
```

## Rebuild Instructions

**Prerequisites:** Python 3.12+, Google Chrome, and Python packages: `opencv-python`, `pillow`, `numpy`, `scipy`, `edge-tts`, `imageio-ffmpeg`.

Place the 6 source AI video clips inside `AI clips/` (see `track_labels.py` and `build_reel_4k.py` for exact filenames), then run from `nuttora-reel/`:

```powershell
python generate_labels.py
python build_audio_v2.py
python track_labels.py
python render_3d.py full
python build_reel_4k.py
```

Output master: `nuttora_peanut_butter_4k_reel.mp4` (`2160×3840`, 30 fps, H.264 High, AAC 48 kHz stereo, `-15.4 LUFS`).

## Third-Party Assets & Licensing

- **Music bed (`music_bed.mp3`, excluded from git):** *"Just Keep Walking"* by Michael Ramir C. via Mixkit (`https://assets.mixkit.co/music/963/963.mp3`), under the Mixkit Stock Music Free License (not redistributed standalone in this repository — `build_audio_v2.py` downloads it during build).
- **Rendered master & raw AI clips:** Excluded from git due to size (`nuttora_peanut_butter_4k_reel.mp4` is ~130 MB, over GitHub's 100 MB per-file limit). The final 4K video is hosted on [Google Drive](https://drive.google.com/open?id=1V-iumRnrexV-Dhu67vvMs9vJMmggyGbv&usp=drive_fs).
- **Visual identity note:** Built as a peanut-butter concept expansion aligned with `nuttora.com`'s palette (`#2f4a3a`, `#fdfbf6`, `#f7f1e4`, `#171512`) and typography (`Fraunces` + `Inter`).
