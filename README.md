# Slopes Ski GPX to FIT Converter

A lightweight Python converter for transforming **Slopes-exported skiing GPX** tracks into FIT activity files.

## Scope
- Intended input: GPX files exported by **Slopes** for skiing activities.
- Output: FIT files suitable for import workflows (Garmin/Strava-oriented presets).
- **Important:** usability for GPX files from other sports or data sources is currently unknown and not guaranteed.

## Features
- Parses GPX track points (`lat`, `lon`, `time`, `ele`, extension speed/heading when present).
- Converts GPX tracks into FIT with activity/session/lap/record messages.
- Supports platform presets:
  - `garmin`
  - `strava`
- Supports speed strategies (`raw`, `recompute`, `fused`) and optional smoothing.

## Quick Start
```bash
python gpx_to_fit.py --input "input.gpx" --output "output.fit" --sport skiing --platform strava --tz-mode preserve_offset
```

## CLI Options
- `--input`: input GPX path
- `--output`: output FIT path
- `--sport`: currently `skiing`
- `--platform`: `garmin` | `strava`
- `--speed-source`: `raw` | `recompute` | `fused`
- `--raw-speed-unit`: `auto` | `mps` | `kmh`
- `--max-speed-kmh`: speed cap
- `--speed-smooth-sec`: speed smoothing window (seconds)
- `--moving-threshold-kmh`: moving-speed threshold used in summary
- `--tz-mode`: `preserve_offset`

## Run Tests
```bash
python -m unittest discover -s tests -v
```
