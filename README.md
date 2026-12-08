# Automatic Video Montage Editor

A local montage builder for a folder of phone or camera footage. It scans every clip once, scores
the shots inside it on loudness, motion, speech and (optionally) laughter, picks the best moments
under a duration budget, writes an editable timeline, then renders it with ffmpeg.

It runs two ways, from the same `montage/` package: `python -m montage` on the command line, and
`python -m montage gui` as a browser page served from your own machine. Footage is only ever
read, and nothing leaves the computer.

## Quick start

Point it at a folder of footage -- paths are read on this machine, subfolders included:

```bash
pip install -r requirements.txt        # numpy
python -m montage run "D:\footage" --target 45 -o montage.mp4
```

Add `--music track.mp3` to mix music underneath. Without `-o` the montage lands in
`montage_out/video/<months>_montage.mp4`; either way its timeline (every clip's in/out points,
score, signals and transcript excerpt) goes to `montage_out/json/`, and `--edl` writes the
timeline wherever you point it instead.

## Running the GUI server

There is no build step: the page is served by `montage/gui.py` with Python's own HTTP server, so
running it means installing the one dependency and starting the module from the project folder
(the one holding `montage/`).

```bash
pip install -r requirements.txt        # numpy; ffmpeg and ffprobe must be on PATH
python -m montage gui
```

It prints `GUI at http://127.0.0.1:8765/ - Ctrl+C to stop`, opens that address in your default
browser, and leaves the console for the pipeline's own log. Keep the console open while you
work -- the page is a client of that process, so closing the window stops the server. Stop it
with Ctrl+C when you are done; nothing is left running. It also checks `ffmpeg` and `ffprobe` at
startup and warns if either is missing, since every build shells out to them.

Options, all optional:

* `--port 8766` -- another port when 8765 is taken; the URL it prints follows the port.
* `--host 127.0.0.1` -- the default binds this machine only. Changing it exposes the page (and
  with it the ability to read folders and start builds) to whatever can reach that address.
* `--no-browser` -- start the server without opening a browser, for a shortcut or a restart
  behind a page that is already open.

In the page: *Choose folder...* or type a path and press *Scan library*; tick the months you
want in the Dates panel; then use *Spread across month*, *Build N ready days*, a day's *Day
montage*, or tick videos and press *Build montage*. Renders go to `montage_out/video/` and
timelines to `montage_out/json/`; the scan cache is `cache/` beside `montage/`, whichever folder
the server was started from (`MONTAGE_CACHE` moves it -- the GUI takes only `--host`, `--port`
and `--no-browser`; the CLI's date commands add `--cache`).

Restarting is the only way to pick up changed code: Python imports the modules once at startup,
and the page shows a *Running older code: ...* banner naming any file that changed since. Stop
with Ctrl+C and run `python -m montage gui` again, between builds rather than mid-build, since a
run in flight does not survive the restart.

## What gets written where

Videos and the data describing them are kept apart:

```
montage_out/
  video/   2026-08-07_day.mp4, 2025-02_2026-11_montage.mp4      rendered montages
  json/    2026-08-07_day.edl.json, windows.json                timelines and scan dumps
  logs/                                                        GUI run logs
cache/
  last_build.json          the GUI's last finished build, and which days a sweep built
  clips/    <key>.mkv      normalised clips a rebuild can reuse, pruned on a timer
  json/
    probes/   <key>.json     one probe manifest per file (duration, dimensions, audio)
    signals/  <key>.json     one scan per file (windows, loudness, motion, words)
    dates.json               capture date and orientation per file
```

A filename always states the range of months and years the footage came from: `2026-08-07` when
every clip is from one day, `2026-08` when they share a month, and `2025-02_2026-11` when the cut
spans months. The suffix says how it was chosen -- `_day`, `_spread`, `_vertical`, `_horizontal`,
`_montage`, and `_2`, `_3` for the extra cuts of `--montages`.

## Commands

| Command | What it does |
| --- | --- |
| `python -m montage run <paths> --target 45` | analyze → select → critique/revise → timeline → render; folders are read with the same exclusions as `day` and `month` |
| `python -m montage analyze <paths> [--out file]` | dump scored candidate windows to `montage_out/json/windows.json`, no render |
| `python -m montage render edl.json -o out.mp4` | render an existing timeline |
| `python -m montage gui` | local browser picker: choose folders and videos, then build |

Useful `run` flags: `--goal "45s vertical reel"` (duration + orientation in plain English),
`--per-source 2` (max clips per file), `--min-dur/--max-dur`, `--asr` (Whisper speech signals),
`--laugh` (laughter model), `--no-render`, `--cache DIR`.

## Browser GUI

Started with `python -m montage gui` (see [Running the GUI server](#running-the-gui-server)).
The page is served to this machine only by default, and reads paths on the machine running it.

Browse to a folder, tick the videos (the scan lists **only video files**, and includes subfolders
unless you untick that), use *Add all shown* to pull files from several folders, then *Build
montage*. Progress streams into the page, the finished mp4 plays inline and is written to
`montage_out/video/`, with its timeline in `montage_out/json/`.

*Choose videos…* opens the system file picker — on Windows, Explorer's dialog — in the process
running the server, so picked videos land in the selection without typing their paths, from any
folder on the machine. It needs `tkinter` (python.org and Microsoft Store installers include it;
check with `python -c "import tkinter"`) and a desktop session, and says so when either is missing.
The dialog is modal to its request, so the page reads *opening dialog…* until you close it.

## Days and months

Two date-aware modes curate *files* first; the pipeline then cuts the best seconds inside them.

```bash
python -m montage library ./footage --month 2026-11          # census: days, counts, orientation split
python -m montage day ./footage --date 2026-11-08 --max-clips 10
python -m montage month ./footage --month 2026-11 --videos 8
python -m montage month ./footage --month 2026-11 --videos 8 --split-orientation
```

* **Day mode** uses one day's footage and refuses a day with fewer than 3 videos unless
  `--force`. Picks rotate through capture hours, so ten clips from a 36-clip day come from
  across the day rather than one burst.
* **Month mode** draws on *every* file the month holds: availability is the only cap, and the
  duration target decides how many of those files the cut uses, so a longer montage takes its
  best moments from across the whole month. `--videos N` narrows that pool first (at least 5)
  and deals N files across the shooting days: one per day before any day gets a second, the
  rest to the days with the most footage. The floor is the footage's, not the count's, so a
  month -- or an orientation within it -- holding fewer than 5 files stops with that message
  whether or not a number was named; the log's cost warning likewise names the files that
  exist, not the number asked for. `--seed` makes a plan reproducible. `--target`
  defaults to 5s per chosen file. The GUI hands the same planner the list of ticked months, so
  a recap can cross a month boundary and is named by the days its picks actually came from
  (`2025-10_2025-11_spread.mp4`).
* **Capture order** -- after selection, day and month builds sort the chosen seconds by when
  they were shot (the file's place in the plan, then the moment inside it) before the timeline
  is written, so the cut plays the day, or the month's days, in sequence. A hand-picked
  *Build montage* keeps the energy arc.
* **Orientation** comes from displayed dimensions -- portrait clips are often coded 1920x1080
  with a -90 rotation, so width and height are swapped for quarter turns. `--orientation
  vertical|horizontal` filters; `--split-orientation` writes `2026-11_vertical.mp4` and
  `2026-11_horizontal.mp4` from one run (or `2025-02_2026-11_vertical.mp4` when the picks span
  months), and vertical picks default to 1080x1920 fill.
* **Dates** are read from filenames first (`DJI_YYYYMMDDHHMMSS`, `YYYYMMDD_HHMMSS`,
  `VID_YYYYMMDD_*`), then the container's `creation_time` converted from UTC to local time,
  then mtime as a flagged last resort. Folder names are never trusted. The first scan probes
  every file and caches the results in `cache/json/dates.json`; naming a `run` output fills the
  same rows, so a build leaves the date and orientation a later day or month scan reads, and
  later scans are instant.
* **Header first** -- MP4/MOV files are probed by reading their `moov` box in process (~0.7 ms
  per file instead of the ~16 ms a Windows ffprobe process costs); anything else, or anything
  the header cannot describe, falls back to ffprobe. `MONTAGE_NATIVE_PROBE=0` forces ffprobe
  everywhere.
* **Probe once** -- each file's probe manifest (duration, dimensions, rotation, audio layout)
  is stored in `cache/json/probes/`, one small JSON per file, and reused while the file's size
  and mtime stay the same. A new montage from files you have already built with does no probing;
  the log marks those lines `[cached]`.
* **Decode once** -- the scene cuts and motion trace from a clip's single decode are kept in
  `cache/json/traces/`, keyed by the clip, its duration and the scene threshold only. Changing
  `--max-dur` or the ASR/laughter flags therefore re-cuts windows from that trace instead of
  decoding the footage again; the per-setting windows live in `cache/json/signals/`, one slot per
  clip and setting, so two settings never overwrite each other's scan. The log says which it did
  per file (`cached` / `scanned`) and totals it (`1641 file(s) (1641 cached, 0 decoded)`), so a
  build that reuses everything never looks like a re-scan.
* **Clips, cached across edits** -- each clip's normalised copy (scaled, fps-locked, PCM
  audio) is kept in `cache/clips/`, keyed by the source file, the seconds cut from it and the
  encode settings. A trim, or a rebuild that drops a few clips, therefore reuses every part it
  did not touch and pays only for the concatenate and the audio pass; the log marks each part
  `rendered` or `cached`, and says how many came from the cache. Retention is a lease rather
  than a size cap: a part no build has used for `MONTAGE_CLIP_CACHE_TTL` hours (default 168,
  a week) is deleted at the start of the next render, and reusing one renews its clock, so
  the folder holds the clips of montages still being worked on and not every one ever made.
  `MONTAGE_CLIP_CACHE_TTL=0` keeps nothing between builds.
* **One cache, wherever you run from** -- the cache root defaults to `<project>/cache`, not the
  shell's working directory, so a build started from another folder reads the same index instead
  of silently re-scanning the library; `MONTAGE_CACHE` moves it, and `--cache` overrides both.
* **Speech and laughter, cached** -- `--asr` (Whisper word timestamps, used for speech density
  and for snapping cut points to words) and `--laugh` (laughter/applause detection) are the
  slowest optional steps and neither depends on how windows are cut, so their events are kept
  per clip in `cache/json/asr/` and `cache/json/laugh/` and reused by every later build. The
  Whisper model is built once per process and shared by the build's workers instead of once per
  worker per clip: six short clips on three workers peak at 1.8 GB instead of 3.6 GB, with the
  same wall-clock (the decoder, not the load, is the cost). A model that is not installed caches
  nothing, so installing it later still works. The GUI's *speech* and *laughter* boxes switch
  them on, or both at once.
* **Your footage is only ever read** -- a build writes to `montage_out/` (or the `--output`
  you name) and `cache/`, and nothing else; sources are only ever ffmpeg inputs. A destination
  that resolves to one of the source clips is refused before anything is opened, so a typo in
  `--output` or `--edl` cannot truncate a clip.
* Excluded by default: `LRV_` proxies, `Thumb` folders, `.trashed-*` files, `dji_export_*`
  re-exports and `local_*_720p` downloads (`--include-exports` / `--include-lowres` keep the
  last two, `--skip GLOB` drops anything else).
* **More than one cut** -- `--montages 3` (or the GUI's *montages* box) also renders the next
  scoring levels: each extra montage is cut from the windows the previous one did not use, so no
  footage repeats between them. Files become `<name>_1.mp4`, `<name>_2.mp4`, and so on.
* `--dry-run` prints the plan and writes the timeline without rendering.

In the browser GUI the picker gains *Choose folder...* / *Select entire folder* and an
orientation filter.

The Dates panel scans a folder into months and days with counts. A month row is a **tick**, not a
door: the days below are the ticked months' days together, and ticking a second month is how a
spread or a sweep covers a boundary -- 2025-10 and 2025-11 cut as
`2025-10_2025-11_spread.mp4`. Ticks survive a reload (the page keeps the list in `localStorage`)
and the last one cannot be dropped, because a scan needs a month. A ticked month the scan no
longer finds -- its folder deleted, or on a drive that is not plugged in -- keeps its row and says
*no footage in this scan*, so a tick is only ever lost by clicking it.

* *Spread across month* -- or *Spread across 2 months* -- cuts from every file the ticked months
  hold; a number in *videos/montage* narrows that pool first.
* *Build N ready days* cuts every day of the ticked months with at least 3 videos in one press and
  carries on past a day that throws; each day row then wears its own state -- queued, building,
  done, failed, stopped, skipped.
* Those marks live in `cache/last_build.json` beside the outputs, so a reload or a restart still
  says which days a sweep built and which it did not, while a trim or a random cut leaves them
  alone. The newest two months' marks are kept, plus the month a run itself names, so the record
  cannot grow without limit.

A finished montage has an *Edit clips...* panel: one row per cut, with a thumbnail, its source
file and position, a tick box, and a box for seconds. Tick the cuts that do not fit the story and
press *Rebuild as a new version* to write a new file -- `<name>_v2.mp4`, then `_v3`, and so on --
beside its own timeline, so the earlier cut is never overwritten. Trimming a cut that was already
trimmed carries on that same series, so the second pass is `<name>_v3.mp4`, not
`<name>_v2_v2.mp4`. Thumbnails are cached in `cache/thumbs/`.

The two seconds boxes lengthen a cut that the scoring stopped too early: the first adds time
before the cut, the second after it, and either can be left at 0. A negative number does the
opposite: it takes seconds back from that end and frees them for the cut of the same file beside
it, since a cut that gives room back is measured first. A cut keeps a second of itself -- all of
it, if it is shorter than that -- so what it hands over still belongs to a clip; both rows show
their new length before you press, and 0 puts the boundary back. The row shows the length the
rebuild will reach (`1.8s → 3.8s`), and the rebuild writes the same `<name>_vN` pair. That figure
is measured, not estimated: the row knows how long the file is and where the cuts of it either
side begin and end, so it stops short of what the footage cannot give -- and it moves when you
tick a neighbouring cut away, since its gap is then free -- while the log names any ask that did
not fit. A row's ▸ plays exactly those seconds from the source file, in the player under the
list, so you hear what you are adding before a rebuild spends anything; a file whose codec the
browser cannot decode says so there instead. Each end keeps its own ask -- a side with no room
stays where it is rather than borrowing from the other, so lengthening the head never moves the
tail -- and either way the cut is held inside what the source file holds and clear of the other
cuts of that same file, so one moment never eats or repeats its neighbour. Only cuts whose in or
out moved are re-encoded -- their clip-cache parts have new in/out points, every other part is
reused -- and a cut with no room left anywhere keeps its length. Ticking a cut to drop and asking
it for seconds at once is refused rather than guessed at.

*Random montage* (beside *Build montage*) draws ten files at random from those the folder has
already had signals scanned for, takes six seconds from each and renders 60 s as
`random_<YYYYMMDD-HHMMSS>.mp4`. Pressing it again draws a new ten. Nothing is analyzed -- the
windows come from the cache -- so it starts straight away, and it says how many scanned files
are in scope when there are fewer than ten.

## How it decides

1. **Probe** each file with ffprobe (duration, fps, audio, rotation).
2. **Segment** into 4–8 s windows from ffmpeg scene cuts; long static shots are subdivided.
3. **Signals** per window: loudness/rise from decoded PCM, motion from 6 fps grayscale frame diffs,
   plus optional speech density and laughter probability.
4. **Score**: features are normalised per source (10th–90th percentile), then combined with the
   weights in `montage/score.py` (loud .35, laugh .25, motion .2, speech .1).
5. **Select**: greedy by score density under a duration budget, max clips per source, no overlap.
   Clips are ordered build → peak → callback.
6. **Timeline** is saved as `edl.json`; **render** normalises each clip, concatenates, and mixes
   music underneath with sidechain ducking plus loudness normalisation.

The agent loop (`montage/agent.py`) is a plan → act → critique → revise cycle: if the cut comes up
short of the target, it loosens the diversity and clip-length limits and re-selects.

## Requirements

`ffmpeg` and `ffprobe` on PATH (or `MONTAGE_FFMPEG` / `MONTAGE_FFPROBE`), Python 3.10+, numpy.
Optional: `pip install faster-whisper "av<13"` for `--asr` (faster-whisper 1.2 calls
`av.open(metadata_errors=...)`, which PyAV dropped in 13, so pin PyAV), and
`pip install transformers torch` for `--laugh`.

Tests: `python -m unittest discover -s tests -v` (the end-to-end test skips without ffmpeg).
