"""Unit and end-to-end checks for the montage pipeline."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if TOOLS.exists():
    os.environ["PATH"] = f"{TOOLS}{os.pathsep}{os.environ.get('PATH', '')}"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from montage import (agent, cli, edl as edlmod, gui, library, mp4, pick, probe,  # noqa: E402
                     render as rendermod, score, segment, selection, util)
from montage import signals  # noqa: E402
from montage.util import MontageError, have  # noqa: E402


def _windows(count=12, srcs=("a.mp4", "b.mp4", "c.mp4")):
    return [{
        "src": srcs[i % len(srcs)], "key": srcs[i % len(srcs)],
        "start": i * 10.0, "end": i * 10.0 + 6.0, "dur": 6.0, "has_audio": True,
        "score": round(0.1 + 0.07 * i, 3), "features": {}, "features_n": {}, "text": "",
    } for i in range(count)]


class ScoringTest(unittest.TestCase):
    def test_robust_unit_spans_zero_one(self):
        out = score.robust_unit(np.arange(11, dtype=float))
        self.assertAlmostEqual(float(out.min()), 0.0)
        self.assertAlmostEqual(float(out.max()), 1.0)

    def test_dead_features_are_ignored(self):
        wins = _windows(3, ("a.mp4",))
        for i, win in enumerate(wins):
            win["features"] = {"peak_db": -20.0 if i != 1 else 0.0, "rise": 0.0,
                               "motion": 5.0, "speech": 0.0}
        score.score_windows(wins, {"loud": 1.0})
        self.assertGreater(wins[1]["score"], wins[0]["score"])
        self.assertGreater(wins[1]["score"], wins[2]["score"])


class AgentTest(unittest.TestCase):
    def test_goal_parsing(self):
        self.assertEqual(agent.parse_goal("45s highlight reel")["target"], 45.0)
        self.assertEqual(agent.parse_goal("2 min montage")["target"], 120.0)
        self.assertEqual(agent.parse_goal("vertical reel")["height"], 1920)

    def test_critique_flags_a_short_cut(self):
        notes = agent.critique([{"dur": 2.0}, {"dur": 2.0}], 10.0)
        self.assertTrue(notes and notes[0].startswith("short"))

    def test_critique_is_quiet_at_target(self):
        self.assertEqual(agent.critique([{"dur": 9.0}], 10.0), [])
        self.assertEqual(agent.critique([], 10.0), ["no clips selected"])


class SelectionTest(unittest.TestCase):
    def test_respects_budget_and_per_source(self):
        clips = selection.select(_windows(), target=10.0, min_dur=2.0,
                                 max_dur=6.0, per_source=1)
        self.assertTrue(clips)
        self.assertLessEqual(sum(c["dur"] for c in clips), 12.0 + 1e-6)
        self.assertEqual(len({c["src"] for c in clips}), len(clips))

    def test_never_overlaps_within_a_source(self):
        clips = selection.select(_windows(), target=30.0, min_dur=2.0,
                                 max_dur=8.0, per_source=3)
        by_src: dict[str, list[dict]] = {}
        for clip in clips:
            for other in by_src.setdefault(clip["src"], []):
                self.assertFalse(clip["in"] < other["out"] and other["in"] < clip["out"])
            by_src[clip["src"]].append(clip)

    def test_a_strict_window_cut_never_runs_past_its_window(self):
        windows = [  # the short window scores best: without strict it would be cut anyway
            {"src": "a.mp4", "start": 2.0, "end": 5.0, "dur": 3.0, "score": 0.9},
            {"src": "b.mp4", "start": 10.0, "end": 10.5, "dur": 0.5, "score": 0.5},
            {"src": "c.mp4", "start": 0.0, "end": 8.0, "dur": 8.0, "score": 0.8},
        ]
        clips = selection.select(windows, target=12.0, min_dur=6.0, max_dur=6.0,
                                 per_source=1, tol=0.0, strict_window=True)
        self.assertEqual([c["src"] for c in clips], ["c.mp4"])
        self.assertEqual((clips[0]["in"], clips[0]["out"]), (1.0, 7.0))  # centred, inside
        loose = selection.select(windows, target=12.0, min_dur=6.0, max_dur=6.0,
                                 per_source=1, tol=0.0)  # the ordinary build is unchanged
        self.assertIn(6.0, [c["dur"] for c in loose])

    def test_exclude_used_drops_windows_already_cut(self):
        windows = _windows(4, ("a.mp4",))
        left = selection.exclude_used(windows, [{"src": "a.mp4", "in": 0.0, "out": 6.0}])
        self.assertEqual([w["start"] for w in left], [10.0, 20.0, 30.0])
        self.assertEqual(len(selection.exclude_used(windows, [])), 4)

    def test_arc_keeps_peak_off_the_end(self):
        out = selection.order_arc([{"score": s} for s in (0.1, 0.9, 0.4, 0.5, 0.3)])
        self.assertAlmostEqual(out[2]["score"], 0.9)
        self.assertNotAlmostEqual(out[-1]["score"], 0.9)

    def test_chrono_puts_the_earliest_source_and_moment_first(self):
        clips = [{"src": "b.mp4", "in": 5.0}, {"src": "a.mp4", "in": 1.5},
                 {"src": "a.mp4", "in": 0.5}]
        ordered = selection.order_chrono(clips, ["a.mp4", "b.mp4"])
        self.assertEqual([(c["src"], c["in"]) for c in ordered],
                         [("a.mp4", 0.5), ("a.mp4", 1.5), ("b.mp4", 5.0)])

    def test_chrono_keeps_an_unlisted_source_last(self):
        clips = [{"src": "z.mp4", "in": 0.0}, {"src": "a.mp4", "in": 9.0}]
        self.assertEqual([c["src"] for c in selection.order_chrono(clips, ["a.mp4"])],
                         ["a.mp4", "z.mp4"])


class ChronoOrderTest(unittest.TestCase):
    def test_a_date_build_keeps_the_capture_order_after_selection(self):
        windows = _windows(9, ("b.mp4", "a.mp4"))  # files were passed a then b
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(agent, "analyze", return_value=(windows, {})):
            agent.run(["a.mp4", "b.mp4"],
                      cfg={"target": 30.0, "per_source": 3, "chrono": True},
                      out=Path(td) / "out.mp4", timeline=Path(td) / "edl.json",
                      do_render=False)
            edl = edlmod.load(Path(td) / "edl.json")
        srcs = [c["src"] for c in edl["clips"]]
        self.assertEqual(set(srcs), {"a.mp4", "b.mp4"})
        self.assertEqual(srcs, sorted(srcs, key=["a.mp4", "b.mp4"].index))


class EdlTest(unittest.TestCase):
    def test_roundtrip_and_validate(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "a.mp4"
            src.write_bytes(b"x")
            edl = edlmod.build([{"src": str(src), "in": 1.0, "out": 3.0, "score": 0.5}], 2.0)
            loaded = edlmod.load(edlmod.save(edl, Path(td) / "edl.json"))
            self.assertEqual(edlmod.duration(loaded), 2.0)
            self.assertTrue(edlmod.validate(loaded))

    def test_validate_rejects_missing_source(self):
        edl = edlmod.build([{"src": "nope.mp4", "in": 0.0, "out": 1.0}], 1.0)
        with self.assertRaises(Exception):
            edlmod.validate(edl)


class GuiTest(unittest.TestCase):
    def test_code_changed_after_start_is_reported_stale(self):
        with tempfile.TemporaryDirectory() as td:
            module = Path(td) / "agent.py"
            module.write_text("x")
            old = time.time() - 60
            os.utime(module, (old, old))
            self.assertEqual(gui.stale_code(time.time(), Path(td)), [])
            os.utime(module, None)  # edited since this "server" started
            self.assertEqual(gui.stale_code(old, Path(td)), ["agent.py"])

    def test_byte_ranges_are_parsed_for_the_output_route(self):
        self.assertEqual(gui._byte_range("bytes=0-1023", 5000), (0, 1023))
        self.assertEqual(gui._byte_range("bytes=1000-", 5000), (1000, 4999))
        self.assertEqual(gui._byte_range("bytes=-500", 5000), (4500, 4999))
        self.assertEqual(gui._byte_range("bytes=0-9999", 5000), (0, 4999))
        for bad in (None, "", "items=0-1", "bytes=5000-", "bytes=abc", "bytes=9-2"):
            self.assertIsNone(gui._byte_range(bad, 5000), bad)

    def test_listing_lists_only_videos_and_recurses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sub").mkdir()
            (root / "a.mp4").write_bytes(b"x")
            (root / "notes.txt").write_bytes(b"x")
            (root / "song.mp3").write_bytes(b"x")
            (root / "sub" / "c.mov").write_bytes(b"x")

            shallow = gui.listing(str(root), deep=False)
            self.assertEqual([v["name"] for v in shallow["videos"]], ["a.mp4"])
            self.assertEqual(shallow["dirs"], ["sub"])

            deep = gui.listing(str(root), deep=True)
            self.assertEqual(sorted(Path(v["rel"]) for v in deep["videos"]),
                             [Path("a.mp4"), Path("sub/c.mov")])

    def test_listing_rejects_a_missing_folder(self):
        with self.assertRaises(ValueError):
            gui.listing("/definitely/not/here")

    def test_deep_scan_stops_at_the_depth_cap(self):
        with tempfile.TemporaryDirectory() as td:
            deep = Path(td)
            for i in range(gui.MAX_DEPTH + 2):
                deep = deep / f"d{i}"
            deep.mkdir(parents=True)
            (deep / "far.mp4").write_bytes(b"x")
            self.assertEqual(gui.listing(td, deep=True)["videos"], [])

    def test_job_config_validates_and_clamps(self):
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "a.mp4"
            video.write_bytes(b"x")
            sources, cfg, music = gui.job_config({
                "sources": [str(video)], "target": 1, "min_dur": 9, "max_dur": 3,
                "width": "abc", "fit": "nonsense"})
            self.assertEqual(sources, [str(video)])
            self.assertEqual(cfg["target"], 2.0)        # clamped to the floor
            self.assertEqual(cfg["max_dur"], 9.0)        # never below min_dur
            self.assertEqual((cfg["width"], cfg["fit"]), (1920, "pad"))
            self.assertIsNone(music)

    def test_pick_videos_keeps_videos_and_closes_the_dialog(self):
        root = mock.MagicMock()
        dialog = types.SimpleNamespace(
            askopenfilenames=lambda **kw: (r"C:\v\a.mp4", r"C:\v\notes.txt", "/tmp/c.mov"))
        fake = types.SimpleNamespace(Tk=lambda: root, filedialog=dialog)
        with mock.patch.dict(sys.modules, {"tkinter": fake, "tkinter.filedialog": dialog}):
            picked = gui._pick_videos()

        self.assertEqual(picked, [r"C:\v\a.mp4", "/tmp/c.mov"])
        root.destroy.assert_called()                              # window closed
        self.assertTrue(gui._DIALOG_LOCK.acquire(blocking=False))  # lock released
        gui._DIALOG_LOCK.release()

    def test_job_config_clamps_the_montage_count(self):
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "a.mp4"
            video.write_bytes(b"x")
            _, cfg, _ = gui.job_config({"sources": [str(video)], "montages": 99})
            self.assertEqual(cfg["montages"], 6)
            _, cfg, _ = gui.job_config({"sources": [str(video)]})
            self.assertEqual(cfg["montages"], 1)

    def test_job_config_rejects_empty_or_missing_sources(self):
        with self.assertRaises(ValueError):
            gui.job_config({"sources": []})
        with self.assertRaises(ValueError):
            gui.job_config({"sources": ["/nope/missing.mp4"]})


@unittest.skipUnless(have("ffmpeg") and have("ffprobe"), "ffmpeg/ffprobe not available")
class PipelineTest(unittest.TestCase):
    def _synth(self, path: Path, burst: float) -> None:
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
            "-af", f"volume=0.05,volume=enable='between(t,{burst},{burst + 1})':volume=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path),
        ], check=True, capture_output=True)

    def test_end_to_end_builds_playable_montage(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "src"
            source.mkdir()
            for i, burst in enumerate((2.0, 4.0, 6.0)):
                self._synth(source / f"v{i}.mp4", burst)

            report = agent.run(
                [str(source)],
                cfg={"target": 6.0, "min_dur": 1.5, "max_dur": 3.0, "per_source": 1},
                out=Path(td) / "out.mp4", timeline=Path(td) / "edl.json",
                cache=Path(td) / "cache")

            out = Path(report["output"])
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 10_000)
            self.assertLessEqual(report["duration"], 7.5)

            edl = edlmod.load(Path(td) / "edl.json")
            self.assertTrue(edl["clips"])
            info = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                 "-show_streams", str(out)], capture_output=True, check=True).stdout)
            self.assertEqual({s["codec_type"] for s in info["streams"]}, {"video", "audio"})
            self.assertAlmostEqual(float(info["format"]["duration"]),
                                   report["duration"], delta=1.0)

    def test_single_decode_yields_the_same_cuts_and_frames_as_two_passes(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "v.mp4"
            self._synth(clip, 2.0)
            cuts, gray = signals.scan(str(clip))
            self.assertEqual(cuts, segment.scene_cuts(str(clip)))
            np.testing.assert_array_equal(gray, signals.frames(str(clip)))

    def test_parallel_analysis_matches_serial(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "src"
            source.mkdir()
            for i in range(3):
                self._synth(source / f"v{i}.mp4", 2.0 + i)
            serial = agent.analyze([str(source)], cache=Path(td) / "c1", workers=1)
            threaded = agent.analyze([str(source)], cache=Path(td) / "c2", workers=4)
            self.assertEqual(serial, threaded)

    def test_extra_montages_use_the_next_scoring_level(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "src"
            source.mkdir()
            for i, burst in enumerate((2.0, 4.0, 6.0)):
                self._synth(source / f"v{i}.mp4", burst)
            report = agent.run(
                [str(source)],
                cfg={"target": 4.0, "min_dur": 1.5, "max_dur": 3.0,
                     "per_source": 2, "montages": 2},
                out=Path(td) / "m.mp4", timeline=Path(td) / "e.json",
                cache=Path(td) / "c", do_render=False)
            self.assertEqual(report["montages"], 2)
            self.assertEqual(report["requested"], 2)
            self.assertEqual([p["montage"] for p in report["parts"]], [1, 2])
            first = edlmod.load(Path(td) / "e_1.json")
            second = edlmod.load(Path(td) / "e_2.json")
            self.assertTrue(first["clips"] and second["clips"])
            used = {(c["src"], c["in"], c["out"]) for c in first["clips"]}
            again = {(c["src"], c["in"], c["out"]) for c in second["clips"]}
            self.assertFalse(used & again)  # the second cut repeats no footage
            self.assertEqual(first["meta"]["montage"], 1)
            self.assertEqual(second["meta"]["montage"], 2)

    def test_asking_for_more_montages_than_the_footage_supports(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "src"
            source.mkdir()
            self._synth(source / "v.mp4", 2.0)
            report = agent.run(
                [str(source)],
                cfg={"target": 4.0, "min_dur": 1.5, "max_dur": 3.0,
                     "per_source": 2, "montages": 6},
                out=Path(td) / "m.mp4", timeline=Path(td) / "e.json",
                cache=Path(td) / "c", do_render=False)
            self.assertEqual(report["requested"], 6)
            self.assertEqual(report["montages"], len(report["parts"]))
            self.assertLess(report["montages"], 6)  # one short clip cannot fill six cuts

    def test_signals_are_cached_between_runs(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "src"
            source.mkdir()
            self._synth(source / "v0.mp4", 3.0)
            cache = Path(td) / "cache"
            cfg = {"target": 6.0, "min_dur": 1.5, "max_dur": 3.0}
            first = agent.run([str(source)], cfg=cfg, cache=cache, do_render=False,
                              timeline=Path(td) / "e1.json")
            second = agent.run([str(source)], cfg=cfg, cache=cache, do_render=False,
                               timeline=Path(td) / "e2.json")
            self.assertEqual(first["windows"], second["windows"])
            self.assertTrue(list((cache / "json" / "signals").glob("*.json")))


def _clip(path: str, day: str = "2026-11-08", at: str = "09:00:00",
          orientation: str = "landscape", duration: float = 10.0) -> dict:
    """A library entry shaped like montage.library produces."""
    return {"path": path, "name": Path(path).name, "size": 1000, "duration": duration,
            "day": day, "month": day[:7], "hour": int(at[:2]), "time": at,
            "date_source": "filename", "width": 1920 if orientation == "landscape" else 1080,
            "height": 1080 if orientation == "landscape" else 1920, "ar": 1.78,
            "orientation": orientation}


class LibraryTest(unittest.TestCase):
    def test_camera_filenames_carry_the_local_date(self):
        cases = {
            "DJI_20261108173515_0001_D.MP4": "2026-11-08 17:35:15",
            "20240209_134025.mp4": "2024-02-09 13:40:25",
            "VID_20250530_221838_00_023.mp4": "2025-05-30 22:18:38",
            "dji_export_20261105_074314_1793888859784_editor.mp4": "2026-11-05 07:43:14",
            "20250705134624_000011.MP4": "2025-07-05 13:46:24",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(library.name_date(name).strftime("%Y-%m-%d %H:%M:%S"), expected)

    def test_names_without_a_date_give_none(self):
        for name in ("local_RMyvVq9APV_720p.mp4", "IMG_1234.MOV", "20261332_120000.mp4"):
            with self.subTest(name=name):
                self.assertIsNone(library.name_date(name))

    def test_creation_time_is_utc_and_rolls_back_to_the_local_day(self):
        stamp = library.parse_creation("2025-12-02T00:46:00.000000Z")
        self.assertEqual(stamp.tzinfo, timezone.utc)
        local = library.local_when(stamp, timezone(timedelta(hours=-5)))
        self.assertEqual(local.strftime("%Y-%m-%d %H:%M"), "2025-12-01 19:46")
        naive = library.parse_creation("2026-11-15 22:35:15")
        self.assertEqual(naive.strftime("%Y-%m-%d %H:%M:%S"), "2026-11-15 22:35:15")
        self.assertIsNone(library.parse_creation("not a date"))

    def test_orientation_uses_displayed_dimensions(self):
        self.assertEqual(library.displayed_dims(1920, 1080, -90), (1080, 1920))
        self.assertEqual(library.displayed_dims(1920, 1080, -180), (1920, 1080))
        self.assertEqual(library.orientation_of(1080, 1920), "vertical")
        self.assertEqual(library.orientation_of(1920, 1080), "landscape")
        self.assertEqual(library.orientation_of(3840, 2880), "landscape")
        self.assertEqual(library.orientation_of(1080, 1080), "square")
        self.assertEqual(library.orientation_of(0, 0), "unknown")
        self.assertEqual(library.orientation_of(4000, 3000), "landscape")

    def test_proxies_exports_downloads_and_trash_stay_out(self):
        self.assertEqual(library.excluded(Path(".trashed-177-20260307_121520.mp4")), "trashed")
        self.assertEqual(library.excluded(Path("LRV_20250530_221838_01_017.mp4")), "proxy")
        export = Path("dji_export_20261105_074314_1_editor.mp4")
        self.assertEqual(library.excluded(export), "export")
        self.assertIsNone(library.excluded(export, include_exports=True))
        low = Path("local_RMyvVq9APV_720p.mp4")
        self.assertEqual(library.excluded(low), "lowres")
        self.assertIsNone(library.excluded(low, include_lowres=True))
        self.assertEqual(library.excluded(Path("DJI_0001.MP4"), skips=("dji_*",)), "skip dji_*")
        self.assertIsNone(library.excluded(Path("DJI_0001.MP4")))

    def test_a_request_can_name_one_month_or_several(self):
        self.assertEqual(library.parse_months("2026-11"), ["2026-11"])
        self.assertEqual(library.parse_months("2026-11, 2026-10"), ["2026-10", "2026-11"])
        self.assertEqual(library.parse_months(["2026-12", "2026-11", ""]),
                         ["2026-11", "2026-12"])
        for bad in ("", None, [""]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                library.parse_months(bad)

    def test_month_and_day_must_be_real_calendar_values(self):
        self.assertEqual(library.parse_month("2026-11"), "2026-11")
        self.assertEqual(library.parse_day("2026-11-08"), "2026-11-08")
        for bad in ("2026-13", "November", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                library.parse_month(bad)
        for bad in ("2026-11-32", "2026-11", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                library.parse_day(bad)

    def test_census_counts_days_and_orientations(self):
        entries = [_clip("/v/a.mp4", "2026-11-08"),
                   _clip("/v/b.mp4", "2026-11-08", orientation="vertical"),
                   _clip("/v/c.mp4", "2026-11-02", orientation="vertical")]
        table = library.census(entries)["2026-11"]
        self.assertEqual(table["2026-11-08"]["total"], 2)
        self.assertEqual(table["2026-11-08"]["vertical"], 1)
        self.assertEqual(library.census(entries, orientation="vertical")["2026-11"]["2026-11-02"]["total"], 1)
        summary = library.month_summary(entries)
        self.assertEqual(summary[0]["days"], 2)
        self.assertEqual((summary[0]["total"], summary[0]["vertical"]), (3, 2))
        self.assertEqual(library.dates_summary(entries)["filename"], 3)

    def test_second_scan_reuses_the_metadata_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("20261108120000.mp4", "20261109090000.mp4"):
                (root / name).write_bytes(b"x")
            calls = []

            def fake_probe(path):
                calls.append(path)
                return {"width": 1080, "height": 1920, "rotation": -90, "duration": 5.0,
                        "taken": "2026-11-08T17:00:00.000000Z"}

            with mock.patch.object(library, "_probe_meta", fake_probe):
                lib = library.Library(cache=root / "cache", workers=2)
                first = lib.entries([str(root)])
                self.assertEqual(len(calls), 2)
                second = lib.entries([str(root)])
                self.assertEqual(len(calls), 2)  # served from the cached JSON
            self.assertTrue((root / "cache" / "json" / "dates.json").is_file())
            self.assertEqual(len(first), 2)
            self.assertEqual({e["orientation"] for e in first}, {"vertical"})
            self.assertTrue(all(e["date_source"] == "filename" for e in first))

    def test_threaded_probe_matches_serial(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(6):
                (root / f"2026110{i + 1}120000.mp4").write_bytes(b"x")

            def fake_probe(path):
                return {"width": 1920, "height": 1080, "rotation": 0, "duration": 4.0,
                        "taken": None}

            with mock.patch.object(library, "_probe_meta", fake_probe):
                serial = library.Library(cache=root / "c1", workers=1).entries([str(root)])
                threaded = library.Library(cache=root / "c2", workers=8).entries([str(root)])
            self.assertEqual(serial, threaded)

    def test_mtime_is_flagged_when_nothing_else_dates_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "clip.mp4"
            path.write_bytes(b"x")
            with mock.patch.object(library, "_probe_meta", lambda _p: {}):
                entries = library.Library(cache=root / "cache").entries([str(root)])
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["date_source"], "mtime")


class PickTest(unittest.TestCase):
    def _day(self, count: int, orientation: str = "landscape", day: str = "2026-11-08"):
        return [_clip(f"/v/{day}-{i}.mp4", day, f"{9 + i % 6:02d}:0{i % 6}:00", orientation)
                for i in range(count)]

    def test_day_mode_caps_and_spreads_across_hours(self):
        day = (self._day(3) + [_clip(f"/v/afternoon-{i}.mp4", "2026-11-08", f"15:0{i}:00")
                              for i in range(3)])
        picks = pick.day_picks(day, "2026-11-08", max_clips=2)
        self.assertEqual(len(picks), 2)
        self.assertEqual({p["hour"] for p in picks}, {9, 15})
        self.assertEqual(picks, sorted(picks, key=lambda p: p["time"]))

    def test_day_mode_refuses_a_thin_day_unless_forced(self):
        thin = self._day(2)
        with self.assertRaises(ValueError):
            pick.day_picks(thin, "2026-11-08")
        self.assertEqual(len(pick.day_picks(thin, "2026-11-08", force=True)), 2)
        with self.assertRaises(ValueError):
            pick.day_picks(thin, "2026-11-09")
        self.assertEqual(len(pick.day_picks(self._day(3), "2026-11-08")), 3)  # three is enough

    def test_day_mode_counts_the_orientation_before_the_threshold(self):
        mixed = self._day(6) + self._day(2, orientation="vertical")
        self.assertEqual(len(pick.day_picks(mixed, "2026-11-08", max_clips=10)), 8)
        with self.assertRaises(ValueError):
            pick.day_picks(mixed, "2026-11-08", orientation="vertical")
        forced = pick.day_picks(mixed, "2026-11-08", orientation="vertical", force=True)
        self.assertEqual({p["orientation"] for p in forced}, {"vertical"})

    def _month(self, day_counts, orientation="landscape"):
        entries = []
        for day, count in day_counts.items():
            entries.extend(self._day(count, orientation, day))
        return entries

    def test_month_mode_deals_one_per_day_before_seconds(self):
        entries = self._month({"2026-11-01": 11, "2026-11-02": 2, "2026-11-05": 2,
                               "2026-11-06": 6, "2026-11-07": 6, "2026-11-08": 36,
                               "2026-11-14": 3, "2026-11-21": 4, "2026-11-28": 24})
        picks = pick.month_spread(entries, "2026-11", videos=8)
        self.assertEqual(len(picks), 8)
        self.assertEqual(len({p["day"] for p in picks}), 8)
        self.assertEqual(len(pick.month_spread(entries, "2026-11", videos=20)), 20)

    def test_month_mode_shares_evenly_then_weights_the_heaviest_day(self):
        entries = self._month({"2026-11-01": 2, "2026-11-02": 2,
                               "2026-11-03": 2, "2026-11-04": 20})
        even = pick.month_spread(entries, "2026-11", videos=8)
        per_day = {day: sum(1 for p in even if p["day"] == day)
                   for day in ("2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04")}
        self.assertEqual(per_day, {"2026-11-01": 2, "2026-11-02": 2,
                                  "2026-11-03": 2, "2026-11-04": 2})
        heavier = pick.month_spread(entries, "2026-11", videos=9)
        self.assertEqual(sum(1 for p in heavier if p["day"] == "2026-11-04"), 3)
        self.assertEqual(sum(1 for p in heavier if p["day"] == "2026-11-01"), 2)

    def test_month_mode_has_no_ceiling(self):
        entries = self._month({"2026-11-01": 16, "2026-11-02": 16})
        self.assertEqual(len(pick.month_spread(entries, "2026-11", videos=31)), 31)
        # past what the days hold, a plan takes every file rather than being refused
        self.assertEqual(len(pick.month_spread(entries, "2026-11", videos=90)), 32)

    def test_month_mode_is_reproducible_and_orientation_aware(self):
        entries = (self._month({"2026-11-01": 6, "2026-11-02": 6})
                   + self._month({"2026-11-01": 6, "2026-11-02": 6}, "vertical"))
        first = pick.month_spread(entries, "2026-11", videos=6, seed=3)
        again = pick.month_spread(entries, "2026-11", videos=6, seed=3)
        self.assertEqual([p["path"] for p in first], [p["path"] for p in again])
        vertical = pick.month_spread(entries, "2026-11", videos=6, orientation="vertical")
        self.assertEqual({p["orientation"] for p in vertical}, {"vertical"})

    def test_month_mode_offers_the_whole_pool_unless_narrowed(self):
        entries = self._month({"2026-11-01": 6, "2026-11-02": 6})
        pool = pick.month_spread(entries, "2026-11")
        self.assertEqual(len(pool), 12)  # every file, not a default handful
        self.assertEqual(len({p["day"] for p in pool}), 2)
        with self.assertRaises(ValueError):  # 0 is a count, not another way to say "all"
            pick.month_spread(entries, "2026-11", videos=0)
        earlier = self._month({"2026-10-31": 4})
        self.assertEqual(len(pick.month_spread(entries + earlier,
                                               ["2026-10", "2026-11"])), 16)

    def test_month_mode_enforces_the_minimum_on_the_footage_itself(self):
        thin = self._month({"2026-11-01": 2})
        for videos in (None, 0, 8):  # no count, 0, or a count the disk cannot meet
            with self.subTest(videos=videos), self.assertRaises(ValueError) as raised:
                pick.month_spread(thin, "2026-11", videos=videos)
            self.assertIn("holds 2", str(raised.exception))

    def test_the_cost_warning_names_the_files_that_exist(self):
        entries = self._month({"2026-11-01": 20, "2026-11-02": 20})
        with mock.patch.object(pick, "log") as said:  # the whole pool is the expensive path
            pool = pick.month_spread(entries, "2026-11")
        self.assertEqual(len(pool), 40)
        said.assert_called_once_with(
            "40 files in the pool: every extra file costs a full signals pass")
        with mock.patch.object(pick, "log") as said:  # asks for 60, draws the 40 there are
            picks = pick.month_spread(entries, "2026-11", videos=60)
        self.assertEqual(len(picks), 40)
        said.assert_called_once_with(
            "40 files: every extra file costs a full signals pass")
        with mock.patch.object(pick, "log") as said:  # a small pool costs nothing to warn about
            pick.month_spread(self._month({"2026-11-01": 6}), "2026-11")
        said.assert_not_called()

    def test_month_mode_refuses_a_thin_count(self):
        entries = self._month({"2026-11-01": 6, "2026-11-02": 6})
        for videos in (4, 0, -3):  # a count under the floor, said back as it was given
            with self.subTest(videos=videos), self.assertRaises(ValueError) as raised:
                pick.month_spread(entries, "2026-11", videos=videos)
            self.assertIn(f"at least 5 videos, not {videos}", str(raised.exception))
        with self.assertRaises(ValueError):
            pick.month_spread(entries, "2026-12", videos=6)

    def test_shape_follows_the_orientation(self):
        self.assertEqual(pick.shape_for("vertical"),
                         {"width": 1080, "height": 1920, "fit": "fill"})
        self.assertEqual(pick.shape_for("horizontal"),
                         {"width": 1920, "height": 1080, "fit": "pad"})


class GuiPageTest(unittest.TestCase):
    def test_page_has_unique_element_ids(self):
        ids = re.findall(r'\bid="([^"]+)"', gui.PAGE)
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        self.assertEqual(repeated, [])  # duplicate ids made $("videos") read the file list

    def test_one_switch_gates_every_control_that_starts_a_build(self):
        self.assertIn('id="random"', gui.PAGE)
        self.assertIn("function syncActions()", gui.PAGE)
        self.assertIn('document.querySelectorAll(".daybtn")', gui.PAGE)  # the per-day buttons too
        self.assertIn("working = running || data.state === \"stopping\"", gui.PAGE)

    def test_the_bar_shows_what_is_picked_and_speaks_its_state(self):
        self.assertIn('id="picks"', gui.PAGE)
        self.assertIn("function renderPicks()", gui.PAGE)
        self.assertIn('role="status" aria-live="polite"', gui.PAGE)
        self.assertIn("setBarAria(data.scan)", gui.PAGE)  # the probe's bar is announced too

    def test_the_probe_is_the_only_source_of_the_cached_badge(self):
        self.assertIn('id="cachebadge"', gui.PAGE)
        self.assertIn('hidden = !(data.total && !data.probed)', gui.PAGE)

    def test_a_finished_build_is_drawn_again_after_a_reload(self):
        self.assertIn('id="result"', gui.PAGE)
        self.assertIn("function showResult(data, prefix)", gui.PAGE)
        self.assertIn("if (data.last)", gui.PAGE)  # the saved record, when nothing just ran
        self.assertIn("last build", gui.PAGE)

    def test_a_run_that_stopped_early_still_draws_what_it_made(self):
        self.assertIn("stopped early", gui.PAGE)
        self.assertIn('data.state === "done" ? ""', gui.PAGE)  # the note follows the outcome

    def test_the_result_names_the_jobs_that_failed(self):
        self.assertIn('id="rnote"', gui.PAGE)
        self.assertIn("(r.failed || [])", gui.PAGE)

    def test_the_ticked_months_come_back_with_their_day_marks(self):
        self.assertIn('localStorage.setItem(MONTH_KEY, (lib.picked || []).join(","))', gui.PAGE)
        self.assertIn('if (openMonths) scanLibrary(openMonths.split(",").filter(Boolean));',
                      gui.PAGE)

    def test_each_day_row_carries_the_sweep_state_for_it(self):
        self.assertIn("function paintDays()", gui.PAGE)
        self.assertIn('row.className = "row dayrow"', gui.PAGE)
        self.assertIn("data.days || {}", gui.PAGE)  # the status poll's map, not a second one


class TrimTest(unittest.TestCase):
    def _timeline(self, folder: Path, name: str = "2020-05_spread") -> str:
        src = folder / "a.mp4"
        src.write_bytes(b"x")
        edl = edlmod.build([{"src": str(src), "in": float(i), "out": i + 2.0}
                            for i in range(5)], 10.0)
        return edlmod.save(edl, folder / f"{name}.edl.json").name

    def test_clips_view_numbers_rows_and_points_at_thumbnails(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)
            with mock.patch.object(gui, "JSON_DIR", folder):
                view = gui.clips_view(name)
        self.assertEqual([c["index"] for c in view["clips"]], [1, 2, 3, 4, 5])
        self.assertEqual(view["clips"][0]["id"], "c00")
        self.assertEqual(view["clips"][0]["thumb"], f"/thumb/{name}/c00.jpg")

    def test_clips_view_hands_the_page_the_room_each_cut_has(self):
        """The page never asks ffprobe: it gets the file's length and each cut's own edges."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)  # five 2s cuts of one file, end to end
            with mock.patch.object(gui, "JSON_DIR", folder), \
                    mock.patch.object(gui.probemod, "saved",
                                      lambda path, cache=None: {"duration": 30.0}):
                view = gui.clips_view(name)
        row = view["clips"][2]
        self.assertEqual((row["in"], row["out"], row["dur"]), (2.0, 4.0, 2.0))
        self.assertEqual(row["span"], 30.0)  # the file runs on past the last cut
        self.assertEqual({c["src"] for c in view["clips"]}, {0})  # one file, one number

    def test_clips_view_gives_a_file_it_cannot_read_no_room_past_its_last_cut(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)  # a 4-byte "mp4" no probe can read
            with mock.patch.object(gui, "JSON_DIR", folder):
                view = gui.clips_view(name)
        self.assertEqual(view["clips"][-1]["span"], 6.0)  # the page promises nothing extra

    def test_trim_renumbers_drops_and_writes_a_new_v2_pair(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)
            with mock.patch.object(gui, "JSON_DIR", folder), \
                    mock.patch.object(gui, "VIDEO_DIR", folder):
                edl, out, timeline = gui.trim_config(name, ["c00", "c03"])
        self.assertEqual([c["id"] for c in edl["clips"]], ["c00", "c01", "c02"])
        self.assertEqual([c["in"] for c in edl["clips"]], [1.0, 2.0, 4.0])
        self.assertEqual(out.name, "2020-05_spread_v2.mp4")
        self.assertEqual(timeline.name, "2020-05_spread_v2.edl.json")
        self.assertTrue(edl["meta"]["trimmed"].startswith("dropped 2 clip(s)"))

    def test_each_trim_gets_its_own_number(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)
            (folder / "2020-05_spread_v2.mp4").write_bytes(b"x")
            (folder / "2020-05_spread_v2.edl.json").write_text("{}")
            with mock.patch.object(gui, "JSON_DIR", folder), \
                    mock.patch.object(gui, "VIDEO_DIR", folder):
                _, out, _ = gui.trim_config(name, ["c00"])
        self.assertEqual(out.name, "2020-05_spread_v3.mp4")

    def test_a_trim_of_a_trim_carries_on_one_series(self):
        """A second pass numbers v3, and a name the old code stacked heals into that series."""
        # a first trim's cut, and the name the old code gave its second pass
        for name in ("2020-05_spread_v2", "2020-05_spread_v2_v2"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                self._timeline(folder, name)
                with mock.patch.object(gui, "JSON_DIR", folder), \
                        mock.patch.object(gui, "VIDEO_DIR", folder):
                    _, out, timeline = gui.trim_config(f"{name}.edl.json", ["c00"])
                self.assertEqual(out.name, "2020-05_spread_v3.mp4")
                self.assertEqual(timeline.name, "2020-05_spread_v3.edl.json")

    def test_trim_refuses_nothing_ticked_everything_and_foreign_names(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name = self._timeline(folder)
            with mock.patch.object(gui, "JSON_DIR", folder), \
                    mock.patch.object(gui, "VIDEO_DIR", folder):
                with self.assertRaises(ValueError):
                    gui.trim_config(name, [])
                with self.assertRaises(ValueError):
                    gui.trim_config(name, [f"c0{i}" for i in range(5)])
                with self.assertRaises(ValueError):  # a missing timeline, whatever the path
                    gui.trim_config("../" + "missing.edl.json", ["c00"])
                with self.assertRaises(ValueError):
                    gui.trim_config(str(folder / "missing.edl.json"), ["c00"])
                # a full Windows path is accepted: only its file name is used
                self.assertEqual(gui._edl_file(str(folder / name)).name, name)


class ExtendTest(unittest.TestCase):
    """Lengthening a cut from the edit panel: each end on its own, inside its own footage."""

    def _timeline(self, folder: Path, clips=None) -> tuple[str, str]:
        """A saved timeline whose one source is 30s long, unless the rows say otherwise."""
        src = folder / "a.mp4"
        src.write_bytes(b"x")
        rows = clips if clips is not None else [{"src": str(src), "in": 5.0, "out": 7.0}]
        name = edlmod.save(edlmod.build(rows, 10.0),
                           folder / "2020-05_spread.edl.json").name
        return name, str(src)

    def _edit(self, folder: Path, name: str, src: str, extend: dict,
              drop=(), span: float = 30.0):
        """``trim_config`` with the file's length answered by the span rather than a probe."""
        with mock.patch.object(gui, "JSON_DIR", folder), \
                mock.patch.object(gui, "VIDEO_DIR", folder), \
                mock.patch.object(gui, "_spans", return_value={src: span}):
            return gui.trim_config(name, list(drop), extend)

    def test_each_end_grows_by_what_was_asked_for_it(self):
        for ask, want in (({"end": 3.0}, (5.0, 10.0, 5.0)),
                          ({"start": 2.0}, (3.0, 7.0, 4.0)),
                          ({"start": 1.0, "end": 1.0}, (4.0, 8.0, 4.0))):
            with self.subTest(ask=ask), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                name, src = self._timeline(folder)
                edl, _, _ = self._edit(folder, name, src, {"c00": ask})
                clip = edl["clips"][0]
                self.assertEqual((clip["in"], clip["out"], clip["dur"]), want)

    def test_an_extension_is_the_same_series_and_note_as_a_trim(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder)
            edl, out, timeline = self._edit(folder, name, src, {"c00": {"end": 1.0}})
        self.assertEqual(out.name, "2020-05_spread_v2.mp4")  # the series a trim uses
        self.assertEqual(timeline.name, "2020-05_spread_v2.edl.json")
        self.assertEqual(edl["meta"]["trimmed"],
                         "extended 1 clip(s) from 2020-05_spread.edl.json")

    def test_a_side_with_no_room_does_not_borrow_from_the_other(self):
        """A start asked for 3s of a file that begins 1s earlier gains 1s, and moves no tail."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = folder / "a.mp4"
            src.write_bytes(b"x")
            name = edlmod.save(edlmod.build([{"src": str(src), "in": 1.0, "out": 2.0}]),
                               folder / "2020-05_spread.edl.json").name
            edl, _, _ = self._edit(folder, name, str(src), {"c00": {"start": 3.0, "end": 3.0}},
                                   span=4.0)
        clip = edl["clips"][0]
        self.assertEqual((clip["in"], clip["out"]), (0.0, 4.0))  # 1s of head, 2s of tail

    def test_a_neighbouring_cut_and_the_files_end_hold_it_back(self):
        """Two cuts of one file cannot grow into each other's seconds, nor past the file."""
        rows = [{"src": "a.mp4", "in": 0.5, "out": 2.0}, {"src": "a.mp4", "in": 3.0, "out": 5.0}]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder, [{**r, "src": str(folder / r["src"])}
                                                for r in rows])
            edl, _, _ = self._edit(folder, name, src,
                                   {"c00": {"start": 4.0, "end": 4.0}, "c01": {"end": 4.0}},
                                   span=6.0)
        first, second = edl["clips"]
        self.assertEqual((first["in"], first["out"]), (0.0, 3.0))  # stops at the next cut
        self.assertEqual((second["in"], second["out"]), (3.0, 6.0))  # and at the file's end

    def test_a_drop_frees_the_gap_for_both_neighbours_without_overlap(self):
        """The live case: one cut gone, the cuts either side of it lengthened into its hole."""
        rows = [{"in": 1.0, "out": 5.0}, {"in": 9.0, "out": 13.0}, {"in": 16.0, "out": 20.0}]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder, [{**r, "src": str(folder / "a.mp4")}
                                                for r in rows])
            edl, _, _ = self._edit(folder, name, src,
                                   {"c00": {"end": 6.0}, "c02": {"start": 4.0}},
                                   drop=["c01"], span=30.0)
        first, second = edl["clips"]
        self.assertEqual((first["out"], second["in"]), (11.0, 12.0))  # the dropped cut's hole
        self.assertLessEqual(first["out"], second["in"])  # and no second played twice

    def test_a_dropped_neighbour_frees_the_gap_beside_it(self):
        rows = [{"src": "a.mp4", "in": 0.5, "out": 2.0}, {"src": "a.mp4", "in": 3.0, "out": 5.0}]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder, [{**r, "src": str(folder / r["src"])}
                                                for r in rows])
            edl, _, _ = self._edit(folder, name, src, {"c01": {"start": 2.0}},
                                   drop=["c00"], span=6.0)
        clip = edl["clips"][0]
        self.assertEqual((clip["id"], clip["in"], clip["out"]), ("c00", 1.0, 5.0))

    def test_an_edit_with_nothing_to_do_no_room_or_a_bad_ask_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = folder / "a.mp4"
            src.write_bytes(b"x")
            name = edlmod.save(edlmod.build([{"src": str(src), "in": 0.0, "out": 5.0}]),
                               folder / "2020-05_spread.edl.json").name
            for extend, drop in (({}, []),
                                 ({"c00": {"start": 0, "end": 0}}, []),
                                 ({"c00": 2.0}, []),  # a bare number names no end
                                 ({"c00": {"end": "lots"}}, []),
                                 ({"c99": {"end": 1}}, []),
                                 ({"c00": {"end": 1}}, ["c00"]),
                                 ({"c00": {"start": 1, "end": 1}}, [])):  # a 5s file, 0..5
                with self.subTest(extend=extend, drop=drop), self.assertRaises(ValueError):
                    self._edit(folder, name, str(src), extend, drop=drop, span=5.0)

    def test_the_editor_offers_a_box_per_end(self):
        self.assertIn('box("start"', gui.PAGE)
        self.assertIn('box("end"', gui.PAGE)
        self.assertIn('el.min = "-30"', gui.PAGE)  # a box takes seconds back too
        self.assertIn("extend: Object.fromEntries(longer)", gui.PAGE)  # the asks go as one map

    def test_every_row_is_painted_from_one_planned_timeline(self):
        """One window per cut, shared by its figure and the neighbour that may move into it."""
        self.assertIn("const MIN_KEEP = 1.0", gui.PAGE)  # a cut never gives itself away
        self.assertIn("const plan = () =>", gui.PAGE)
        self.assertIn("Math.abs(reach - clip.dur)", gui.PAGE)  # the arrow either way
        self.assertNotIn("up to ", gui.PAGE)  # no ceiling left now the room is known
        self.assertIn("paints.forEach((paint) => paint())", gui.PAGE)  # a drop repaints its neighbours

    def test_a_row_plays_the_seconds_it_will_keep_from_the_source(self):
        """The figure says how long; the player says what those seconds are, before a rebuild."""
        self.assertIn('const url = "/source/" + encodeURIComponent(data.edl) + "/" + clip.id',
                      gui.PAGE)
        self.assertIn("player.currentTime >= stop", gui.PAGE)  # it stops at the cut's end
        self.assertIn("hear.disabled = drops.has(clip.id)", gui.PAGE)  # a ticked cut keeps nothing
        self.assertIn("will not play in the browser", gui.PAGE)  # a codec it cannot decode

    def test_a_cut_that_gives_room_back_moves_first_for_the_one_that_grows(self):
        """The whole point of a negative ask: hand the seconds to the cut beside it, once."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = str(folder / "a.mp4")
            name, _ = self._timeline(folder, [{"src": src, "in": 5.0, "out": 7.0},
                                              {"src": src, "in": 8.0, "out": 10.0}])
            edl, _, _ = self._edit(folder, name, src,
                                   {"c00": {"end": 3.0}, "c01": {"start": -2.0}})
        first, second = edl["clips"]
        self.assertEqual((first["in"], first["out"]), (5.0, 9.0))  # 1s of room, and 2s handed over
        self.assertEqual((second["in"], second["out"]), (9.0, 10.0))  # it keeps a clip's worth
        self.assertEqual(edl["meta"]["trimmed"],
                         "extended 1 clip(s) and shortened 1 clip(s) "
                         "from 2020-05_spread.edl.json")

    def test_a_cut_gives_back_no_more_than_a_clip(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder)  # one cut, 5.0-7.0
            edl, _, _ = self._edit(folder, name, src, {"c00": {"start": -9.0, "end": -9.0}})
        clip = edl["clips"][0]
        self.assertEqual((clip["in"], clip["out"], clip["dur"]), (6.0, 7.0, 1.0))
        self.assertEqual(edl["meta"]["trimmed"],
                         "shortened 1 clip(s) from 2020-05_spread.edl.json")

    def test_a_cut_already_shorter_than_a_clip_keeps_itself(self):
        """A negative ask must never lengthen a cut: the floor cannot reach back past its head."""
        rows = [{"src": "a.mp4", "in": 5.0, "out": 5.6},  # 0.6s, shorter than MIN_KEEP
                {"src": "a.mp4", "in": 6.0, "out": 8.0}]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder, [{**r, "src": str(folder / "a.mp4")}
                                                for r in rows])
            edl, _, _ = self._edit(folder, name, src,
                                   {"c00": {"start": -0.5}, "c01": {"start": 1.0}})
        first, second = edl["clips"]
        self.assertEqual((first["in"], first["out"], first["dur"]), (5.0, 5.6, 0.6))
        self.assertEqual((second["in"], second["out"]), (5.6, 8.0))  # the 0.4s it could take

    def test_a_growing_side_never_moves_the_other(self):
        """A negative end and a positive start stay their own: neither borrows from the other."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, src = self._timeline(folder)
            edl, _, _ = self._edit(folder, name, src, {"c00": {"start": 2.0, "end": -0.5}})
        clip = edl["clips"][0]
        self.assertEqual((clip["in"], clip["out"], clip["dur"]), (3.0, 6.5, 3.5))

    def test_an_ask_with_no_room_anywhere_is_a_message(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = str(folder / "a.mp4")
            name, _ = self._timeline(folder, [{"src": src, "in": 0.0, "out": 2.0}])
            with self.assertRaises(ValueError) as caught:
                self._edit(folder, name, src, {"c00": {"end": 2.0}}, span=2.0)
        self.assertIn("nothing would move", str(caught.exception))

    def test_the_source_beside_a_cut_is_the_footage_itself(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            name, _ = self._timeline(folder)
            with mock.patch.object(gui, "JSON_DIR", folder):
                path = gui.source_file(name, "c00")
            self.assertEqual(path.name, "a.mp4")  # the footage itself, not the montage
            self.assertEqual(path.read_bytes(), b"x")

    def test_a_cut_that_cannot_be_played_says_so(self):
        """A deleted file and a clip the timeline does not hold are messages, not crashes."""
        for clip_id, unlink, want in (("c00", True, "cannot be played back"),
                                      ("c99", False, "no clip c99")):
            with self.subTest(clip=clip_id), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                name, _ = self._timeline(folder)
                if unlink:
                    (folder / "a.mp4").unlink()
                with mock.patch.object(gui, "JSON_DIR", folder):
                    with self.assertRaises(ValueError) as caught:
                        gui.source_file(name, clip_id)
                self.assertIn(want, str(caught.exception))


class StaleLastBuildTest(unittest.TestCase):
    """A record whose montages were deleted outside the server settles to what is left."""

    def _montage(self, folder: Path, name: str, clips: int = 3, age: float = 0.0) -> None:
        """A finished montage: its video, the timeline beside it, and how long ago it was cut.

        The source goes in a subfolder, so only finished montages are ``*.mp4`` in ``folder``.
        """
        src = folder / "src" / f"{name}.mp4"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(b"x")
        edl = edlmod.build([{"src": str(src), "in": float(i), "out": i + 1.0}
                            for i in range(clips)], 10.0)
        edlmod.save(edl, folder / f"{name}.edl.json")
        video = folder / f"{name}.mp4"
        video.write_bytes(b"x")
        when = time.time() - age
        os.utime(video, (when, when))

    def _record(self, folder: Path, *names: str, clips: int = 3) -> None:
        parts = [{"label": "", "montage": i + 1, "of": len(names), "clips": clips,
                  "duration": float(clips), "target": 10.0, "output": name,
                  "edl": str(folder / f"{Path(name).stem}.edl.json")}
                 for i, name in enumerate(names)]
        (folder / "last_build.json").write_text(json.dumps({
            "report": {"clips": clips * len(names), "duration": float(clips * len(names)),
                       "target": 10.0, "montages": len(names), "requested": len(names),
                       "parts": parts, "failed": []},
            "outputs": list(names), "state": "done",
            "days": {"2026-01-01": "done"}}), encoding="utf-8")

    def _read(self, folder: Path) -> dict | None:
        """Read the record as the server does, with every path it touches in one folder."""
        with mock.patch.object(gui, "LAST_FILE", folder / "last_build.json"), \
                mock.patch.object(gui, "VIDEO_DIR", folder), \
                mock.patch.object(gui, "JSON_DIR", folder):
            return gui._read_last()

    def test_a_record_whose_files_are_all_there_is_used_as_it_was_saved(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "2020-05_spread.mp4").write_bytes(b"x")
            self._record(folder, "2020-05_spread.mp4", clips=99)  # unlike any timeline
            shown = self._read(folder)
        self.assertEqual(shown["report"]["clips"], 99)  # nothing missing: nothing recounted

    def test_a_montage_deleted_under_the_record_names_the_newest_one_still_there(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            self._montage(folder, "2020-05_spread", age=60)
            self._montage(folder, "2020-05_spread_v2", clips=4)  # the newer file, so the one shown
            self._record(folder, "2020-05_spread_v9.mp4")
            shown = self._read(folder)
            self.assertEqual(shown["outputs"], ["2020-05_spread_v2.mp4"])
            self.assertEqual(shown["report"]["clips"], 4)
            self.assertEqual(shown["report"]["duration"], 4.0)
            self.assertEqual(shown["days"], {"2026-01-01": "done"})  # the day marks survive
            self.assertEqual(shown["report"]["parts"][0]["edl"],
                             str(folder / "2020-05_spread_v2.edl.json"))  # still editable
            # healed on disk too, so a restart does not have to work it out again
            healed = json.loads((folder / "last_build.json").read_text(encoding="utf-8"))
            self.assertEqual(healed["outputs"], ["2020-05_spread_v2.mp4"])

    def test_a_montage_deleted_under_the_record_leaves_its_card_out(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            self._montage(folder, "2020-05_spread")
            self._montage(folder, "2020-05_spread_v2", clips=4)
            self._record(folder, "2020-05_spread.mp4", "2020-05_spread_v2.mp4")
            (folder / "2020-05_spread_v2.mp4").unlink()  # its timeline is left behind
            shown = self._read(folder)
        self.assertEqual(shown["outputs"], ["2020-05_spread.mp4"])
        self.assertEqual([p["output"] for p in shown["report"]["parts"]],
                         ["2020-05_spread.mp4"])  # the remaining card keeps its own numbers
        self.assertEqual(shown["report"]["montages"], 1)
        self.assertEqual(shown["report"]["requested"], 1)  # no "1 of 2 montages" shortfall
        self.assertEqual(shown["report"]["clips"], 3)  # not the dead card's four

    def test_a_record_with_nothing_left_hides_the_panel(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            self._record(folder, "2020-05_spread_v9.mp4")  # an empty folder beside it
            self.assertIsNone(self._read(folder))

    def test_a_montage_with_no_timeline_beside_it_still_shows(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "2020-05_spread_v9.mp4").write_bytes(b"x")  # no timeline to read
            self._record(folder, "2020-05_spread_v2.mp4")
            shown = self._read(folder)
        self.assertEqual(shown["outputs"], ["2020-05_spread_v9.mp4"])
        self.assertEqual(shown["report"]["parts"][0]["edl"], "")  # so nothing to edit


class GuiDatesTest(unittest.TestCase):
    def test_pick_folder_returns_one_directory_and_does_not_reopen(self):
        root = mock.MagicMock()
        opened = []

        def askdirectory(**kw):
            opened.append(kw)
            return r"C:\videos"

        dialog = types.SimpleNamespace(askdirectory=askdirectory)
        fake = types.SimpleNamespace(Tk=lambda: root, filedialog=dialog)
        with mock.patch.dict(sys.modules, {"tkinter": fake, "tkinter.filedialog": dialog}):
            folder = gui._pick_folder()
        self.assertEqual(folder, str(Path(r"C:\videos").resolve()))
        self.assertEqual(len(opened), 1)                           # one trip, not a loop
        root.destroy.assert_called()                               # window closed
        self.assertTrue(gui._DIALOG_LOCK.acquire(blocking=False))  # lock released
        gui._DIALOG_LOCK.release()

    def test_pick_folder_reports_a_cancelled_dialog(self):
        root = mock.MagicMock()
        dialog = types.SimpleNamespace(askdirectory=lambda **kw: "")
        fake = types.SimpleNamespace(Tk=lambda: root, filedialog=dialog)
        with mock.patch.dict(sys.modules, {"tkinter": fake, "tkinter.filedialog": dialog}):
            self.assertIsNone(gui._pick_folder())

    def test_roots_accept_several_folders_in_one_field(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.assertEqual(gui._check_roots([f"{a}; {b}"]), [a, b])
            self.assertEqual(gui._check_roots([a, b]), [a, b])

    def test_listing_hydrates_orientation_without_probing_when_any(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.mp4").write_bytes(b"x")
            (root / "sub").mkdir()
            (root / "sub" / "b.mp4").write_bytes(b"x")
            data = gui.listing(str(root), deep=True)
            self.assertEqual(len(data["videos"]), 2)
            self.assertEqual(data["counts"]["unknown"], 2)
            self.assertEqual(gui.listing(str(root), deep=True)["videos"], data["videos"])

    def test_listing_flags_excluded_files_but_still_shows_them(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LRV_20250530_221838_01_017.mp4").write_bytes(b"x")
            (root / "VID_20250530_221838_01_017.mp4").write_bytes(b"x")
            data = gui.listing(str(root), deep=False)
        flags = {v["name"]: v["excluded"] for v in data["videos"]}
        self.assertEqual(flags["LRV_20250530_221838_01_017.mp4"], "proxy")
        self.assertIsNone(flags["VID_20250530_221838_01_017.mp4"])

    def test_orientation_filter_keeps_only_known_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.mp4").write_bytes(b"x")
            known = {str(root / "a.mp4"): "vertical"}
            with mock.patch.object(library.Library, "orientation_map", return_value=known):
                vertical = gui.listing(str(root), deep=False, orientation="vertical")
                horizontal = gui.listing(str(root), deep=False, orientation="horizontal")
            self.assertEqual([v["name"] for v in vertical["videos"]], ["a.mp4"])
            self.assertEqual(horizontal["videos"], [])

    def test_date_config_builds_a_day_job(self):
        with tempfile.TemporaryDirectory() as td:
            entries = [_clip(f"/v/{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(6)]
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, music = gui.date_config({"mode": "day", "roots": [td],
                                               "date": "2026-11-08", "max_clips": 4})
        self.assertIsNone(music)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(len(jobs[0]["sources"]), 4)
        self.assertEqual(jobs[0]["cfg"]["target"], 20.0)
        self.assertTrue(jobs[0]["cfg"]["chrono"])
        self.assertTrue(str(jobs[0]["out"]).endswith("2026-11-08_day.mp4"))

    def test_date_config_split_writes_one_job_per_orientation(self):
        with tempfile.TemporaryDirectory() as td:
            entries = ([_clip(f"/v/v{i}.mp4", "2026-11-0{i + 1}", orientation="vertical")
                        for i in range(6)]
                       + [_clip(f"/v/h{i}.mp4", "2026-11-0{i + 1}")
                          for i in range(6)])
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.date_config({"mode": "month", "roots": [td], "month": "2026-11",
                                          "videos": 6, "split": True})
        self.assertTrue(all(job["cfg"]["chrono"] for job in jobs))
        names = [Path(job["out"]).name for job in jobs]
        self.assertEqual(names, ["2026-11_vertical.mp4", "2026-11_horizontal.mp4"])
        self.assertEqual(jobs[0]["cfg"]["height"], 1920)
        self.assertEqual(jobs[1]["cfg"]["width"], 1920)

    def test_date_config_spreads_the_whole_pool_without_a_count(self):
        with tempfile.TemporaryDirectory() as td:
            entries = [_clip(f"/v/{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00")
                       for i in range(6)]
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.date_config({"mode": "month", "roots": [td], "month": "2026-11"})
                blank, _ = gui.date_config({"mode": "month", "roots": [td],
                                           "month": "2026-11", "videos": ""})
                spaced, _ = gui.date_config({"mode": "month", "roots": [td],
                                            "month": "2026-11", "videos": "  "})
                with self.assertRaises(ValueError):  # 0 no longer means "every file"
                    gui.date_config({"mode": "month", "roots": [td],
                                     "month": "2026-11", "videos": 0})
                with self.assertRaises(ValueError) as negative:
                    gui.date_config({"mode": "month", "roots": [td],
                                     "month": "2026-11", "videos": -3})
        self.assertEqual(len(jobs[0]["sources"]), 6)
        self.assertEqual(jobs[0]["cfg"]["target"], 30.0)
        self.assertEqual(len(blank[0]["sources"]), 6)  # an empty box is the same as none
        self.assertEqual(len(spaced[0]["sources"]), 6)  # and so is one holding only spaces
        self.assertIn("not -3", str(negative.exception))  # typed value kept, not clamped

    def test_date_config_passes_the_montage_count(self):
        with tempfile.TemporaryDirectory() as td:
            entries = [_clip(f"/v/{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(6)]
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.date_config({"mode": "day", "roots": [td],
                                            "date": "2026-11-08", "max_clips": 4,
                                            "montages": 3})
        self.assertEqual(jobs[0]["cfg"]["montages"], 3)

    def test_date_config_builds_every_ready_day_in_one_press(self):
        entries = ([_clip(f"/v/a{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(6)]
                   + [_clip(f"/v/b{i}.mp4", "2026-11-09", f"{8 + i:02d}:00:00") for i in range(2)]
                   + [_clip(f"/v/c{i}.mp4", "2026-11-10", f"{8 + i:02d}:00:00") for i in range(7)])
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, music = gui.date_config({"mode": "days", "roots": [td],
                                               "month": "2026-11", "max_clips": 4})
        self.assertIsNone(music)
        # the 6- and 7-video days are ready; the 2-video one is a button of its own
        self.assertEqual([Path(job["out"]).name for job in jobs],
                         ["2026-11-08_day.mp4", "2026-11-10_day.mp4"])
        self.assertEqual([len(job["sources"]) for job in jobs], [4, 4])
        self.assertTrue(all(job["cfg"]["chrono"] for job in jobs))
        self.assertTrue(all(job["cfg"]["target"] == 20.0 for job in jobs))

    def test_a_month_without_a_ready_day_says_so(self):
        entries = [_clip(f"/v/{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(2)]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                with self.assertRaises(ValueError):
                    gui.date_config({"mode": "days", "roots": [td], "month": "2026-11"})

    def test_a_day_needs_three_videos_to_be_ready(self):
        self.assertTrue(library.day_ready(3))
        self.assertFalse(library.day_ready(2))
        self.assertTrue(library.day_ready(12))

    def test_the_dates_view_marks_ready_days_for_the_page(self):
        entries = ([_clip(f"/v/a{i}.mp4", "2026-11-08") for i in range(3)]
                   + [_clip(f"/v/b{i}.mp4", "2026-11-09") for i in range(2)])
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                view = gui.library_view(td, "2026-11")
        self.assertEqual({d["day"]: d["ready"] for d in view["days"]},
                         {"2026-11-08": True, "2026-11-09": False})

    def test_ready_days_are_the_ones_the_panel_marks(self):
        entries = ([_clip(f"/v/a{i}.mp4", "2026-11-08") for i in range(6)]
                   + [_clip(f"/v/b{i}.mp4", "2026-11-09") for i in range(2)]
                   + [_clip(f"/v/c{i}.mp4", "2026-11-10") for i in range(3)]
                   + [_clip(f"/v/d{i}.mp4", "2026-12-01", orientation="vertical")
                      for i in range(9)])
        self.assertEqual(gui.ready_days(entries, "2026-11"), ["2026-11-08", "2026-11-10"])
        self.assertEqual(gui.ready_days(entries, "2026-12", "horizontal"), [])

    def test_run_config_routes_every_ready_day_instead_of_asking_for_files(self):
        entries = [_clip(f"/v/{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(3)]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.run_config({"mode": "days", "roots": [td], "month": "2026-11"})
        self.assertEqual(len(jobs), 1)
        self.assertEqual(len(jobs[0]["sources"]), 3)

    def test_the_dates_panel_offers_every_ready_day_in_one_press(self):
        self.assertIn("buildDate('days')", gui.PAGE)
        self.assertIn('id="alldays"', gui.PAGE)
        self.assertIn("(d) => d.ready", gui.PAGE)  # the page reads the server's mark
        self.assertNotRegex(gui.PAGE, r"total\s*[<>]=?\s*\d")  # and re-derives nothing

    def test_page_shows_the_pool_cap_and_refuses_a_thin_count(self):
        page = gui.PAGE
        self.assertIn('id="poolinfo"', page)  # the ticked months' file count, beside Spread
        self.assertIn("file(s) in the ticked months", page)
        self.assertIn('id="vhint"', page)
        # the page's floor is the server's: blank means every file, a smaller number is refused
        self.assertIn("const VIDEOS_MIN = " + str(pick.MIN_MONTH_VIDEOS) + ";", page)
        self.assertIn("poolFiles < VIDEOS_MIN", page)  # a thin month is off before it is sent
        self.assertIn("a spread needs ", page)
        self.assertIn('$("videos").value.trim() === "" ? null', page)  # blank is sent as none
        self.assertIn("!thin && !state.blank", page)  # and blank never reads as "draws 0"
        self.assertIn('mode === "month" && (videosState().bad || poolFiles < VIDEOS_MIN)', page)
        self.assertIn("videosState().bad", page)  # and the button is off before the press

    def test_date_config_rejects_a_bad_month_and_missing_folders(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                gui.date_config({"mode": "month", "roots": [td], "month": "2026-13"})
            with self.assertRaises(ValueError):
                gui.date_config({"mode": "day", "roots": [str(Path(td) / "nope")],
                                 "date": "2026-11-08"})
            with self.assertRaises(ValueError):
                gui.date_config({"mode": "week", "roots": [td], "date": "2026-11-08"})

    def test_the_view_returns_the_days_of_every_ticked_month(self):
        entries = ([_clip(f"/v/a{i}.mp4", "2026-10-03", f"{8 + i:02d}:00:00") for i in range(2)]
                   + [_clip(f"/v/b{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00")
                      for i in range(2)])
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                both = gui.library_view(td, "2026-10,2026-11")
                one = gui.library_view(td, "2026-11")
        self.assertEqual([d["day"] for d in both["days"]], ["2026-10-03", "2026-11-08"])
        self.assertEqual(both["picked"], ["2026-10", "2026-11"])
        self.assertEqual(one["picked"], ["2026-11"])
        self.assertEqual([d["day"] for d in one["days"]], ["2026-11-08"])

    def test_a_ticked_month_with_no_footage_keeps_its_tick_and_adds_no_days(self):
        entries = [_clip(f"/v/b{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00") for i in range(2)]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                view = gui.library_view(td, "2026-10,2026-11")
        self.assertEqual(view["picked"], ["2026-10", "2026-11"])  # the tick stands
        self.assertEqual([m["month"] for m in view["months"]], ["2026-11"])  # nothing from it
        self.assertEqual([d["day"] for d in view["days"]], ["2026-11-08"])

    def test_a_spread_can_cover_several_ticked_months(self):
        entries = ([_clip(f"/v/oct{i}.mp4", "2026-10-03", f"{9 + i:02d}:00:00") for i in range(4)]
                   + [_clip(f"/v/nov{i}.mp4", "2026-11-08", f"{9 + i:02d}:00:00")
                      for i in range(4)])
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.date_config({"mode": "month", "roots": [td], "videos": 6,
                                           "months": ["2026-10", "2026-11"]})
        self.assertEqual(len(jobs), 1)  # one montage across both, not one per month
        self.assertEqual({Path(s).name[:3] for s in jobs[0]["sources"]}, {"oct", "nov"})
        self.assertEqual(Path(jobs[0]["out"]).name, "2026-10_2026-11_spread.mp4")

    def test_the_ready_day_sweep_can_span_ticked_months(self):
        entries = ([_clip(f"/v/a{i}.mp4", "2026-10-03", f"{8 + i:02d}:00:00") for i in range(3)]
                   + [_clip(f"/v/b{i}.mp4", "2026-11-08", f"{8 + i:02d}:00:00")
                      for i in range(3)]
                   + [_clip("/v/c.mp4", "2026-11-09", "08:00:00")])
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(library.Library, "entries", return_value=entries):
                jobs, _ = gui.date_config({"mode": "days", "roots": [td], "max_clips": 4,
                                           "months": "2026-10,2026-11"})
        self.assertEqual([Path(job["out"]).name for job in jobs],
                         ["2026-10-03_day.mp4", "2026-11-08_day.mp4"])

    def test_the_dates_panel_ticks_several_months_for_one_spread(self):
        self.assertIn("toggleMonth", gui.PAGE)
        self.assertIn("months: lib.picked || []", gui.PAGE)  # the ticks reach the build
        self.assertIn("&months=", gui.PAGE)                  # and the scan
        self.assertIn("no footage in this scan", gui.PAGE)   # a tick outlives its footage

    def test_library_view_summarises_months_and_days(self):
        with tempfile.TemporaryDirectory() as td:
            entries = [_clip(f"/v/{i}.mp4", "2026-11-08") for i in range(6)]
            with mock.patch.object(library.Library, "entries", return_value=entries):
                view = gui.library_view(td)
        self.assertEqual(view["total"], 6)
        self.assertEqual(view["picked"], ["2026-11"])  # nothing ticked: the newest month
        self.assertEqual(view["months"][0]["days"], 1)
        self.assertEqual(view["days"][0]["total"], 6)
        self.assertEqual(view["date_sources"]["filename"], 6)

    def test_the_scan_counts_the_files_it_probes_for_the_page_bar(self):
        meta = {"width": 1920, "height": 1080, "rotation": 0, "duration": 4.0, "taken": None}
        seen = []
        with tempfile.TemporaryDirectory() as td:
            for i in range(3):
                (Path(td) / f"2026110812{i:02d}00.mp4").write_bytes(b"x")
            with mock.patch.object(library, "_probe_meta", return_value=dict(meta)), \
                    mock.patch.object(library, "cache_root", return_value=Path(td) / "cache"):
                view = gui.library_view(
                    td, progress=lambda done, total, label: seen.append((done, total)))
        self.assertEqual(view["total"], 3)
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])  # one step per probed file

    def test_a_cached_scan_probes_nothing_to_show(self):
        seen = []
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "20261108120000.mp4").write_bytes(b"x")
            with mock.patch.object(library, "cache_root", return_value=Path(td) / "cache"):
                gui.library_view(td, progress=lambda done, total, label: seen.append(done))
                seen.clear()  # the first scan probed it; the second reads the cache
                gui.library_view(td, progress=lambda done, total, label: seen.append(done))
        self.assertEqual(seen, [])

    def test_the_view_says_how_many_files_it_had_to_probe(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "20261108120000.mp4").write_bytes(b"x")
            with mock.patch.object(library, "cache_root", return_value=Path(td) / "cache"):
                first = gui.library_view(td)
                second = gui.library_view(td)
        self.assertEqual(first["probed"], 1)   # nothing cached yet, so it was read
        self.assertEqual(second["probed"], 0)  # the cache answered: the page shows its badge


class ScanBarTest(unittest.TestCase):
    """The dates panel probes a folder before it can answer: the bar counts those files."""

    def test_the_status_carries_a_scan_only_while_it_probes(self):
        self.assertIsNone(gui.SCAN.snapshot())  # idle: nothing for the bar to show
        gui.SCAN.begin()
        try:
            gui.SCAN.step(4, 12)
            self.assertEqual(gui.SCAN.snapshot(),
                             {"phase": "probing", "done": 4, "total": 12})
        finally:
            gui.SCAN.clear()
        self.assertIsNone(gui.SCAN.snapshot())

    def test_library_view_hands_the_bar_to_the_probe(self):
        step = gui.SCAN.step
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(gui.library, "Library") as factory:
                factory.return_value.entries.return_value = []
                gui.library_view(td, progress=step)
        self.assertIs(factory.call_args.kwargs["progress"], step)

    def test_the_page_watches_the_scan_beside_the_request(self):
        self.assertIn("scanning " + '" + barText(data.scan)', gui.PAGE)
        self.assertIn("clearInterval(watch)", gui.PAGE)


class ClassicPageTest(unittest.TestCase):
    """The UI as it shipped stays one URL away, however the live page changes."""

    def test_the_snapshot_is_the_page_from_before_the_redesign(self):
        page = gui.classic_page()
        self.assertIn('id="alldays"', page)  # the dates panel as it shipped
        self.assertIn("function barText", page)  # the bar beside the timer

    def test_a_missing_snapshot_is_an_error_not_a_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(gui, "PACKAGE", Path(td)):
                with self.assertRaises(OSError):
                    gui.classic_page()

    def test_the_live_page_offers_the_classic_one(self):
        self.assertIn('href="/classic"', gui.PAGE)


class RandomTest(unittest.TestCase):
    """A random montage: ten files that are already scanned, six seconds from each."""

    def _folder(self, td: str, count: int, dur: float = 6.0):
        root = Path(td)
        for i in range(count):
            (root / f"2026010{i % 9 + 1}_12{i:02d}00.mp4").write_bytes(b"x" * 64)

        def cached(path, **_kw):  # stand-in for agent.cached_windows
            return [{"src": str(path), "start": 0.0, "end": dur, "dur": dur,
                     "has_audio": False}]
        return root, cached

    def test_ten_files_six_seconds_each_in_sixty(self):
        with tempfile.TemporaryDirectory() as td:
            _, cached = self._folder(td, 12)
            with mock.patch.object(gui.agent, "cached_windows", side_effect=cached):
                jobs, music = gui.random_config({"roots": [td], "seed": 1})
        self.assertIsNone(music)
        self.assertEqual(len(jobs), 1)
        cfg = jobs[0]["cfg"]
        self.assertEqual(cfg["target"], 60.0)
        self.assertEqual((cfg["min_dur"], cfg["max_dur"]), (6.0, 6.0))
        self.assertEqual(cfg["per_source"], 1)
        self.assertEqual((cfg["tol"], cfg["window_max"]), (0.0, pick.RANDOM_WINDOW))
        self.assertTrue(cfg["strict_window"])  # a cut may not run past its scan window
        self.assertEqual(len(jobs[0]["sources"]), pick.RANDOM_VIDEOS)
        self.assertEqual(len(set(jobs[0]["sources"])), pick.RANDOM_VIDEOS)
        self.assertTrue(Path(jobs[0]["out"]).name.startswith("random_"))
        self.assertEqual(Path(jobs[0]["timeline"]).name,
                         Path(jobs[0]["out"]).name.removesuffix(".mp4") + ".edl.json")

    def test_each_press_draws_a_different_set(self):
        with tempfile.TemporaryDirectory() as td:
            _, cached = self._folder(td, 20)
            with mock.patch.object(gui.agent, "cached_windows", side_effect=cached):
                first, _ = gui.random_config({"roots": [td], "seed": 1})
                second, _ = gui.random_config({"roots": [td], "seed": 2})
        self.assertNotEqual(sorted(first[0]["sources"]), sorted(second[0]["sources"]))

    def test_a_thin_or_short_pool_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            _, cached = self._folder(td, 9)
            with mock.patch.object(gui.agent, "cached_windows", side_effect=cached):
                with self.assertRaises(ValueError):
                    gui.random_config({"roots": [td]})
        with tempfile.TemporaryDirectory() as td:  # windows too short to cut six seconds
            _, short = self._folder(td, 11, dur=3.0)
            with mock.patch.object(gui.agent, "cached_windows", side_effect=short):
                with self.assertRaises(ValueError):
                    gui.random_config({"roots": [td]})


class CachedWindowsTest(unittest.TestCase):
    """One file's saved windows, found without probing or decoding it again."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.clip = self.root / "20260101_120000.mp4"
        self.clip.write_bytes(b"x" * 32)
        self.cache = self.root / "cache"
        self.manifest = {"path": str(self.clip), "key": "clipabcdef012345",
                         "duration": 20.0, "has_audio": True, "size": 32}
        util.save(util.json_dir(self.cache) / "probes", util.key(str(self.clip.resolve())),
                  {"version": probe.CACHE_VERSION, "size": 32,
                   "mtime": round(self.clip.stat().st_mtime, 3), "manifest": self.manifest})
        key = util.key("v2", False, False, 0.25, 8.0, self.manifest["duration"])
        util.save(util.json_dir(self.cache) / "signals", f"{self.manifest['key']}.{key[:8]}",
                  {"key": key, "windows": [{"start": 0.0, "end": 8.0, "dur": 8.0}],
                   "words": {}})

    def tearDown(self):
        self.td.cleanup()

    def test_saved_windows_come_back_for_the_same_scan_settings(self):
        wins = agent.cached_windows(self.clip, self.cache)
        self.assertEqual([w["dur"] for w in wins], [8.0])
        self.assertIsNone(agent.cached_windows(self.clip, self.cache, window_max=6.0))

    def test_a_file_changed_since_it_was_scanned_has_no_cached_windows(self):
        self.clip.write_bytes(b"y" * 40)
        self.assertIsNone(agent.cached_windows(self.clip, self.cache))


class RandomRunTest(unittest.TestCase):
    def test_the_plan_drops_a_window_too_short_to_hold_the_clip(self):
        windows = [{"src": "a.mp4", "start": 0.0, "end": 3.0, "dur": 3.0, "score": 0.9,
                    "features": {}},
                   {"src": "b.mp4", "start": 0.0, "end": 8.0, "dur": 8.0, "score": 0.8,
                    "features": {}}]
        clips = agent.plan(windows, {**agent.DEFAULTS, "target": 6.0, "min_dur": 6.0,
                                     "max_dur": 6.0, "per_source": 1, "tol": 0.0,
                                     "strict_window": True, "arc": False})
        self.assertEqual([c["src"] for c in clips], ["b.mp4"])
        self.assertLessEqual(clips[0]["out"], 8.0)

    def test_a_six_second_clip_can_reuse_windows_scanned_at_eight(self):
        seen = {}
        window = {"src": "a.mp4", "key": "a.mp4", "start": 0.0, "end": 6.0, "dur": 6.0,
                  "has_audio": False,
                  "features": {"peak_db": -20.0, "mean_db": -30.0, "rise": 5.0,
                               "motion": 2.0}}

        def fake(targets, cache, use_asr, use_laugh, window_max=8.0):
            seen["window_max"] = window_max
            return [dict(window)], {}

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(agent, "analyze", side_effect=fake):
            report = agent.run(["a.mp4"], cfg={"target": 6.0, "min_dur": 6.0, "max_dur": 6.0,
                                               "per_source": 1, "tol": 0.0,
                                               "window_max": 8.0},
                               out=Path(td) / "out.mp4", timeline=Path(td) / "out.edl.json",
                               do_render=False)
        self.assertEqual(seen["window_max"], 8.0)
        self.assertEqual(report["clips"], 1)
        self.assertEqual(report["duration"], 6.0)


class CancelTest(unittest.TestCase):
    """The GUI's stop button rides on util.cancel() killing the probes."""

    def test_cancel_stops_a_running_command(self):
        util.cancel_clear()
        threading.Timer(0.3, util.cancel).start()
        started = time.time()
        try:
            with self.assertRaises(util.Cancelled):
                util.run([sys.executable, "-c", "import time; time.sleep(30)"])
        finally:
            util.cancel_clear()
        self.assertLess(time.time() - started, 10)

    def test_a_stop_blocks_the_next_command_until_cleared(self):
        util.cancel()
        try:
            with self.assertRaises(util.Cancelled):
                util.run([sys.executable, "-c", "print('never runs')"])
        finally:
            util.cancel_clear()

    def test_a_stop_kills_a_library_scan(self):
        """Stop also works while the page is probing a folder for dates."""
        slow = lambda path: util.run([sys.executable, "-c", "import time; time.sleep(5)"])
        with tempfile.TemporaryDirectory() as td:
            Path(td, "clip.mp4").write_bytes(b"")
            started = time.time()
            try:
                with mock.patch.object(library, "_probe_meta", slow):
                    threading.Timer(0.4, util.cancel).start()
                    with self.assertRaises(util.Cancelled):
                        gui.library_view(td)
            finally:
                util.cancel_clear()
        self.assertLess(time.time() - started, 4)

    def test_gui_job_stop_marks_the_build_stopping(self):
        job = gui.Job()
        self.assertFalse(job.stop())  # idle: nothing to stop
        job.state = "running"
        try:
            self.assertTrue(job.stop())
            self.assertTrue(job.busy())
            self.assertEqual(job.snapshot()["state"], "stopping")
        finally:
            util.cancel_clear()


class NativeProbeTest(unittest.TestCase):
    """The in-process header read has to say exactly what ffprobe says."""

    def _sample(self, folder: Path) -> Path:
        out = folder / "sample.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ], check=True, capture_output=True)
        return out

    def test_the_header_read_matches_ffprobe(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = self._sample(folder)
            native = probe.probe(src, folder / "c-native")
            native_meta = library._probe_meta(src)
            with mock.patch.object(mp4, "OFF", True):  # force the ffprobe path
                theirs = probe.probe(src, folder / "c-ffprobe")
                their_meta = library._probe_meta(src)
        self.assertEqual(native["key"], theirs["key"])
        self.assertEqual(native["has_audio"], theirs["has_audio"])
        # counted the way ffmpeg counts it, so the analysis cache is keyed the same
        self.assertAlmostEqual(native["duration"], theirs["duration"], delta=0.001)
        for field in ("width", "height", "rotation"):
            self.assertEqual(native_meta[field], their_meta[field], field)
        self.assertAlmostEqual(native_meta["duration"], their_meta["duration"], delta=0.05)

    def test_something_that_is_not_an_mp4_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            junk = Path(td) / "broken.mp4"
            junk.write_bytes(b"this is not a container" * 4)
            self.assertIsNone(mp4.manifest(junk))

    def _video_track(self, path: Path) -> dict:
        with open(path, "rb") as fh:
            moov = next(((s, e) for k, s, e in
                         mp4._boxes(fh, 0, fh.seek(0, 2)) if k == "moov"), None)
            tracks = [mp4._track(fh, s, e)
                      for k, s, e in mp4._boxes(fh, *moov) if k == "trak"]
        return next(t for t in tracks if t["kind"] == "vide")

    def _durations(self, path: Path, folder: Path) -> tuple[float, float]:
        """What the header reader reports, and what ffprobe reports, for one file."""
        native = probe.probe(path, folder / "c-native")
        with mock.patch.object(mp4, "OFF", True):
            theirs = probe.probe(path, folder / "c-ffprobe")
        return native["duration"], theirs["duration"]

    @staticmethod
    def _boxes(raw: bytes):
        pos = 0
        while pos + 8 <= len(raw):
            size = int.from_bytes(raw[pos:pos + 4], "big")
            if size < 8 or pos + size > len(raw):
                raise AssertionError(f"unexpected box layout at {pos}")
            yield raw[pos + 4:pos + 8], raw[pos:pos + size]
            pos += size

    def _strip_edits(self, path: Path) -> None:
        """Rewrite the file without its edit lists, as phone muxers leave a bare ctts."""
        boxes = list(self._boxes(path.read_bytes()))
        self.assertEqual(boxes[-1][0], b"moov", "this rewrite needs the moov last")
        kept = b"".join(box for _, box in boxes[:-1])
        rebuilt = bytearray()
        for kind, box in self._boxes(boxes[-1][1][8:]):
            if kind == b"edts":
                continue
            body = box[8:]
            if kind == b"trak":
                body = b"".join(inner for inner_kind, inner in self._boxes(body)
                                if inner_kind != b"edts")
            rebuilt += (len(body) + 8).to_bytes(4, "big") + kind + body
        path.write_bytes(kept + (len(rebuilt) + 8).to_bytes(4, "big") + b"moov" + rebuilt)

    def test_an_empty_edit_delays_the_media(self):
        """-itsoffset makes ffmpeg write an empty first edit; the delay adds to the length."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = self._sample(folder)
            delayed = folder / "delayed.mp4"
            # delay the picture only, so the delay shows up in the file's length
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-itsoffset", "0.25",
                            "-i", str(src), "-i", str(src),
                            "-map", "0:v", "-map", "1:a", "-c", "copy", str(delayed)],
                           check=True, capture_output=True)
            video = self._video_track(delayed)
            self.assertTrue(video["edits"], "the delay should be an edit list")
            self.assertEqual(video["edits"][0][1], -1, "the first edit should be empty")
            native, theirs = self._durations(delayed, folder)
        self.assertGreater(native, 3.2)  # the delay is counted, not dropped
        self.assertAlmostEqual(native, theirs, delta=0.001)

    def test_a_reorder_delay_starts_the_track(self):
        """B-frames leave a ctts delay; with no edit list that delay is the start time."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            clip = folder / "bframes.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y",
                            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=3",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                            "-c:v", "libx264", "-preset", "veryfast", "-bf", "3",
                            "-c:a", "aac", "-shortest", str(clip)],
                           check=True, capture_output=True)
            self._strip_edits(clip)
            video = self._video_track(clip)
            self.assertEqual(video["edits"], [], "the encode should now have no edit list")
            self.assertGreater(video["delay"], 0, "the encode should keep a reorder delay")
            native, theirs = self._durations(clip, folder)
        self.assertGreater(native, 3.05)  # started late by the reorder delay
        self.assertAlmostEqual(native, theirs, delta=0.001)

    def test_the_duration_follows_the_edit_list(self):
        """A trimmed copy carries an edit list; both readers must count the same length."""
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = self._sample(folder)
            cut = folder / "trimmed.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1", "-i", str(src),
                            "-c", "copy", str(cut)], check=True, capture_output=True)
            with open(cut, "rb") as fh:
                moov = next(((s, e) for k, s, e in
                             mp4._boxes(fh, 0, fh.seek(0, 2)) if k == "moov"), None)
                edits = [mp4._track(fh, s, e)["edits"]
                         for k, s, e in mp4._boxes(fh, *moov) if k == "trak"]
            self.assertTrue(any(edits), "the trim should have written an edit list")
            native = probe.probe(cut, folder / "c-native")
            with mock.patch.object(mp4, "OFF", True):
                theirs = probe.probe(cut, folder / "c-ffprobe")
        self.assertAlmostEqual(native["duration"], theirs["duration"], delta=0.001)


class SpanTest(unittest.TestCase):
    """A build's filename says which months and years its footage came from."""

    def test_span_names_a_day_a_month_or_a_month_range(self):
        self.assertEqual(library.span(["2026-11-08", "2026-11-08"]), "2026-11-08")
        self.assertEqual(library.span(["2026-11-08", "2026-11-02"]), "2026-11")
        self.assertEqual(library.span(["2026-11-08", "2025-02-16"]), "2025-02_2026-11")
        self.assertEqual(library.span([None, ""]), "")
        self.assertEqual(library.span(["2026-11-0{1", "2026-11-0{2"]), "")  # not a date

    def test_capture_day_reads_the_camera_timestamp_in_the_name(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "20260119_084325.mp4"
            path.write_bytes(b"x")
            self.assertEqual(library.capture_day(path), "2026-01-19")
            self.assertEqual(library.span_of([path]), "2026-01-19")

    def test_naming_a_build_fills_the_rows_a_scan_would_read(self):
        meta = {"width": 1920, "height": 1080, "rotation": 0, "duration": 4.0, "taken": None}
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache"
            paths = [Path(td) / name for name in ("20260119_084325.mp4", "20261108120000.mp4")]
            for path in paths:
                path.write_bytes(b"x")
            with mock.patch.object(library, "_probe_meta", return_value=dict(meta)) as probed:
                self.assertEqual(library.span_of(paths, cache=cache), "2026-01_2026-11")
                rows = library.Library(cache=cache).metadata(paths)
            self.assertEqual(probed.call_count, len(paths))  # read once, then cached
            self.assertEqual(rows[str(paths[0])]["width"], 1920)
            self.assertEqual(library.Library(cache=cache).orientation_map(paths)[str(paths[0])],
                             "landscape")

    def test_a_build_of_files_from_two_months_is_named_for_both(self):
        with tempfile.TemporaryDirectory() as td:
            names = ("20261108120000.mp4", "20250216120000.mp4")
            paths = []
            for name in names:
                paths.append(Path(td) / name)
                paths[-1].write_bytes(b"x")
            self.assertEqual(library.span_of(paths), "2025-02_2026-11")


class ScanCacheTest(unittest.TestCase):
    """A clip is decoded once per threshold, however its windows are cut."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.cache = self.root / "cache"
        self.path = self.root / "20260119_084325.mp4"
        self.path.write_bytes(b"x")
        self.manifest = {"path": str(self.path), "key": "clip0123456789ab",
                         "duration": 10.0, "has_audio": True, "size": 1}
        self.gray = np.zeros((60, signals.MOTION_H, signals.MOTION_W), np.uint8)
        self.scans = []

    def tearDown(self):
        self.td.cleanup()

    def _analyze(self, window_max):
        def scan(*_args, **_kwargs):
            self.scans.append(window_max)
            return [], self.gray
        with mock.patch.object(probe, "probe", return_value=dict(self.manifest)), \
                mock.patch.object(signals, "scan", side_effect=scan), \
                mock.patch.object(signals, "collect",
                                  side_effect=lambda m, wins, **k: (wins, [])):
            return agent._analyze_file(self.path, self.cache, False, False, 0.25, window_max)

    def test_a_new_window_length_reuses_the_decode(self):
        self._analyze(8.0)
        self._analyze(12.0)
        self._analyze(8.0)
        self.assertEqual(len(self.scans), 1, "only the first build should decode the clip")
        slots = sorted(p.name for p in (self.cache / "json" / "signals").iterdir())
        self.assertEqual(len(slots), 2, "each window length keeps its own slot")

    def test_a_single_slot_cache_is_adopted_without_a_new_scan(self):
        cdir = self.cache / "json" / "signals"
        cdir.mkdir(parents=True)
        key = util.key("v2", False, False, 0.25, 8.0, self.manifest["duration"])
        saved = {"key": key, "windows": [{"start": 0.0, "end": 2.0, "dur": 2.0}], "words": {}}
        (cdir / f"{self.manifest['key']}.json").write_text(json.dumps(saved))
        wins, _words, cached = self._analyze(8.0)
        self.assertTrue(cached, "a cache hit should be reported as one")
        self.assertEqual(self.scans, [], "an existing slot must not cost a decode")
        self.assertEqual(len(wins), 1)
        self.assertEqual(len(list(cdir.glob(f"{self.manifest['key']}.*.json"))), 1,
                         "the old entry should be re-saved under its own key")

    def test_window_motion_matches_the_frames_it_replaces(self):
        rng = np.random.default_rng(0)
        gray = rng.integers(0, 255, (40, 4, 4), dtype=np.uint8)
        trace = signals.motion_trace(gray)
        for t0, t1 in ((0.0, 2.0), (1.5, 3.0), (4.0, 4.25)):
            seg = gray[int(t0 * signals.MOTION_FPS):int(t1 * signals.MOTION_FPS)].astype(np.int16)
            want = (float(np.abs(np.diff(seg, axis=0)).mean(axis=(1, 2)).mean())
                    if seg.shape[0] > 1 else 0.0)
            self.assertAlmostEqual(signals.motion_of(trace, t0, t1), want, places=9)


class BrokenClipTest(unittest.TestCase):
    """A clip whose audio or picture cannot be decoded still gets windows, not an abort."""

    def test_an_undecodable_audio_track_scores_on_motion_alone(self):
        manifest = {"path": "broken.mp4", "has_audio": True, "duration": 4.0}
        wins = [{"src": "broken.mp4", "start": 0.0, "end": 2.0, "in": 0.0, "out": 2.0,
                 "dur": 2.0}]
        gray = np.full((24, 90, 160), 7, np.uint8)
        with mock.patch.object(signals, "audio",
                               side_effect=MontageError("Output file does not contain any stream")):
            out, _ = signals.collect(manifest, wins, gray=gray)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["features"]["peak_db"], -120.0)
        self.assertEqual(out[0]["features"]["mean_db"], -120.0)

    def test_an_undecodable_picture_reports_no_motion(self):
        manifest = {"path": "broken.mp4", "has_audio": False, "duration": 4.0}
        wins = [{"src": "broken.mp4", "start": 0.0, "end": 2.0, "in": 0.0, "out": 2.0,
                 "dur": 2.0}]
        with mock.patch.object(signals, "frames", side_effect=MontageError("boom")):
            out, _ = signals.collect(manifest, wins)
        self.assertEqual(out[0]["features"]["motion"], 0.0)


class RunSourcesTest(unittest.TestCase):
    """`run` over a folder leaves out what day and month leave out."""

    def test_a_folder_is_read_with_the_day_and_month_exclusions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            keep = [root / f"2026010{i}_120000.mp4" for i in (1, 2)]
            dropped = [root / "local_RMyvVq9APV_720p.mp4", root / "LRV_0001.mp4",
                       root / "dji_export_20260101120000.mp4", root / ".trashed-1700000000-x.mp4"]
            for path in keep + dropped:
                path.write_bytes(b"x")
            args = types.SimpleNamespace(sources=[str(root)], cache=str(root / "cache"))
            found = [Path(p).name for p in cli._sources(args)]
        self.assertEqual(found, [p.name for p in keep])

    def test_a_file_named_on_the_command_line_is_kept_even_if_it_would_be_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "local_RMyvVq9APV_720p.mp4"
            clip.write_bytes(b"x")
            args = types.SimpleNamespace(sources=[str(clip)], cache=str(Path(td) / "cache"))
            self.assertEqual([Path(p).name for p in cli._sources(args)], [clip.name])


class EventCacheTest(unittest.TestCase):
    def test_words_and_laughs_are_computed_once(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            src.write_bytes(b"x" * 64)
            cache = Path(td) / "cache"
            manifest = {"path": str(src), "key": "k1", "duration": 3.0, "has_audio": True}
            window = {"src": str(src), "key": str(src), "start": 0.0, "end": 3.0,
                      "dur": 3.0, "has_audio": True}
            calls = {"words": 0, "laughs": 0}

            def words(path):
                calls["words"] += 1
                return [{"start": 0.2, "end": 0.8, "word": "hi"}]

            def laughs(path):
                calls["laughs"] += 1
                return [{"start": 1.0, "end": 2.0, "score": 0.9}]

            def run(window_max):
                with mock.patch.object(probe, "probe", return_value=dict(manifest)), \
                        mock.patch.object(signals, "scan",
                                          return_value=([], np.zeros((2, 4, 4), np.uint8))), \
                        mock.patch.object(segment, "windows", return_value=[dict(window)]), \
                        mock.patch.object(signals, "audio",
                                          return_value=np.zeros(0, np.float32)), \
                        mock.patch.object(signals, "transcribe", words), \
                        mock.patch.object(signals, "laugh_events", laughs):
                    return agent.analyze([str(src)], cache=cache, use_asr=True, use_laugh=True,
                                         window_max=window_max, workers=1)

            first, _ = run(8.0)
            second, _ = run(6.0)  # a new window slot, so only the event cache can answer
            self.assertEqual(calls, {"words": 1, "laughs": 1})
            self.assertEqual(first[0]["text"], "hi")
            self.assertEqual(second[0]["text"], "hi")
            self.assertTrue(list((cache / "json" / "asr").glob("*.json")))
            self.assertTrue(list((cache / "json" / "laugh").glob("*.json")))

    def test_a_missing_model_caches_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            src.write_bytes(b"x" * 64)
            cache = Path(td) / "cache"
            manifest = {"path": str(src), "key": "k1", "duration": 3.0, "has_audio": True}
            window = {"src": str(src), "key": str(src), "start": 0.0, "end": 3.0,
                      "dur": 3.0, "has_audio": True}
            with mock.patch.object(probe, "probe", return_value=dict(manifest)), \
                    mock.patch.object(signals, "scan",
                                      return_value=([], np.zeros((2, 4, 4), np.uint8))), \
                    mock.patch.object(segment, "windows", return_value=[dict(window)]), \
                    mock.patch.object(signals, "audio", return_value=np.zeros(0, np.float32)), \
                    mock.patch.object(signals, "transcribe", return_value=None), \
                    mock.patch.object(signals, "laugh_events", return_value=None):
                agent.analyze([str(src)], cache=cache, use_asr=True, use_laugh=True, workers=1)
        self.assertFalse((cache / "json" / "asr").exists())
        self.assertFalse((cache / "json" / "laugh").exists())

    def test_the_whisper_model_is_loaded_once_for_every_clip(self):
        made = []

        class FakeModel:
            def __init__(self, size, device=None, compute_type=None, num_workers=None):
                made.append(size)

            def transcribe(self, path, word_timestamps=False, vad_filter=False):
                word = types.SimpleNamespace(start=0.0, end=0.5, word=" hi")
                return iter([types.SimpleNamespace(words=[word])]), None

        fake = types.ModuleType("faster_whisper")
        fake.WhisperModel = FakeModel
        signals._asr_model.cache_clear()
        self.addCleanup(signals._asr_model.cache_clear)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            first = signals.transcribe("a.mp4")
            second = signals.transcribe("b.mp4")
        self.assertEqual(made, [signals.ASR_MODEL])  # one load for both clips
        self.assertEqual(first, second)
        self.assertEqual(first[0]["word"], "hi")

    def test_a_missing_slot_on_the_default_cache_is_a_miss(self):
        self.assertIsNone(agent._cached_windows(None, {"key": "nope", "duration": 1.0}, "k"))

    def test_the_page_offers_speech_and_laughter(self):
        self.assertIn('id="asr"', gui.PAGE)
        self.assertIn('id="laugh"', gui.PAGE)


class LegacyCacheTest(unittest.TestCase):
    """A cache written before its JSON moved into cache/json/ is still read."""

    PAYLOAD = json.dumps({
        "streams": [{"codec_type": "video", "width": 1920, "height": 1080,
                     "avg_frame_rate": "30/1"},
                    {"codec_type": "audio", "sample_rate": "48000", "channels": 2}],
        "format": {"duration": "9.5"}}).encode()

    def test_a_probe_manifest_in_the_old_folder_is_reused(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            src.write_bytes(b"x" * 64)
            cache = Path(td) / "cache"
            with mock.patch.object(probe, "run", return_value=self.PAYLOAD):
                first = probe.probe(src, cache)
            new, old = cache / "json" / "probes", cache / "probes"
            old.mkdir(parents=True)
            for saved in list(new.glob("*.json")):  # the old layout: one flat folder
                shutil.move(str(saved), str(old / saved.name))
            new.rmdir()
            with mock.patch.object(probe, "run", side_effect=AssertionError("probed again")):
                again = probe.probe(src, cache)
        self.assertEqual(again["duration"], first["duration"])
        self.assertTrue(again["has_audio"])

    def test_a_signal_scan_in_the_old_folder_is_reused(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            src.write_bytes(b"x" * 64)
            cache = Path(td) / "cache"
            windows = [{"src": str(src), "in": 0.5, "out": 2.5, "dur": 2.0}]
            patches = (mock.patch.object(probe, "run", return_value=self.PAYLOAD),
                       mock.patch.object(signals, "scan",
                                         return_value=([], np.zeros((2, 4, 4), np.uint8))),
                       mock.patch.object(segment, "windows", return_value=windows),
                       mock.patch.object(signals, "collect", return_value=(windows, [])))
            with patches[0], patches[1], patches[2], patches[3]:
                first = agent.analyze([str(src)], cache=cache, workers=1)
            scan_file = next((cache / "json" / "signals").glob("*.json"))
            # the old layout: cache/<clip key>/signals.json, keyed by the clip alone
            old = cache / scan_file.stem.split(".")[0]
            old.mkdir()
            shutil.move(str(scan_file), str(old / "signals.json"))
            with mock.patch.object(probe, "run", return_value=self.PAYLOAD), mock.patch.object(
                    signals, "scan", side_effect=AssertionError("scanned again")):
                second = agent.analyze([str(src)], cache=cache, workers=1)
        self.assertEqual(first[0], second[0])  # same windows, and nothing was scanned

    def test_a_date_cache_in_the_old_place_is_reused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "20261108120000.mp4").write_bytes(b"x")
            cache = root / "cache"
            calls = []

            def fake_probe(path):
                calls.append(path)
                return {"width": 1920, "height": 1080, "rotation": 0, "duration": 5.0,
                        "taken": None}

            with mock.patch.object(library, "_probe_meta", fake_probe):
                first = library.Library(cache=cache, workers=1).entries([str(root)])
            self.assertTrue((cache / "json" / "dates.json").is_file())
            shutil.move(str(cache / "json" / "dates.json"), str(cache / "dates.json"))
            with mock.patch.object(library, "_probe_meta", fake_probe):
                second = library.Library(cache=cache, workers=1).entries([str(root)])
        self.assertEqual(len(calls), 1)  # the second scan read the old file
        self.assertEqual([e["day"] for e in first], [e["day"] for e in second])


class ProbeCacheTest(unittest.TestCase):
    """A montage reuses the manifest of a file it has already probed."""

    PAYLOAD = json.dumps({
        "streams": [{"codec_type": "video", "width": 1080, "height": 1920,
                     "avg_frame_rate": "30/1"},
                    {"codec_type": "audio", "sample_rate": "48000", "channels": 2}],
        "format": {"duration": "12.5"}}).encode()

    def test_a_second_probe_comes_from_the_cache(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            src.write_bytes(b"x" * 64)
            cache = Path(td) / "cache"
            with mock.patch.object(probe, "run", return_value=self.PAYLOAD) as runner:
                first = probe.probe(src, cache)
                second = probe.probe(src, cache)
                src.write_bytes(b"x" * 128)  # a changed file is probed again
                probe.probe(src, cache)
            self.assertTrue((cache / "json" / "probes").is_dir())
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(first, second)
        self.assertEqual(second["duration"], 12.5)
        self.assertTrue(second["has_audio"])


class ClipCacheTest(unittest.TestCase):
    """Normalised clips kept between builds, and the lease that stops the folder growing."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.src = self.root / "a.mp4"
        self.src.write_bytes(b"x" * 64)
        self.folder = self.root / "clips"
        self.folder.mkdir()

    def clip(self, at=0.0, dur=2.0):
        return {"src": str(self.src), "in": at, "out": at + dur, "dur": dur}

    def key(self, clip=None, w=320, h=240, fps=30, fit="pad", crf=20):
        return rendermod._clip_key(clip or self.clip(), w, h, fps, fit, crf, "veryfast")

    @staticmethod
    def encode(clip, out, *args):
        Path(out).write_bytes(b"part")

    def part(self, at=0.0, crf=20):
        clip = self.clip(at)
        return rendermod._part(clip, self.folder, 320, 240, 30, "pad", crf, "veryfast")

    def test_a_part_is_encoded_once_and_reused_after_it(self):
        with mock.patch.object(rendermod, "_segment", side_effect=self.encode) as encode:
            first, fresh = self.part()
            second, again = self.part()
        self.assertEqual((fresh, again), (True, False))
        self.assertEqual((first, first.read_bytes()), (second, b"part"))
        self.assertEqual(encode.call_count, 1)  # the second cut never called ffmpeg

    def test_the_key_follows_the_clip_and_the_encode(self):
        keys = {self.key(), self.key(self.clip(1.0)), self.key(crf=24),
                self.key(w=1080, h=1920, fit="fill")}
        self.assertEqual(len(keys), 4)
        # both routes to a silent part cut the same file the same way: one part serves both
        self.assertEqual(self.key({**self.clip(), "has_audio": False}),
                         self.key({**self.clip(), "source_audio": False}))

    def test_a_rewritten_source_is_a_new_part(self):
        before = self.key()
        self.src.write_bytes(b"y" * 128)
        os.utime(self.src, (1_000_000, 1_000_000))
        self.assertNotEqual(before, self.key())

    def test_reusing_a_part_starts_its_lease_again(self):
        with mock.patch.object(rendermod, "_segment", new=self.encode):
            part, _ = self.part()
        old = time.time() - 6 * 24 * 3600  # six days old: still inside the week
        os.utime(part, (old, old))
        with mock.patch.object(rendermod, "_segment",
                               side_effect=AssertionError("encoded again")):
            self.part()
        self.assertGreater(part.stat().st_mtime, old + 3600)

    def test_old_parts_go_and_recent_ones_stay(self):
        now = time.time()
        for name, days in (("old.mkv", 8), ("fresh.mkv", 1)):
            path = self.folder / name
            path.write_bytes(b"x")
            os.utime(path, (now - days * 86400, now - days * 86400))
        with mock.patch.object(rendermod, "log"):
            self.assertEqual(rendermod.prune_clips(self.folder), 1)
        self.assertEqual([p.name for p in self.folder.glob("*.mkv")], ["fresh.mkv"])

    def test_a_zero_ttl_keeps_nothing_between_builds(self):
        with mock.patch.object(rendermod, "_segment", new=self.encode):
            part, _ = self.part()
        with mock.patch.object(rendermod, "CLIP_TTL_HOURS", 0.0),                 mock.patch.object(rendermod, "log"):
            self.assertEqual(rendermod.prune_clips(self.folder), 1)
        self.assertFalse(part.exists())

    def test_a_failed_encode_leaves_no_part_behind(self):
        with mock.patch.object(rendermod, "_segment", side_effect=MontageError("boom")):
            with self.assertRaises(MontageError):
                self.part()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_a_cache_root_that_refuses_the_folder_says_so(self):
        (self.root / "cache").mkdir()
        (self.root / "cache" / "clips").write_text("not a folder")
        with self.assertRaises(MontageError) as caught:
            rendermod.clip_cache(self.root / "cache")
        self.assertIn("clip cache", str(caught.exception))


@unittest.skipUnless(have("ffmpeg") and have("ffprobe"), "ffmpeg/ffprobe not available")
class RenderCacheTest(unittest.TestCase):
    """A second render of the same timeline encodes nothing: every part is in the cache."""

    def _source(self, path):
        subprocess.run(["ffmpeg", "-v", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=3",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(path)], check=True, capture_output=True)

    def test_the_second_render_reuses_every_part(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "v.mp4"
            self._source(src)
            edl = edlmod.build([{"src": str(src), "in": 0.0, "out": 1.5},
                                {"src": str(src), "in": 1.5, "out": 3.0}],
                               target=3.0,
                               render_opts={"width": 160, "height": 120, "fps": 24})
            lines = []
            cache = Path(td) / "cache"
            util.set_log_sink(lines.append)
            try:
                rendermod.render(edl, Path(td) / "one.mp4", cache=cache)
                lines.clear()
                rendermod.render(edl, Path(td) / "two.mp4", cache=cache)
            finally:
                util.set_log_sink(None)
            self.assertTrue((Path(td) / "one.mp4").is_file())
            self.assertTrue((Path(td) / "two.mp4").is_file())
            self.assertEqual(len(list((cache / "clips").glob("*.mkv"))), 2)
            self.assertIn("2 of 2 clip(s) reused from the clip cache", lines)
            self.assertFalse([line for line in lines if line.endswith(" rendered")])


class JobTimerTest(unittest.TestCase):
    """The build panel's run timer and estimate, read from the pipeline's own log lines."""

    def feed(self, job, lines):
        for line, now in lines:
            job.append(line, now)
        return job.snapshot()

    def started(self):
        job = gui.Job()
        job.state, job.job_started = "running", 100.0
        return job

    def test_the_scan_reports_progress_and_a_time_left(self):
        job = self.started()
        self.feed(job, [("[montage] scanned 1/96: a.mp4", 100.0),
                        ("[montage] scanned 40/96: b.mp4", 160.0)])
        progress = job.snapshot()["progress"]
        self.assertEqual((progress["phase"], progress["done"], progress["total"]),
                         ("scanning", 40, 96))
        self.assertEqual(progress["eta"], 86)  # 39 files in 60 s, 56 still to go

    def test_cached_files_count_as_scan_progress(self):
        job = self.started()
        progress = self.feed(job, [("cached 1/10: a.mp4", 100.0),
                                   ("cached 5/10: b.mp4", 120.0)])["progress"]
        self.assertEqual((progress["phase"], progress["done"], progress["eta"]),
                         ("scanning", 5, 25))

    def test_a_cached_part_still_moves_the_render_progress(self):
        job = self.started()
        progress = self.feed(job, [("clip 1/4 cached", 100.0),
                                   ("clip 3/4 cached", 130.0)])["progress"]
        self.assertEqual((progress["phase"], progress["done"], progress["total"]),
                         ("rendering", 3, 4))

    def test_the_render_estimate_counts_the_montages_left(self):
        job = self.started()
        data = self.feed(job, [
            ("[montage] timeline -> x.edl.json (8.0s) [montage 2/3]", 170.0),
            ("[montage] clip 1/8 rendered", 175.0),
            ("[montage] clip 3/8 rendered", 205.0)])
        progress = data["progress"]
        self.assertEqual((progress["phase"], progress["done"], progress["total"]),
                         ("rendering", 3, 8))
        self.assertEqual((data["montage"], data["montages"]), (2, 3))
        self.assertEqual(progress["eta"], 150)  # 15 s a clip, 5 left, montages 2 and 3

    def test_a_new_montage_hides_the_finished_one_s_counts(self):
        job = self.started()
        data = self.feed(job, [("[montage] timeline -> x.edl.json (8.0s) [montage 1/2]", 170.0),
                               ("clip 4/4 rendered", 200.0)])
        self.assertEqual((data["montage"], data["progress"]["done"]), (1, 4))
        # the next montage's marker arrives before any of its own clips: no count to show
        data = self.feed(job, [("[montage] timeline -> y.edl.json (8.0s) [montage 2/2]", 210.0)])
        self.assertEqual((data["montage"], data["progress"]), (2, None))
        data = self.feed(job, [("clip 1/4 rendered", 215.0)])
        self.assertEqual((data["montage"], data["progress"]["done"]), (2, 1))

    def test_a_new_job_does_not_inherit_the_last_montage(self):
        job = self.started()
        self.assertEqual(self.feed(job, [
            ("[montage] timeline -> x.edl.json (8.0s) [montage 3/3]", 170.0),
            ("[montage] clip 8/8 rendered", 200.0)])["montage"], 3)  # job one's last
        # the second job starts its own montages, and a job that cuts one never logs a marker,
        # so the label must be gone before its render rather than for its scan only
        data = self.feed(job, [("[montage] scanned 1/12: a.mp4", 205.0),
                               ("[montage] clip 1/5 rendered", 215.0)])
        self.assertEqual((data["progress"]["phase"], data["montage"], data["montages"]),
                         ("rendering", 0, 0))

    def test_the_last_clip_leaves_no_estimate_to_show(self):
        job = self.started()
        progress = self.feed(job, [("clip 7/8 rendered", 175.0),
                                   ("clip 8/8 rendered", 190.0)])["progress"]
        self.assertEqual(progress["done"], 8)
        self.assertIsNone(progress["eta"])

    def test_a_finished_job_reports_how_long_it_took(self):
        job = self.started()
        job.job_started = time.time() - 5
        self.assertAlmostEqual(job.snapshot()["elapsed"], 5, delta=1)
        self.assertIsNone(job.snapshot()["took"])
        job._publish([], [], 0, 0, "done")
        self.assertAlmostEqual(job.snapshot()["took"], 5, delta=1)

    def test_the_page_offers_the_timer(self):
        self.assertIn('id="timer"', gui.PAGE)
        self.assertIn("timerText", gui.PAGE)
        self.assertIn("data.montage", gui.PAGE)


class LastBuildTest(unittest.TestCase):
    """A finished build outlives the page reload -- and the server restart behind it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.video = self.folder / "video"
        self.video.mkdir()
        patcher = mock.patch.multiple(gui, LAST_FILE=self.folder / "last.json",
                                      VIDEO_DIR=self.video)
        patcher.start()
        self.addCleanup(patcher.stop)

    def publish(self, names=("2025-11-03_day.mp4",), state="done"):
        for name in names:
            (self.video / name).write_bytes(b"x")
        parts = [{"label": "2025-11-03", "montage": i + 1, "of": len(names), "clips": 4,
                  "duration": 30.0, "target": 30.0, "output": name}
                 for i, name in enumerate(names)]
        job = gui.Job()
        job._publish(parts, list(names), len(names), len(names), state)
        return job

    def test_a_finished_build_is_saved_and_read_back_after_a_restart(self):
        self.publish()
        self.assertTrue((self.folder / "last.json").is_file())
        reloaded = gui.Job()  # the page loading after the server was restarted
        reloaded.last = gui._read_last()
        last = reloaded.snapshot()["last"]
        self.assertEqual(last["report"]["clips"], 4)
        self.assertEqual(len(last["outputs"]), 1)
        self.assertTrue(last["outputs"][0].startswith("/output/2025-11-03_day.mp4?v="))

    def test_a_stop_before_anything_rendered_keeps_the_build_that_did(self):
        self.publish()
        self.publish(names=(), state="stopped")
        self.assertEqual(gui._read_last()["outputs"], ["2025-11-03_day.mp4"])

    def test_a_saved_build_whose_file_is_gone_is_not_offered(self):
        job = self.publish()
        (self.video / "2025-11-03_day.mp4").unlink()
        self.assertIsNone(job.snapshot()["last"])
        reloaded = gui.Job()
        reloaded.last = gui._read_last()
        self.assertIsNone(reloaded.snapshot()["last"])

    def test_a_record_the_page_did_not_write_is_ignored(self):
        record = self.folder / "last.json"
        for junk in ("{half a record", "[1, 2]", "3", '{"report": 1}', '{"report": {}}'):
            record.write_text(junk)
            self.assertIsNone(gui._read_last(), junk)

    def test_only_the_fields_the_page_draws_are_kept(self):
        (self.video / "a.mp4").write_bytes(b"x")  # a montage the record can still offer
        (self.folder / "last.json").write_text(
            '{"report": {"clips": 2}, "outputs": ["a.mp4", 7], "finished": 12, '
            '"state": "error", "days": {"2025-11-11": "failed"}}')
        self.assertEqual(gui._read_last(), {"report": {"clips": 2}, "outputs": ["a.mp4"],
                                            "state": "error",
                                            "days": {"2025-11-11": "failed"}})

    def test_the_days_a_sweep_covered_come_back_with_the_record(self):
        (self.video / "2025-11-03_day.mp4").write_bytes(b"x")
        sweep = gui.Job()
        sweep.days = {"2025-11-03": "done", "2025-11-04": "failed"}
        sweep._publish([{"label": "2025-11-03", "montage": 1, "of": 1, "clips": 2,
                         "duration": 10.0, "target": 10.0, "output": "2025-11-03_day.mp4"}],
                       ["2025-11-03_day.mp4"], 1, 1, "done")
        reloaded = gui.Job()  # the page reloading after the server restarted
        reloaded.restore()
        self.assertEqual(reloaded.snapshot()["days"], sweep.days)
        reloaded._begin()  # starting a run covers no day by itself, so the marks stay
        self.assertEqual(reloaded.snapshot()["days"], sweep.days)

    def test_a_trim_keeps_the_marks_of_the_days_it_never_touched(self):
        (self.video / "2025-11-03_day.mp4").write_bytes(b"x")
        (self.video / "2025-11-03_trim.mp4").write_bytes(b"x")
        sweep = gui.Job()
        sweep.days = {"2025-11-03": "done", "2025-11-04": "failed"}
        sweep._publish([{"label": "2025-11-03", "montage": 1, "of": 1, "clips": 2,
                         "duration": 10.0, "target": 10.0, "output": "2025-11-03_day.mp4"}],
                       ["2025-11-03_day.mp4"], 1, 1, "done")
        trim = gui.Job()
        trim.restore()
        trim._begin()  # a trim names no day
        trim._publish([{"label": "trimmed", "montage": 1, "of": 1, "clips": 1,
                        "duration": 4.0, "target": 10.0, "output": "2025-11-03_trim.mp4"}],
                      ["2025-11-03_trim.mp4"], 1, 1, "done")
        reloaded = gui.Job()  # the record is now the trim's, and it carries the marks
        reloaded.restore()
        self.assertEqual(reloaded.last["outputs"], ["2025-11-03_trim.mp4"])
        self.assertEqual(reloaded.snapshot()["days"], sweep.days)

    def test_a_single_day_build_keeps_the_marks_of_the_days_it_did_not_build(self):
        (self.video / "2025-11-03_day.mp4").write_bytes(b"x")
        (self.video / "2025-11-04_day.mp4").write_bytes(b"x")
        sweep = gui.Job()
        sweep.days = {"2025-11-03": "failed", "2025-11-04": "skipped"}
        sweep._publish([{"label": "2025-11-04", "montage": 1, "of": 1, "clips": 2,
                         "duration": 10.0, "target": 10.0, "output": "2025-11-04_day.mp4"}],
                       ["2025-11-04_day.mp4"], 1, 1, "done")
        one = gui.Job()
        one.restore()
        one._begin()
        one._day("2025-11-03", "done")  # the only day this run covers
        one._publish([{"label": "2025-11-03 vertical (2)", "montage": 1, "of": 1,
                       "clips": 3, "duration": 10.0, "target": 10.0,
                       "output": "2025-11-03_day.mp4"}],
                     ["2025-11-03_day.mp4"], 1, 1, "done")
        reloaded = gui.Job()  # the record is the single day's, and 11-04's mark stayed
        reloaded.restore()
        self.assertEqual(reloaded.snapshot()["days"],
                         {"2025-11-03": "done", "2025-11-04": "skipped"})

    def test_the_map_keeps_the_newest_months_and_the_month_a_run_names(self):
        job = gui.Job()
        job.days = {"2025-08-04": "done", "2025-09-05": "done", "2025-10-06": "failed"}
        job._bound_days([{"day": "2025-10-06"}])
        self.assertEqual(job.snapshot()["days"],
                         {"2025-09-05": "done", "2025-10-06": "failed"})
        old = gui.Job()
        old.days = {"2025-01-05": "done", "2025-10-01": "failed", "2025-11-02": "done"}
        old._bound_days([{"day": "2025-01-05"}])  # a build of an old month keeps its own day
        self.assertEqual(len(old.snapshot()["days"]), 3)

    def test_the_next_run_cuts_a_record_that_holds_a_year_of_marks(self):
        (self.video / "a.mp4").write_bytes(b"x")
        (self.folder / "last.json").write_text(json.dumps({
            "report": {"clips": 2}, "outputs": ["a.mp4"], "state": "done",
            "days": {f"2025-{month:02d}-10": "done" for month in range(1, 13)}}))
        job = gui.Job()  # reading a record seeds the map as it stands; runs keep it bounded
        job.restore()
        job._bound_days([{"day": "2025-12-10"}])
        self.assertEqual(sorted(job.snapshot()["days"]), ["2025-11-10", "2025-12-10"])

    def test_a_record_kept_before_the_outcome_was_is_drawn_as_finished(self):
        (self.video / "a.mp4").write_bytes(b"x")
        (self.folder / "last.json").write_text('{"report": {"clips": 2}, "outputs": ["a.mp4"]}')
        self.assertEqual(gui._read_last()["state"], "done")

    def test_a_failed_run_keeps_what_it_made_and_says_it_stopped_early(self):
        job = self.publish(state="error")
        last = job.snapshot()["last"]
        self.assertEqual(len(last["outputs"]), 1)
        self.assertEqual(last["state"], "error")
        self.assertEqual(gui._read_last()["state"], "error")


class DaySweepTest(unittest.TestCase):
    """Each day in the dates panel says where its own build stands while a sweep runs."""

    def days(self, *days):
        jobs = [{"sources": ["a.mp4"], "cfg": {}, "out": Path(f"{day}.mp4"),
                 "timeline": Path(f"{day}.edl.json"), "day": day, "label": day}
                for day in days]
        job = gui.Job()
        job._begin()
        with job.lock:
            job.days = {j["day"]: "queued" for j in jobs}
        return job, jobs

    def report(self):
        return {"montages": 1, "requested": 1,
                "parts": [{"montage": 1, "clips": 3, "duration": 30.0, "target": 30.0,
                           "output": "one.mp4", "edl": "one.edl.json"}]}

    def run_sweep(self, job, jobs, answers):
        """Drive the sweep with a scripted agent.run: a value returns, an exception raises."""
        steps, seen = iter(answers), []

        def run(*_args, **_kwargs):
            seen.append(dict(job.snapshot()["days"]))  # what the panel shows mid-build
            step = next(steps)
            if isinstance(step, Exception):
                raise step
            return self.report()

        with mock.patch.object(gui.agent, "run", side_effect=run), \
                mock.patch.object(gui, "_write_last"):
            job._work(jobs, None)
        return seen

    def test_each_day_is_marked_until_its_build_is_done(self):
        job, jobs = self.days("2025-11-03", "2025-11-04")
        seen = self.run_sweep(job, jobs, [None, None])
        self.assertEqual(seen[0], {"2025-11-03": "building", "2025-11-04": "queued"})
        self.assertEqual(seen[1], {"2025-11-03": "done", "2025-11-04": "building"})
        self.assertEqual(job.snapshot()["days"],
                         {"2025-11-03": "done", "2025-11-04": "done"})

    def test_a_failed_day_is_marked_and_the_sweep_builds_the_rest(self):
        job, jobs = self.days("2025-11-03", "2025-11-04", "2025-11-05")
        self.run_sweep(job, jobs, [None, ValueError("encoder died"), None])
        data = job.snapshot()
        self.assertEqual(data["days"], {"2025-11-03": "done", "2025-11-04": "failed",
                                         "2025-11-05": "done"})
        # the two days that rendered are a result, and the page is told which one did not
        self.assertEqual([p["label"] for p in data["report"]["parts"]],
                         ["2025-11-03", "2025-11-05"])
        self.assertEqual(data["report"]["failed"],
                         [{"label": "2025-11-04", "error": "encoder died"}])
        self.assertEqual(data["state"], "done")
        self.assertIsNone(data["error"])

    def test_every_day_failing_is_an_error_that_says_why(self):
        job, jobs = self.days("2025-11-03", "2025-11-04")
        self.run_sweep(job, jobs, [ValueError("disk full"), ValueError("disk full")])
        data = job.snapshot()
        self.assertEqual((data["state"], data["error"]), ("error", "disk full"))
        self.assertEqual([f["label"] for f in data["report"]["failed"]],
                         ["2025-11-03", "2025-11-04"])
        self.assertEqual(data["outputs"], [])

    def test_a_stopped_sweep_says_so_on_the_day_it_was_on(self):
        job, jobs = self.days("2025-11-03", "2025-11-04")
        self.run_sweep(job, jobs, [gui.Cancelled()])
        self.assertEqual(job.snapshot()["days"], {"2025-11-03": "stopped",
                                                   "2025-11-04": "skipped"})

    def test_a_split_run_builds_the_same_day_twice_before_it_is_done(self):
        job, jobs = self.days("2025-11-03", "2025-11-03")
        seen = self.run_sweep(job, jobs, [None, None])
        self.assertEqual(seen[1], {"2025-11-03": "building"})  # the other half is still due
        self.assertEqual(job.snapshot()["days"], {"2025-11-03": "done"})


class DayJobTest(unittest.TestCase):
    """A date job names the day it builds, so a sweep can report each one separately."""

    def picks(self, *days):
        return [{"day": day, "path": f"{day}-{i}.mp4"} for i, day in enumerate(days)]

    def test_a_day_job_carries_its_day_and_a_month_spread_carries_none(self):
        one = gui._date_job(self.picks("2025-11-03", "2025-11-03"), "2025-11-03", "day",
                            "any", 2, None, {})
        self.assertEqual(one["day"], "2025-11-03")
        month = gui._date_job(self.picks("2025-11-03", "2025-11-07"), "2025-11", "spread",
                              "any", 2, None, {})
        self.assertIsNone(month["day"])


class SourceSafetyTest(unittest.TestCase):
    """A build reads the clips; it must never be able to write over one of them."""

    def test_a_destination_that_names_a_clip_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "20260101_120000.mp4"
            clip.write_bytes(b"original")
            edl = edlmod.build([{"src": str(clip), "in": 0.0, "out": 1.0, "dur": 1.0}])
            scoring = {"file": str(clip)}
            with_music = edlmod.build([{"src": str(clip), "in": 0.0, "out": 1.0, "dur": 1.0}],
                                      music=scoring)
            attempts = (("guard", lambda: util.guard_output(clip, [str(clip)])),
                        ("timeline", lambda: edlmod.save(edl, clip)),
                        ("montage", lambda: rendermod.render(edl, clip)),
                        ("other casing", lambda: rendermod.render(edl, str(clip).upper())),
                        ("music bed", lambda: rendermod.render(with_music,
                                                               Path(td) / "out.mp4")))
            for label, attempt in attempts:
                with self.subTest(label):
                    with self.assertRaises(MontageError):
                        attempt()
            self.assertEqual(clip.read_bytes(), b"original")  # still the clip

    def test_the_analyze_report_is_refused_over_a_clip(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "20260101_120000.mp4"
            clip.write_bytes(b"original")
            args = types.SimpleNamespace(sources=[str(clip)], cache=None, asr=False,
                                         laugh=False, out=str(clip))
            with mock.patch.object(cli.agent, "analyze", return_value=([], {})):
                with self.assertRaises(MontageError):
                    cli._analyze(args)
            self.assertEqual(clip.read_bytes(), b"original")  # still the clip

    def test_the_analyze_report_is_written_beside_the_clip(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "20260101_120000.mp4"
            clip.write_bytes(b"original")
            report = Path(td) / "windows.json"
            args = types.SimpleNamespace(sources=[str(clip)], cache=None, asr=False,
                                         laugh=False, out=str(report))
            with mock.patch.object(cli.agent, "analyze", return_value=([], {})):
                self.assertEqual(cli._analyze(args), 0)
            self.assertEqual(json.loads(report.read_text()), {"windows": [], "words": {}})
            self.assertEqual(clip.read_bytes(), b"original")

    def test_an_output_beside_the_clips_is_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.mp4"
            clip.write_bytes(b"original")
            edl = edlmod.build([{"src": str(clip), "in": 0.0, "out": 1.0, "dur": 1.0}])
            written = edlmod.save(edl, Path(td) / "clip.edl.json")
            self.assertEqual(written.name, "clip.edl.json")
            self.assertEqual(clip.read_bytes(), b"original")


class ProgressBarTest(unittest.TestCase):
    """The scan bar: one redrawn line on a terminal, a line per file anywhere else."""

    class Stream:
        def __init__(self, tty):
            self.tty, self.written = tty, []

        def write(self, text):
            self.written.append(text)

        def flush(self):
            pass

        def isatty(self):
            return self.tty

    def test_a_terminal_draws_one_bar_and_a_log_line_wipes_it_first(self):
        stream = self.Stream(tty=True)
        with mock.patch.object(sys, "stderr", stream), mock.patch.object(util, "_BAR", ""):
            util.progress(5, 10, "a.mp4")
            self.assertTrue(util.bar_live())  # detail lines can step aside for it
            bar = stream.written[-1]
            text = bar[1:]  # the bar is written over the line, so it starts with \r
            self.assertTrue(text.startswith("[#####"), text)  # half of 30 cells
            self.assertIn("] 5/10 (50%) a.mp4", text)
            util.log("next file")  # wipes the bar, then prints on its own line
            self.assertFalse(util.bar_live())
            out = "".join(stream.written)
            self.assertTrue(out.endswith("\r" + " " * len(text) + "\r[montage] next file\n"), out)
            self.assertEqual(util._BAR, "")  # nothing left to wipe

    def test_a_pipe_gets_no_bar_and_keeps_the_per_file_line(self):
        stream = self.Stream(tty=False)
        with mock.patch.object(sys, "stderr", stream), mock.patch.object(util, "_BAR", ""):
            util.progress(5, 10, "a.mp4")  # nothing to overwrite a pipe with
            self.assertFalse(util.bar_live())
            util.log("scanned 5/10: a.mp4")
        self.assertEqual("".join(stream.written), "[montage] scanned 5/10: a.mp4\n")

    def test_a_suppressed_line_still_reaches_the_gui_pane(self):
        lines = []
        with mock.patch.object(sys, "stderr", io.StringIO()):
            util.set_log_sink(lines.append)
            try:
                util.log("scanned 1/2: a.mp4", echo=False)
            finally:
                util.set_log_sink(None)
        self.assertEqual(lines, ["scanned 1/2: a.mp4"])

    def test_the_bar_is_capped_at_the_terminal_width(self):
        stream = self.Stream(tty=True)
        with mock.patch.object(sys, "stderr", stream), mock.patch.object(util, "_BAR", ""), \
                mock.patch.object(shutil, "get_terminal_size", lambda *_: os.terminal_size((40, 24))):
            util.progress(7, 10, "x" * 200)
        self.assertLessEqual(len(stream.written[-1]), 40)


if __name__ == "__main__":
    unittest.main()
