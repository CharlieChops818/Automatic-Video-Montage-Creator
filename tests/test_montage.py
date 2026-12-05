"""Unit and end-to-end checks for the montage pipeline."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if TOOLS.exists():
    os.environ["PATH"] = f"{TOOLS}{os.pathsep}{os.environ.get('PATH', '')}"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from montage import agent, edl as edlmod, gui, score, selection  # noqa: E402
from montage.util import have  # noqa: E402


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

    def test_arc_keeps_peak_off_the_end(self):
        out = selection.order_arc([{"score": s} for s in (0.1, 0.9, 0.4, 0.5, 0.3)])
        self.assertAlmostEqual(out[2]["score"], 0.9)
        self.assertNotAlmostEqual(out[-1]["score"], 0.9)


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
            self.assertEqual(sorted(v["rel"] for v in deep["videos"]), ["a.mp4", "sub/c.mov"])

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
            self.assertTrue(list(cache.rglob("signals.json")))


if __name__ == "__main__":
    unittest.main()
