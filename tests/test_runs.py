"""Restarting, inputs and the command line, on a short artificial clip."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import cv2
import numpy as np
from zftrack import runs
from zftrack.__main__ import main, score_run, write_scene


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.scene = write_scene(cls.dir / "scene", 3, 2, 5) / "frames.npy"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_interrupted_run_resumes_to_identical_output(self):
        with mock.patch.object(runs, "CHUNK_S", .5):
            clean = runs.process(self.scene, self.dir / "clean")
            real, calls = runs._detect_chunk, []

            def dies(*a):
                if len(calls) == 2:
                    raise KeyboardInterrupt
                calls.append(1)
                return real(*a)

            out = self.dir / "broken"
            with mock.patch.object(runs, "_detect_chunk", dies), self.assertRaises(KeyboardInterrupt):
                runs.process(self.scene, out)
            self.assertTrue(all(p.name.endswith(".partial") for p in out.iterdir()))  # nothing looks finished
            done = runs.process(self.scene, out)
        self.assertEqual(json.loads((done / "meta.json").read_text())["chunks_reused"], 2)
        for f in ("tracks.csv", "detections.csv"):
            self.assertEqual((done / f).read_bytes(), (clean / f).read_bytes())
        self.assertEqual({p.name for p in done.iterdir()}, set(runs.RESULT_FILES))

    def test_finished_run_is_reused_and_new_settings_get_a_new_folder(self):
        a = runs.process(self.scene, self.dir / "r", seconds=.4)
        stamp = (a / "meta.json").stat().st_mtime_ns
        self.assertEqual(runs.process(self.scene, self.dir / "r", seconds=.4), a)
        self.assertEqual((a / "meta.json").stat().st_mtime_ns, stamp)
        cfg = runs.load_config()
        cfg["tracker"]["noise"] += 1
        self.assertNotEqual(runs.process(self.scene, self.dir / "r", seconds=.4, cfg=cfg), a)

    def test_video_input_needs_the_true_frame_rate(self):
        frames, v = np.load(self.scene)[:40], self.dir / "clip.avi"
        w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 25, frames.shape[:0:-1], isColor=False)
        for f in frames:
            w.write(f)
        w.release()
        d = runs.process(v, self.dir / "v", fps=50)  # the file says 25
        m = json.loads((d / "meta.json").read_text())
        self.assertEqual((m["fps"], m["frames"]), (50, [0, 40]))
        self.assertAlmostEqual(runs.read_tracks(d)[-1].t, 39 / 50, 3)

    def test_command_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["track", str(self.scene), "--out", str(self.dir / "cli"), "--method", "nearest"])
        run = Path(out.getvalue().strip())
        s = score_run(run, self.scene.with_name("truth.npy"))
        self.assertGreater(s["matched"] / s["n_true"], .8)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            main(["track", str(self.dir / "absent.npy")])
        self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
