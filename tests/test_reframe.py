"""Camera geometry and the end-to-end export contract, without private media."""

import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import court
import reframe
from test_mycourt import fixture, decode


class CameraTests(unittest.TestCase):
    def test_follow_ball_and_return(self):
        points = [[] for _ in range(105)]
        for n in range(53, 76):
            t = (n - 53) / 22
            if n != 62:
                points[n] = [(98 + 240*t, 150 - 360*t*(1-t), .7)]
        people = {n: [(np.array([100, 152, 110]), np.array([230, 230, 230]))]
                  for n in range(0, 105, 3)}
        path = reframe.camera(points, people, 75, (338, 150))
        self.assertEqual(path.shape, (210, 3))
        self.assertLess(path[90, 0], 130)
        self.assertLess(path[128, 1], path[90, 1]-40)
        self.assertAlmostEqual(path[150, 0], 338, delta=20)
        self.assertLess(path[-1, 0], 130)
        self.assertLess(np.abs(np.diff(path[:, 0])).max(), 13)
        for n, detections in enumerate(points):
            for x, y, _ in detections:
                u, v, h = path[2*n]
                self.assertLess(abs(x-u)+8, h*.375)
                self.assertLess(abs(y-v)+8, h*.5)

    def test_empty_tracking_and_edges(self):
        for event in (0, 40, 105):
            for rim in ((38, 50), (600, 290)):
                path = reframe.camera([[] for _ in range(105)], {}, event, rim)
                x, y, h = path.T
                self.assertTrue(np.all((x >= h*.375) & (x <= 640-h*.375)))
                self.assertTrue(np.all((y >= h*.5) & (y <= 360-h*.5)))
                self.assertGreater(np.ptp(h), 15)

    def test_export(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            self.enterContext(patch.object(court, "ROOT", base / "任务"))
            self.enterContext(patch.object(reframe, "DETECTOR", base / "unavailable"))
            src = base / "场次.mp4"
            fixture(src)
            p = court.new(src)
            court.put(p / "视觉复核/全场.json", {"task": p.name, "views": [[0, 960, 400]]})
            court.accept(p, {"task": p.name, "groups": {"A": "白衣"}, "shots": [
                {"id": 1, "t": 4, "group": "A"}, {"id": 2, "t": 8, "group": "?"}]})
            original = (p / "缓存/1.mp4").read_bytes()
            with self.assertRaises(ValueError):
                court.export(p, [1], "mix", base / "unknown.mp4", "unknown")
            dest = base / "竖屏.mp4"
            court.main(["export", p.name, "[2,1]", "mix", str(dest), "portrait"])
            self.check_movie(dest, 420)
            self.assertEqual(json.loads((p / "导出.jsonl").read_text())["framing"], "portrait")
            package = base / "分组.zip"
            court.export(p, [1, 2], "players", package, "portrait")
            with zipfile.ZipFile(package) as archive:
                self.assertEqual(len(archive.namelist()), 2)
                for name in archive.namelist():
                    self.check_movie(archive.extract(name, base), 210)
            court.export(p, [1], "mix", base / "横屏.mp4")
            self.assertEqual((base / "横屏.mp4").read_bytes(), original)
            self.assertEqual((p / "缓存/1.mp4").read_bytes(), original)

    def check_movie(self, video, count):
        decode(video)
        result = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)
        ]))
        v, a = result["streams"]
        self.assertEqual((v["width"], v["height"], v["r_frame_rate"]), (1080,1440,"30/1"))
        self.assertEqual(int(v["nb_frames"]), count)
        self.assertEqual(a["codec_name"], "aac")
        self.assertAlmostEqual(float(a["duration"]), count/30, delta=.04)
