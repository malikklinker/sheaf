import math
import unittest

from python.sheaf import Scene


class AnimationTests(unittest.TestCase):
    def test_hold_changes_on_key(self):
        track = Scene().curve("step", [(0, 2, "hold"), (1, 8, "linear"), (2, 10)])
        self.assertEqual(track.eval(0.999), 2)
        self.assertEqual(track.eval(1), 8)
        self.assertEqual(track.eval(1.5), 9)

    def test_uneven_auto_handles_match_renderer(self):
        track = Scene().curve("auto", [(0, 0), (1, 100), (11, 101), (12, 201)])
        # Both interior slopes use the renderer's weighted harmonic mean.
        slope = 33 / (21 / 100 + 12 / 0.1)
        expected = 100 + 0.15625 + 0.09375 * 10 * slope
        self.assertAlmostEqual(track.eval(3.5), expected, places=5)

    def test_sampled_invalid_rate_holds_first_value(self):
        for fps in (math.nan, math.inf, 0, -1):
            track = Scene().sample_values("lut", [2, 4], fps=fps)
            self.assertEqual(track.eval(1), 2)

    def test_auto_extremum_is_flat(self):
        track = Scene().curve("peak", [(0, 0), (1, 1), (2, 0)])
        self.assertAlmostEqual(track.eval(0.25), 0.15625)
        self.assertAlmostEqual(track.eval(1.75), 0.15625)

    def test_long_curve_reads_only_search_path_and_neighbors(self):
        class CountingKeys(list):
            reads = 0

            def __getitem__(self, index):
                self.reads += 1
                return super().__getitem__(index)

            def __iter__(self):
                raise AssertionError("evaluation scanned the entire curve")

        scene = Scene()
        track = scene.curve("long", [(i, i) for i in range(4096)])
        keys = CountingKeys(scene.tracks["long"]["keys"])
        scene.tracks["long"]["keys"] = keys
        self.assertAlmostEqual(track.eval(3000.25), 3000.25)
        self.assertLess(keys.reads, 40)


class ReactiveTests(unittest.TestCase):
    def test_anonymous_signal_and_reference_reuse(self):
        scene = Scene()
        source = scene.curve("rate", [(0, 1), (2, 2)])
        phase = (source + source).integrate()
        output = scene.shader("wave", "wave.wgsl", params={"x": phase, "y": phase})
        doc = scene.to_ir(output)
        self.assertEqual(doc["signals"]["ops"], [{"Track": "rate"}, {"Add": [0, 0]}, {"Integrate": 1}])
        self.assertEqual(doc["signals"]["outputs"], {"_signal_2": 2})
        self.assertEqual(doc["nodes"][0]["kind"]["Shader"]["params"]["x"], {"Track": "_signal_2"})

    def test_legacy_scene_and_cross_scene_errors(self):
        scene = Scene()
        self.assertNotIn("signals", scene.to_ir("empty"))
        with self.assertRaises(ValueError):
            scene.time + Scene().time
        with self.assertRaises(ValueError):
            scene.time.delay(0)

    def test_replay(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "take.json"
            scene = Scene(mode="stateful")
            scene.input("knob")
            path.write_text('{"version":1,"hz":120,"inputs":{"knob":[0.5,1]}}')
            scene.replay(path)
            self.assertEqual(scene.mode, "timeline")
            self.assertEqual(scene.to_ir("out")["signals"]["ops"][0]["Input"], ["knob", [0.5, 1]])
            path.write_text('{"version":1,"hz":30,"inputs":{"knob":[0.5,1]}}')
            with self.assertRaises(ValueError):
                scene.replay(path)

    def test_loopback_controls(self):
        import socket
        import json
        from python.sheaf_controls import Controls
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(1)
            client = Controls(receiver.getsockname()[1])
            with client.socket:
                client.send(knob=0.75)
                self.assertEqual(json.loads(receiver.recv(4096)), {"knob": 0.75})
