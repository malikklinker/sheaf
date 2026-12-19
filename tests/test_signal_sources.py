import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from python.sheaf import Scene


class SignalSourceTests(unittest.TestCase):
    def test_instructions_reference_scene_lines_only(self):
        scene = Scene(script_path=__file__)
        (scene.time * 2).sin().named("oscillator")
        signals = scene.to_ir("out")["signals"]
        self.assertEqual(len(signals["source_lines"]), len(signals["ops"]))
        source = Path(__file__).read_text().splitlines()
        for line in signals["source_lines"]:
            self.assertIn(".sin().named", source[line - 1])
        self.assertNotIn(__file__, json.dumps(signals))

    def test_replay_only_accepts_sibling_wav(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            take = folder / "take.json"
            wav = folder / "take.wav"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 48000, 0, "NONE", ""))
                out.writeframes(bytes(16))
            (folder / "link.wav").symlink_to(wav)
            scene = Scene(script_path=folder / "scene.py", mode="stateful")
            scene.input("knob", 0.25)
            recording = {"version": 1, "hz": 120, "inputs": {"knob": [1]}}
            for audio in ("../take.wav", str(wav), "sub\\take.wav", "link.wav",
                          "missing.wav", "take.json", 3):
                with self.subTest(audio=audio):
                    take.write_text(json.dumps(dict(recording, audio=audio)))
                    with self.assertRaises(ValueError):
                        scene.replay(take.name)
                    self.assertEqual(scene.mode, "stateful")
                    self.assertEqual(scene.audio_clips, [])
                    self.assertEqual(scene.to_ir("out")["signals"]["ops"][0]["Input"][1], [0.25])
            take.write_text(json.dumps(dict(recording, audio=wav.name)))
            scene.replay(take.name)
            self.assertEqual(scene.mode, "timeline")
            self.assertEqual(Path(scene.audio_clips[0]["path"]), wav)
            self.assertEqual(scene.audio_clips[0]["start"], 0.0)
