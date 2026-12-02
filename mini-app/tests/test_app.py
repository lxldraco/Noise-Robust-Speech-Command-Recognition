"""Simulate the Streamlit recording widget and inspect rendered app outputs.

AppTest does not exercise browser permission dialogs or physical microphones.
"""
import io
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def wav_bytes(x):
    f = io.BytesIO()
    wavfile.write(f, 16000, x)
    return f.getvalue()


class AppTests(unittest.TestCase):
    def assert_no_app_error(self, app):
        self.assertFalse(app.exception, str(app.exception))
        self.assertFalse(app.error, str(app.error))

    def test_microphone_two_models_noise_and_silence(self):
        app = AppTest.from_file(str(APP), default_timeout=45).run()
        self.assert_no_app_error(app)
        self.assertEqual(app.audio_input[0].sample_rate, 16000)
        metrics = {m.label: m.value for m in app.metric}
        self.assertEqual(metrics["Noise CNN · clean accuracy"], "79.51%")
        self.assertEqual(metrics["Noise CNN · 0 dB accuracy"], "59.73%")

        t = np.arange(16000)/16000
        clip = wav_bytes((6000*np.sin(2*np.pi*440*t)).astype(np.int16))
        app.audio_input[0].upload("recording.wav", clip).run()
        self.assert_no_app_error(app)
        self.assertEqual(len([m for m in app.metric if m.label == "Detected command"]), 2)
        self.assertTrue(any("Raw top class:" in m.value for m in app.markdown))

        app.select_slider[0].set_value("0 dB").run()
        self.assert_no_app_error(app)
        self.assertTrue(any("added noise: 0 dB" in c.value for c in app.caption))
        self.assertEqual(len([m for m in app.metric if m.label == "Detected command"]), 2)

        app.audio_input[0].upload("silent.wav", wav_bytes(np.zeros(16000, np.int16))).run()
        self.assert_no_app_error(app)
        self.assertEqual([m.value for m in app.metric if m.label == "Detected command"],
                         ["No command", "No command"])

        app.audio_input[0].clear().run()
        self.assert_no_app_error(app)
        self.assertFalse(any(m.label == "Detected command" for m in app.metric))

    def test_file_upload_and_invalid_wav(self):
        app = AppTest.from_file(str(APP), default_timeout=45).run()
        app.radio[0].set_value("WAV file").run()
        self.assert_no_app_error(app)
        app.file_uploader[0].upload("bad.wav", b"invalid wav", "audio/wav").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Cannot process audio" in e.value for e in app.error))
        app.file_uploader[0].clear().run()
        self.assert_no_app_error(app)
        app.file_uploader[0].upload("silent.wav", wav_bytes(np.zeros(16000,np.int16)), "audio/wav").run()
        self.assert_no_app_error(app)
        self.assertEqual([m.value for m in app.metric if m.label == "Detected command"],
                         ["No command", "No command"])


if __name__ == "__main__":
    unittest.main()
