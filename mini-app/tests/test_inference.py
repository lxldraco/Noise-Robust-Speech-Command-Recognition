"""Standard-library unittest suite: audio, feature, rejection and real-checkpoint tests."""
import io
import unittest

import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft

from inference import (SR, SHAPE, DEFAULT_THRESHOLD, KeywordSpotter,
                       add_demo_noise, make_prediction, prepare_wav)


def wav_bytes(x, rate=SR):
    f = io.BytesIO()
    wavfile.write(f, rate, x)
    return f.getvalue()


class AudioTests(unittest.TestCase):
    def test_padding_and_exact_pcm_conversion(self):
        raw = np.array([32767, -32768, 0, 2048], dtype=np.int16)
        clip = prepare_wav(wav_bytes(raw))
        self.assertEqual(clip.wave.shape, (SR,))
        np.testing.assert_array_equal(clip.wave[:4], raw.astype(np.float32)/32768)
        self.assertTrue(np.all(clip.wave[4:] == 0))

    def test_resample_and_downmix(self):
        t = np.arange(44100) / 44100
        x = (np.sin(2*np.pi*440*t)*12000).astype(np.int16)
        c = prepare_wav(wav_bytes(np.column_stack([x,x]), 44100))
        self.assertEqual(c.wave.shape, (SR,))
        self.assertEqual(c.source_rate, 44100)
        self.assertEqual(np.argmax(np.abs(rfft(c.wave))), 440)
        self.assertGreater(c.rms, 0.2)

    def test_long_recording_selects_speech_window(self):
        x = np.zeros(3*SR, np.int16)
        x[SR:2*SR] = 10000
        c = prepare_wav(wav_bytes(x))
        self.assertAlmostEqual(c.start_seconds, 1)
        self.assertTrue(np.all(c.wave > 0.3))

    def test_invalid_audio(self):
        for bad in [b"", b"not wav", wav_bytes(np.array([np.nan], np.float32)),
                    wav_bytes(np.zeros(31*SR, np.int16))]:
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                prepare_wav(bad)

    def test_noise_snr_and_determinism(self):
        x = (0.25*np.sin(2*np.pi*440*np.arange(SR)/SR)).astype(np.float32)
        np.testing.assert_array_equal(add_demo_noise(x,None), x)
        for target in (20, 10, 0):
            y = add_demo_noise(x,target)
            np.testing.assert_array_equal(y, add_demo_noise(x,target))
            actual = 10*np.log10(np.mean(x*x)/np.mean((y-x)**2))
            self.assertAlmostEqual(float(actual), target, places=4)


class PredictionTests(unittest.TestCase):
    labels = ["yes", "no", "_unknown_", "_silence_"]

    def test_rejection_and_candidate(self):
        self.assertEqual(make_prediction(self.labels, [.8,.1,.05,.05], .1).decision, "YES")
        self.assertEqual(make_prediction(self.labels, [.8,.1,.05,.05], .0).decision, "No command")
        self.assertEqual(make_prediction(self.labels, [.4,.3,.2,.1], .1).decision, "No command")
        self.assertEqual(make_prediction(self.labels, [.1,.1,.7,.1], .1).decision, "No command")
        self.assertEqual(make_prediction(self.labels, [.1,.1,.1,.7], .1).decision, "No command")

    def test_probability_validation(self):
        with self.assertRaises(ValueError):
            make_prediction(self.labels, [.1,.1,.1,.1], .1)


class RealCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spotter = KeywordSpotter()

    def test_artifacts_and_feature_shape(self):
        s = self.spotter
        self.assertEqual(s.labels, ("down","go","left","no","off","on","right","stop","up","yes","_silence_","_unknown_"))
        for model in s.models.values():
            self.assertEqual(model.count_params(), 24412)
        x = np.zeros(SR, np.float32)
        f = s.features(x)
        self.assertEqual(f.shape, (1,*SHAPE))
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_allclose(f, (np.float32(np.log(1e-10))-s.mean)/s.std, atol=1e-5)

    def test_both_real_checkpoints_inference(self):
        s = self.spotter
        x = (0.15*np.sin(2*np.pi*400*np.arange(SR)/SR)).astype(np.float32)
        for waveform in (x, add_demo_noise(x, 0), np.zeros(SR, np.float32)):
            rms = float(np.sqrt(np.mean(waveform**2)))
            results = s.compare(waveform, rms, DEFAULT_THRESHOLD)
            self.assertEqual(set(results), {"CNN-noise","CNN-clean"})
            for result in results.values():
                self.assertEqual(len(result.scores), 12)
                self.assertAlmostEqual(sum(p for _,p in result.scores), 1.0, places=5)
                self.assertTrue(np.isfinite(result.elapsed_ms))
                self.assertEqual(result.label, result.scores[0][0])
                if rms == 0:
                    self.assertEqual(result.decision, "No command")


if __name__ == "__main__":
    unittest.main()
