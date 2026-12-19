"""Sound features at the video frame rate, all in [0, 1], made for ambient, drone and noise as much as for beats.

    a = Sound("song.wav", fps=30)
    a.level, a.low, a.mid, a.high     loudness overall and per band (bands share one reference, so balance shows)
    a.noise                           noisiness: spectral flatness, 0 = tone or drone, 1 = white noise
    a.bright                          spectral centroid on a log scale, 0 = dark, 1 = bright
    a.onset                           spectral flux, normalised; spikes on attacks
    a.change                          slow novelty: how different the last 2 s are from the next 2 s
    a.silent                          bool, True where the sound is near silence for at least 0.75 s
    a.section                         int per frame, +1 at each new section (silences start one too)
    a.follow(x, attack, release)      one-pole smoothing in seconds: fast attack, slow release, or the reverse
"""
import subprocess

import imageio_ffmpeg
import numpy as np

RATE, WIN = 44100, 4096
BANDS = ((20, 200), (200, 2500), (2500, 16000))


def decode(path):
    """Any audio file -> mono float32 at 44.1 kHz."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def follow(x, fps, attack, release):
    """Smooth x: rises with time constant `attack`, falls with `release` (seconds)."""
    up, down = 1 - np.exp(-1 / max(attack * fps, 1e-6)), 1 - np.exp(-1 / max(release * fps, 1e-6))
    out, y = np.empty_like(x, dtype=np.float64), float(x[0])
    for i, v in enumerate(x):
        y += (v - y) * (up if v > y else down)
        out[i] = y
    return out


class Sound:
    def __init__(self, path, fps=30, range_db=50):
        x = decode(path)
        self.path, self.fps, self.samples = path, fps, x
        self.seconds = len(x) / RATE
        self.n = n = int(self.seconds * fps)
        self.t = np.arange(n) / fps
        at = ((np.arange(n) + 0.5) * RATE / fps).astype(int)
        xp = np.pad(x, (WIN // 2, WIN))
        power = np.abs(np.fft.rfft(xp[at[:, None] + np.arange(WIN)] * np.hanning(WIN), axis=1)) ** 2
        f = np.fft.rfftfreq(WIN, 1 / RATE)
        db = lambda p: 10 * np.log10(p + 1e-12)
        total = db(power[:, (f >= 20) & (f < 16000)].sum(1))
        top = np.percentile(total, 99)
        norm = lambda d: np.clip((d - (top - range_db)) / range_db, 0, 1)
        self.level = norm(total)
        self.low, self.mid, self.high = (norm(db(power[:, (f >= lo) & (f < hi)].sum(1))) for lo, hi in BANDS)
        voiced = np.clip(self.level * 3, 0, 1)  # the noise floor of a silence is flat too: weight by level
        # Noisiness = the opposite of peakiness: how far the spectrum stands above its local mean, power-weighted.
        # Tones and drones stand out (0.35 and up); noise does not (under 0.2), filtered or not.
        p = power[:, (f >= 40) & (f < 12000)] + 1e-12
        local = np.apply_along_axis(lambda r: np.convolve(r, np.ones(15) / 15, "same"), 1, p)
        peaky = (p / p.sum(1, keepdims=True) * np.log10(p / local)).sum(1)
        self.noise = np.clip((0.38 - peaky) / 0.22, 0, 1) * voiced
        centroid = (power * f).sum(1) / (power.sum(1) + 1e-12)
        self.bright = np.clip(np.log2(np.maximum(centroid, 40) / 40) / np.log2(150), 0, 1) * voiced
        flux = np.maximum(np.diff(np.log1p(power[:, f < 16000] * 1e3), axis=0, prepend=0), 0).sum(1)
        self.onset = np.clip(flux / (np.percentile(flux, 99.5) + 1e-9), 0, 1)
        quiet = self.level < 0.12
        run = np.convolve(quiet, np.ones(int(0.75 * fps)), "same") >= int(0.75 * fps) - 1
        self.silent = quiet & run
        self.change, self.section = self._sections()

    def follow(self, x, attack=0.1, release=0.5):
        return follow(np.asarray(x, float), self.fps, attack, release)

    def _sections(self, half=2.0, min_gap=4.0):
        """Novelty from the band balance, noise and brightness; a section starts at each strong peak or silence."""
        feats = np.stack([self.level, self.low, self.mid, self.high, self.noise, self.bright], 1)
        k = int(half * self.fps)
        c = np.cumsum(np.pad(feats, ((1, 0), (0, 0))), 0)
        mean = lambda a, b: (c[np.clip(b, 0, self.n)] - c[np.clip(a, 0, self.n)]) / np.maximum(np.clip(b, 0, self.n) - np.clip(a, 0, self.n), 1)[:, None]
        i = np.arange(self.n)
        change = np.linalg.norm(mean(i, i + k) - mean(i - k, i), axis=1)
        change = np.clip(change / (np.percentile(change, 98) + 1e-9), 0, 1)
        edges, last = [0], -10 ** 9
        for j in range(1, self.n - 1):
            starts_silence = self.silent[j] and not self.silent[j - 1] and j > self.fps  # not the opening silence
            ends_silence = self.silent[j - 1] and not self.silent[j]
            peak = change[j] > 0.6 and change[j] >= change[j - 1] and change[j] >= change[j + 1]
            if starts_silence or ends_silence or (peak and j - last >= min_gap * self.fps):
                edges.append(j)
                last = j
        section = np.zeros(self.n, int)
        for e in edges[1:]:
            section[e:] += 1
        return change, section
