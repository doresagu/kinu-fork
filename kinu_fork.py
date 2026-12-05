# kinu_fork.py - AI-agent-oriented fork of the Kinu Tune analysis/edit/synthesis chain.
#
# Derived from kinu_cli5_fix.py (headless port of Kinu Tune's chain), which is
# itself derived from Kinu Tune (Keinoaza), a modified PitchNet (SessionLoops),
# a HachiTune derivative. Code license: AGPLv3 (see LICENSE / MODIFICATIONS).
# Model weights are NOT covered by AGPL: GAME and PC-NSF-HiFiGAN weights are
# CC BY-NC-SA 4.0 (OpenVPI), FCPE weights are MIT. See THIRD_PARTY_NOTICES.
#
# Fork changes vs kinu_cli lineage (modification notice, AGPL 5(a)):
#   1. F0 extraction replaced: RMVPE (PyTorch, runtime HF download, weights not
#      redistributable) -> FCPE ONNX, implemented after the original
#      FCPEPitchDetector.cpp in Kinu Tune's source tree. No torch, no network.
#   2. plan/apply split: `analyze` writes a notes JSON (the plan); `apply`
#      renders from a plan plus an optional edits JSON and emits a QC report
#      (output F0 re-measured with FCPE and compared against the target curve).
#   3. Models are read from a fork-local models/ directory (bundled), with the
#      user's Kinu Tune install as a development fallback.
#   4. Time-window effect modes (--effects): kerokero (hard tune: strength-1
#      semitone snap + vibrato flattening + instant note transitions inside
#      the window) and vibrato_add (LFO vibrato synthesis on straight notes:
#      per-note onset delay + depth ramp, slow rate/depth wobble). Window
#      edges are cosine-blended so boundaries never click. Effects operate
#      on the final target curve, so they compose with --correct/--edits.
#
# Pipeline: FCPE f0 -> GAME note segmentation -> smoothed base pitch (80ms
# cosine) -> per-note delta-pitch transforms (vibrato scale / pitch-drift
# scale / Gaussian boundary smoothing, same math as PitchToolOperations.cpp)
# -> PC-NSF-HiFiGAN resynthesis from the original mel + edited f0.
#
# Usage:
#   python kinu_fork.py analyze in.wav --plan plan.json [--fixseg segs.json]
#   python kinu_fork.py apply in.wav --plan plan.json --out out.wav
#                       [--edits edits.json] [--qc qc.json] [--identity]
#
# Exit codes: 0 = ok, 1 = QC fail / unmeasurable, 2 = usage or I/O error.
import argparse, json, math, os, sys, time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 44100
HOP = 512
FPS = SR / HOP  # 86.1328...

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print("[fork]", *a, flush=True)


def default_models_dir():
    local = os.path.join(SCRIPT_DIR, "models")
    if os.path.isdir(os.path.join(local, "GAME")):
        return local
    appdata = os.environ.get("APPDATA")
    if appdata:
        inst = os.path.join(appdata, "Keinoaza", "Kinu Tune", "models")
        if os.path.isdir(os.path.join(inst, "GAME")):
            return inst
    return local


# ---------------------------------------------------------------- audio
def load_audio_mono(path):
    """Load any wav as mono float64 at 44100 Hz (polyphase resample)."""
    y, sr = sf.read(path, dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float64)
    return y


# ---------------------------------------------------------------- FCPE f0
# Faithful re-implementation of Kinu Tune's FCPEPitchDetector.cpp:
#   16k resample -> mel (n_fft 1024, win 1024 symmetric Hann, hop 160,
#   128 mels HTK, Slaney norm, reflect pad, log clip 1e-5)
#   -> fcpe.onnx [B,T,128] -> latent [B,T,360]
#   -> local argmax decode (+-4 bins, cent table 32.7..1975.5 Hz, thr 0.05)
FCPE_SR = 16000
FCPE_N_FFT = 1024
FCPE_WIN = 1024
FCPE_HOP = 160
FCPE_N_MELS = 128
FCPE_FMIN = 0.0
FCPE_FMAX = 8000.0
FCPE_CLIP = 1e-5
FCPE_F0_MIN = 32.7
FCPE_F0_MAX = 1975.5
FCPE_OUT_DIMS = 360


def _hz2mel_htk(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel2hz_htk(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def fcpe_filterbank(models_dir):
    """Dense [128, 513] filterbank: bundled bin if present, else analytic."""
    path = os.path.join(models_dir, "mel_filterbank.bin")
    n_bins = FCPE_N_FFT // 2 + 1
    if os.path.isfile(path):
        data = np.fromfile(path, dtype=np.float32)
        if data.size == FCPE_N_MELS * n_bins:
            return data.reshape(FCPE_N_MELS, n_bins).astype(np.float64)
    mel_pts = np.linspace(_hz2mel_htk(FCPE_FMIN), _hz2mel_htk(FCPE_FMAX),
                          FCPE_N_MELS + 2)
    hz_pts = _mel2hz_htk(mel_pts)
    freqs = np.arange(n_bins) * FCPE_SR / FCPE_N_FFT
    W = np.zeros((FCPE_N_MELS, n_bins))
    for m in range(FCPE_N_MELS):
        flo, fcen, fhi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        enorm = 2.0 / (fhi - flo)
        rise = (freqs >= flo) & (freqs < fcen)
        fall = (freqs >= fcen) & (freqs <= fhi)
        W[m, rise] = enorm * (freqs[rise] - flo) / (fcen - flo)
        W[m, fall] = enorm * (fhi - freqs[fall]) / (fhi - fcen)
    return W


def _f0_to_cent(f0):
    return 1200.0 * math.log2(f0 / 10.0)


def fcpe_cent_table(models_dir):
    path = os.path.join(models_dir, "cent_table.bin")
    if os.path.isfile(path):
        data = np.fromfile(path, dtype=np.float32)
        if data.size == FCPE_OUT_DIMS:
            return data.astype(np.float64)
    cmin, cmax = _f0_to_cent(FCPE_F0_MIN), _f0_to_cent(FCPE_F0_MAX)
    return cmin + (cmax - cmin) * np.arange(FCPE_OUT_DIMS) / (FCPE_OUT_DIMS - 1)


def extract_f0_fcpe(audio44, sess, models_dir, threshold=0.05):
    """Return f0 at 100 fps (Hz, 0 = unvoiced) for a 44100 Hz mono signal."""
    g = math.gcd(SR, FCPE_SR)
    a16 = resample_poly(audio44, FCPE_SR // g, SR // g)
    pad_left = (FCPE_WIN - FCPE_HOP) // 2
    pad_right = max((FCPE_WIN - FCPE_HOP + 1) // 2,
                    FCPE_WIN - len(a16) - pad_left)
    padded = np.pad(a16, (pad_left, pad_right), mode="reflect")
    win = np.hanning(FCPE_WIN)  # symmetric Hann, as in the C++ code
    frames = np.lib.stride_tricks.sliding_window_view(
        padded, FCPE_WIN)[::FCPE_HOP]
    spec = np.fft.rfft(frames * win, axis=1)
    mag = np.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-9)
    W = fcpe_filterbank(models_dir)
    mel = np.log(np.maximum(mag @ W.T, FCPE_CLIP)).astype(np.float32)
    iname = sess.get_inputs()[0].name
    oname = sess.get_outputs()[0].name
    latent = sess.run([oname], {iname: mel.reshape(1, -1, FCPE_N_MELS)})[0][0]
    cent_table = fcpe_cent_table(models_dir)
    f0 = np.zeros(len(latent))
    for t in range(len(latent)):
        row = latent[t]
        idx = int(np.argmax(row))
        if row[idx] <= threshold:
            continue
        lo = max(0, idx - 4)
        hi = min(FCPE_OUT_DIMS - 1, idx + 4)
        w = row[lo:hi + 1].astype(np.float64)
        wsum = w.sum()
        if wsum > 1e-9:
            cent = float(np.dot(w, cent_table[lo:hi + 1]) / wsum)
            f0[t] = 10.0 * 2.0 ** (cent / 1200.0)
    return f0


def f0_100_to_grid(f0_100, total_frames):
    """Resample a 100 fps f0 track onto the hop-512 grid (median of voiced
    values within +-6 ms of each frame center). Same rule as kinu_cli."""
    T = total_frames
    f0 = np.zeros(T)
    t100 = (np.arange(len(f0_100)) + 0.5) * 0.01
    for i in range(T):
        tc = (i + 0.5) * HOP / SR
        lo = np.searchsorted(t100, tc - 0.006, side="left")
        hi = np.searchsorted(t100, tc + 0.006, side="right")
        sel = f0_100[lo:hi]
        v = sel[sel > 1.0]
        if len(v):
            f0[i] = np.median(v)
    return f0


# ---------------------------------------------------------------- GAME
class Game:
    def __init__(self, ort, providers, models_dir):
        gdir = os.path.join(models_dir, "GAME")
        cfg = json.load(open(os.path.join(gdir, "config.json")))
        self.timestep = float(cfg.get("timestep", 0.01))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = {}
        for name in ["encoder", "segmenter", "bd2dur", "estimator"]:
            self.s[name] = ort.InferenceSession(
                os.path.join(gdir, name + ".onnx"), so, providers=providers)
        self.seg_threshold = 0.2
        self.seg_radius = 2
        self.est_threshold = 0.2
        self.steps = 2

    def _run(self, sess, feeds):
        names = [o.name for o in sess.get_outputs()]
        out = sess.run(names, feeds)
        return dict(zip(names, out))

    def process_chunk(self, wave):
        L = len(wave)
        dur = np.array([L / SR], dtype=np.float32)
        enc = self._run(self.s["encoder"], {
            "waveform": wave.reshape(1, -1).astype(np.float32), "duration": dur})
        x_seg, x_est, maskT = enc["x_seg"], enc["x_est"], enc["maskT"]
        T = maskT.shape[1]
        prev = np.zeros((1, T), dtype=bool)
        known = np.zeros((1, T), dtype=bool)
        for step in range(self.steps):
            tval = np.array([step / self.steps], dtype=np.float32)
            out = self._run(self.s["segmenter"], {
                "x_seg": x_seg, "maskT": maskT, "known_boundaries": known,
                "prev_boundaries": prev,
                "threshold": np.array(self.seg_threshold, dtype=np.float32),
                "radius": np.array(self.seg_radius, dtype=np.int64),
                "t": tval, "language": np.array([0], dtype=np.int64)})
            prev = out["boundaries"]
        bd = self._run(self.s["bd2dur"], {
            "boundaries": prev, "maskT": maskT})
        durations = bd["durations"][0]
        maskN = bd["maskN"][0] if "maskN" in bd else np.ones(len(durations), bool)
        est = self._run(self.s["estimator"], {
            "x_est": x_est, "maskT": maskT, "boundaries": prev,
            "maskN": maskN.reshape(1, -1),
            "threshold": np.array(self.est_threshold, dtype=np.float32)})
        scores = est["scores"][0]
        presence = est["presence"][0] if "presence" in est else np.ones(len(scores), bool)
        final_mask = maskN  # this export's estimator has no maskN output
        notes = []
        t = 0.0
        for i in range(min(len(durations), len(scores))):
            if i < len(final_mask) and not final_mask[i]:
                break
            notes.append((t, t + float(durations[i]), float(scores[i]),
                          bool(presence[i]) if i < len(presence) else True))
            t += float(durations[i])
        return notes

    def detect(self, audio):
        # Split into <=48s chunks at low-energy points (encoder T limit 5000)
        n = len(audio)
        bounds = [0]
        pos = 0
        while n - pos > int(48 * SR):
            target = pos + int(44 * SR)
            lo = max(pos + int(20 * SR), target - int(6 * SR))
            hi = min(n, target + int(6 * SR))
            hop = 2205  # 50ms
            best, best_e = target, None
            for p in range(lo, hi - hop, hop):
                e = float(np.mean(audio[p:p + hop] ** 2))
                if best_e is None or e < best_e:
                    best, best_e = p, e
            bounds.append(best)
            pos = best
        bounds.append(n)
        notes = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            t0 = time.time()
            cn = self.process_chunk(audio[a:b].astype(np.float32))
            off = a / SR
            notes += [(s + off, e + off, m, v) for (s, e, m, v) in cn]
            log(f"GAME chunk {off:.1f}-{(b / SR):.1f}s: {len(cn)} notes "
                f"({time.time() - t0:.1f}s)")
        return notes


# ---------------------------------------------------------------- base pitch
def build_base(notes, total_frames, dur_sec):
    # Step function at 1ms, switch at midpoint between notes (ds-editor-lite style)
    total_ms = int(round(dur_sec * 1000)) + 82
    vals = np.empty(total_ms)
    ns = sorted(notes, key=lambda x: x[0])
    idx = 0
    for i in range(total_ms):
        t = i * 0.001
        while idx < len(ns) - 1 and t > 0.5 * (ns[idx][1] + ns[idx + 1][0]):
            idx += 1
        vals[i] = ns[idx][2]
    # Cosine kernel: 81 taps, cos(pi * t / 0.08), t in [-40ms, +40ms]
    tt = 0.001 * (np.arange(81) - 40)
    kern = np.cos(np.pi * tt / 0.08)
    kern /= kern.sum()
    sm = np.convolve(np.pad(vals, 40, mode="edge"), kern, mode="valid")
    # Sample at frame centers
    ms = np.arange(total_frames) * (HOP / SR) * 1000.0
    return np.interp(ms, np.arange(total_ms), sm).astype(np.float64)


# ---------------------------------------------------------------- edits
def scale_drift(d, factor):
    if len(d) < 2 or factor == 1.0:
        return d
    sigma = math.sqrt(math.log(2.0)) / (2 * math.pi * 2.0) * FPS
    radius = int(math.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(radius + 1) / sigma) ** 2)
    trend = np.empty(len(d))
    for i in range(len(d)):
        lo = max(0, i - radius)
        hi = min(len(d) - 1, i + radius)
        ww = w[np.abs(np.arange(lo, hi + 1) - i)]
        trend[i] = np.dot(ww, d[lo:hi + 1]) / ww.sum()
    return d + (factor - 1.0) * (trend - trend.mean())


def smooth_boundary(d, side, frames, target):
    if frames <= 0 or len(d) == 0:
        return d
    S = max(1, min(frames, len(d)))
    sigma = S / 2.0
    out = d.copy()
    if side == 0:
        for i in range(S):
            wgt = math.exp(-(i * i) / (2 * sigma * sigma))
            out[i] = target * wgt + d[i] * (1 - wgt)
    else:
        start = len(d) - S
        for i in range(S):
            dist = S - 1 - i
            wgt = math.exp(-(dist * dist) / (2 * sigma * sigma))
            out[start + i] = target * wgt + d[start + i] * (1 - wgt)
    return out


def apply_edits(notes_f, delta, vibrato, drift, smooth, overrides=None):
    overrides = overrides or {}
    out = delta.copy()
    slices = []
    for ni, (s, e, midi, voiced) in enumerate(notes_f):
        d = delta[s:e].copy()
        ov = overrides.get(ni, {})
        vib = ov.get("vibrato", vibrato)
        drf = ov.get("drift", drift)
        if voiced:
            if abs(vib - 1.0) > 0.001:
                d = d * vib
            d = scale_drift(d, drf)
        else:
            d = np.zeros_like(d)
        slices.append(d)
    # boundary smoothing with adjacent targets
    for i, (s, e, midi, voiced) in enumerate(notes_f):
        sm = overrides.get(i, {}).get("smooth", smooth)
        if not voiced or sm <= 0:
            continue
        d = slices[i]
        lt = slices[i - 1][-1] if i > 0 and len(slices[i - 1]) else 0.0
        rt = slices[i + 1][0] if i < len(notes_f) - 1 and len(slices[i + 1]) else 0.0
        d = smooth_boundary(d, 0, sm, float(lt))
        d = smooth_boundary(d, 1, sm, float(rt))
        slices[i] = d
    for (s, e, _, _), d in zip(notes_f, slices):
        out[s:e] = d
    return out


# ---------------------------------------------------------------- effects
def _edge_weight(n_frames, edge_frames):
    """Window blend weight: cosine ramp in/out over edge_frames, 1 inside."""
    w = np.ones(n_frames)
    e = int(min(edge_frames, n_frames // 2))
    if e > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
        w[:e] = r
        w[-e:] = r[::-1]
    return w


def apply_effects(midi_curve, voiced, notes_f, effects):
    """Apply time-window effect modes to the target midi curve.

    effects: list of dicts {t0, t1, mode, ...} (seconds). Returns
    (new_curve, report_rows). Only voiced frames are ever modified, and
    only inside the windows (plus their cosine edge ramps), so the curve
    outside the windows is bit-identical to the input curve.
    """
    out = midi_curve.copy()
    T = len(out)
    rows = []
    for fx in effects:
        mode = fx.get("mode")
        t0, t1 = float(fx["t0"]), float(fx["t1"])
        f0i = max(0, int(round(t0 * FPS)))
        f1i = min(T, int(round(t1 * FPS)))
        if f1i - f0i < 4:
            rows.append({**fx, "status": "skipped: window too short"})
            continue
        edge = int(round(float(fx.get("edge_ms", 40)) / 1000.0 * FPS))
        w = _edge_weight(f1i - f0i, edge)
        row = {**fx, "status": "applied"}
        if mode == "kerokero":
            tgt = out.copy()
            covered = np.zeros(T, dtype=bool)
            for (s, e, m, v) in notes_f:
                if not v:
                    continue
                lo, hi = max(s, f0i), min(e, f1i)
                if hi > lo:
                    tgt[lo:hi] = round(float(m))
                    covered[lo:hi] = True
            # Voiced frames not owned by any note: snap the curve itself.
            stray = voiced & ~covered
            tgt[stray] = np.round(tgt[stray])
            seg = slice(f0i, f1i)
            blend = (1.0 - w) * out[seg] + w * tgt[seg]
            out[seg] = np.where(voiced[seg], blend, out[seg])
            row["notes_in_window"] = int(sum(
                1 for (s, e, m, v) in notes_f
                if v and min(e, f1i) - max(s, f0i) > 0))
        elif mode == "vibrato_add":
            rate = float(fx.get("rate_hz", 5.5))
            depth = float(fx.get("depth_cents", 40.0))
            delay = int(round(float(fx.get("delay_ms", 200)) / 1000.0 * FPS))
            ramp = int(round(float(fx.get("ramp_ms", 250)) / 1000.0 * FPS))
            rng = np.random.default_rng(int(fx.get("seed", 1234)))
            lfo = np.zeros(T)
            applied, skipped = [], []
            for ni, (s, e, m, v) in enumerate(notes_f):
                if not v or min(e, f1i) - max(s, f0i) <= 0:
                    continue
                start = s + delay
                if e - start < ramp + int(0.10 * FPS):
                    skipped.append(ni)
                    continue
                ph_r = rng.uniform(0, 2 * np.pi)
                ph_d = rng.uniform(0, 2 * np.pi)
                phase = 0.0
                for f in range(start, e):
                    tt = f / FPS
                    r_t = rate * (1.0 + 0.035 * math.sin(
                        2 * math.pi * 0.31 * tt + ph_r))
                    phase += 2 * math.pi * r_t / FPS
                    d_env = min(1.0, (f - start) / max(1, ramp))
                    d_env = 0.5 - 0.5 * math.cos(math.pi * d_env)
                    d_t = depth * d_env * (1.0 + 0.12 * math.sin(
                        2 * math.pi * 0.23 * tt + ph_d))
                    lfo[f] = (d_t / 100.0) * math.sin(phase)
                applied.append(ni)
            seg = slice(f0i, f1i)
            add = w * lfo[seg]
            out[seg] = np.where(voiced[seg], out[seg] + add, out[seg])
            row["notes_applied"] = applied
            row["notes_skipped_short"] = skipped
        else:
            row["status"] = f"skipped: unknown mode {mode!r}"
        rows.append(row)
        log(f"effect {mode} {t0:.2f}-{t1:.2f}s: {row['status']}")
    return out, rows


def effects_qc(effects, rows, notes_f, f0_in, f0_out):
    """Measure the rendered output per effect window. Returns a list of
    per-window stat dicts (None fields when unmeasurable)."""
    def to_midi(f0):
        return np.where(f0 > 0,
                        69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)

    m_in, m_out = to_midi(f0_in), to_midi(f0_out)
    stats = []
    for fx, row in zip(effects, rows):
        st = {"mode": fx.get("mode"), "t0": fx["t0"], "t1": fx["t1"]}
        f0i = int(round(float(fx["t0"]) * FPS))
        f1i = int(round(float(fx["t1"]) * FPS))
        if fx.get("mode") == "kerokero":
            devs, rms_in, rms_out = [], [], []
            for (s, e, m, v) in notes_f:
                if not v:
                    continue
                lo = max(s, f0i) + int(0.06 * FPS)
                hi = min(e, f1i) - int(0.03 * FPS)
                if hi - lo < int(0.15 * FPS):
                    continue
                tgt = round(float(m))
                so = m_out[lo:hi]
                si = m_in[lo:hi]
                vo = so > 0
                vi = si > 0
                if vo.sum() >= 5:
                    devs.extend(np.abs(so[vo] - tgt).tolist())
                    rms_out.append(float(np.sqrt(
                        np.mean((so[vo] - tgt) ** 2))))
                if vi.sum() >= 5:
                    rms_in.append(float(np.sqrt(
                        np.mean((si[vi] - tgt) ** 2))))
            st["median_abs_dev_cents"] = (
                float(100 * np.median(devs)) if devs else None)
            st["resid_rms_in_cents"] = (
                float(100 * np.mean(rms_in)) if rms_in else None)
            st["resid_rms_out_cents"] = (
                float(100 * np.mean(rms_out)) if rms_out else None)
        elif fx.get("mode") == "vibrato_add":
            # Estimate on the longest applied note, steady-state part only.
            # The resid is detrended with a 0.3s moving average first:
            # without it, slow intonation drift inflates the depth estimate
            # several-fold. Input and output are both reported, because
            # adding vibrato on top of existing vibrato is a normal case.
            best = None
            for ni in row.get("notes_applied", []):
                s, e, m, v = notes_f[ni]
                if best is None or e - s > best[1] - best[0]:
                    best = (s, e, ni)
            st["depth_in_cents"] = None
            st["depth_out_cents"] = None
            st["rate_in_hz"] = None
            st["rate_out_hz"] = None
            if best is not None:
                s, e, ni = best
                delay = int(round(float(fx.get("delay_ms", 200))
                                  / 1000.0 * FPS))
                ramp = int(round(float(fx.get("ramp_ms", 250))
                                 / 1000.0 * FPS))
                a = s + delay + ramp
                b = min(e, f1i) - int(0.05 * FPS)
                kk = int(0.3 * FPS)
                ker = np.ones(kk) / kk
                for key_d, key_r, curve in (
                        ("depth_in_cents", "rate_in_hz", m_in),
                        ("depth_out_cents", "rate_out_hz", m_out)):
                    seg = curve[a:b]
                    seg = seg[seg > 0]
                    if len(seg) <= kk + int(0.2 * FPS):
                        continue
                    trend = np.convolve(seg, ker, mode="same")
                    resid = (seg - trend) * 100.0
                    resid = resid[kk // 2:-kk // 2]
                    depth = float(math.sqrt(2.0) * np.std(resid))
                    st[key_d] = depth
                    if depth >= 10.0:
                        spec = np.abs(np.fft.rfft(
                            resid * np.hanning(len(resid)), n=1 << 15))
                        freqs = np.fft.rfftfreq(1 << 15, d=1.0 / FPS)
                        band = (freqs >= 3.0) & (freqs <= 9.0)
                        st[key_r] = float(
                            freqs[band][np.argmax(spec[band])])
        stats.append(st)
    return stats


# ---------------------------------------------------------------- mel
def mel_spectrogram(audio):
    n_fft, n_mels, fmin, fmax = 2048, 128, 40.0, 16000.0
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # periodic Hann

    def hz2mel(hz):
        if hz < 1000.0:
            return hz / (200.0 / 3.0)
        return 15.0 + math.log(hz / 1000.0) / (math.log(6.4) / 27.0)

    def mel2hz(mel):
        if mel < 15.0:
            return mel * (200.0 / 3.0)
        return 1000.0 * math.exp((math.log(6.4) / 27.0) * (mel - 15.0))

    mel_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz_pts = np.array([mel2hz(m) for m in mel_pts])
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    W = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        flo, fcen, fhi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        enorm = 2.0 / (fhi - flo)
        rise = (freqs >= flo) & (freqs < fcen)
        fall = (freqs >= fcen) & (freqs <= fhi)
        W[m, rise] = enorm * (freqs[rise] - flo) / (fcen - flo)
        W[m, fall] = enorm * (fhi - freqs[fall]) / (fhi - fcen)
    padded = np.pad(audio, n_fft // 2, mode="symmetric")
    T = 1 + len(audio) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::HOP][:T]
    spec = np.abs(np.fft.rfft(frames * win, axis=1))  # [T, 1025]
    mel = np.log(np.maximum(spec @ W.T, 1e-10))
    return mel.T.copy()  # [128, T]


# ---------------------------------------------------------------- vocoder
def vocode(ort, providers, models_dir, mel, f0):
    sess = ort.InferenceSession(os.path.join(models_dir, "pc_nsf_hifigan.onnx"),
                                providers=providers)
    inames = [i.name for i in sess.get_inputs()]
    oname = sess.get_outputs()[0].name
    mel = np.clip(mel, -15.0, 5.0).astype(np.float32)
    f0 = np.where(f0 > 0, np.clip(f0, 20.0, 2000.0), 0.0).astype(np.float32)
    T = mel.shape[1]
    CH, OV = 1024, 16
    out = np.zeros(T * HOP, dtype=np.float64)
    wsum = np.zeros(T * HOP, dtype=np.float64)
    pos = 0
    while pos < T:
        end = min(T, pos + CH)
        feed = {inames[0]: mel[:, pos:end].reshape(1, 128, -1),
                inames[1]: f0[pos:end].reshape(1, -1)}
        y = sess.run([oname], feed)[0].reshape(-1).astype(np.float64)
        y = y[: (end - pos) * HOP]
        w = np.ones(len(y))
        if pos > 0:
            r = np.linspace(0, 1, OV * HOP)
            w[:OV * HOP] = r
        if end < T:
            r = np.linspace(1, 0, OV * HOP)
            w[-OV * HOP:] = r
        out[pos * HOP: pos * HOP + len(y)] += y * w
        wsum[pos * HOP: pos * HOP + len(y)] += w
        if end == T:
            break
        pos += CH - OV
    return (out / np.maximum(wsum, 1e-6)).astype(np.float32)


# ---------------------------------------------------------------- QC
def qc_compare(target_f0, measured_f0):
    """Compare a re-measured f0 track against the target curve (hop grid).
    Returns a dict of stats, or None when there is nothing measurable."""
    n = min(len(target_f0), len(measured_f0))
    t, m = target_f0[:n], measured_f0[:n]
    both = (t > 0) & (m > 0)
    if both.sum() < 10:
        return None
    cents = 1200.0 * np.log2(m[both] / t[both])
    ac = np.abs(cents)
    return {
        "frames_compared": int(both.sum()),
        "median_abs_cents": float(np.median(ac)),
        "p90_abs_cents": float(np.percentile(ac, 90)),
        "within_50c_ratio": float(np.mean(ac <= 50.0)),
        "octave_error_ratio": float(np.mean(ac > 550.0)),
        "voiced_agreement": float(
            np.mean((t > 0) == (m > 0))),
    }


QC_PASS = {"median_abs_cents": 25.0, "within_50c_ratio": 0.90,
           "octave_error_ratio": 0.02}


def qc_verdict(stats):
    if stats is None:
        return False
    return (stats["median_abs_cents"] <= QC_PASS["median_abs_cents"]
            and stats["within_50c_ratio"] >= QC_PASS["within_50c_ratio"]
            and stats["octave_error_ratio"] <= QC_PASS["octave_error_ratio"])


# ---------------------------------------------------------------- correction targets
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}
_KEY_NAMES = {"c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4,
              "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9,
              "a#": 10, "bb": 10, "b": 11}


def _key_root(key):
    if isinstance(key, (int, float)):
        return int(key) % 12
    return _KEY_NAMES[str(key).strip().lower()]


def _read_varlen(data, p):
    val = 0
    while True:
        b = data[p]
        p += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, p


def parse_smf_notes(path):
    """Minimal Standard MIDI File reader (read-only, for guide targets).
    Returns [(start_s, end_s, midi)] merged across tracks, tempo-mapped."""
    import struct
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    _fmt, ntrk, ppq = struct.unpack(">HHH", data[8:14])
    if ppq & 0x8000:
        raise ValueError("SMPTE time division not supported")
    pos = 14
    tempos = [(0, 500000)]
    raw = []
    for _ in range(ntrk):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError("bad track chunk")
        tlen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tend = pos + 8 + tlen
        p = pos + 8
        tick = 0
        running = None
        active = {}
        while p < tend:
            delta, p = _read_varlen(data, p)
            tick += delta
            b = data[p]
            if b & 0x80:
                status = b
                p += 1
                running = status
            else:
                status = running
            if status == 0xFF:
                mtype = data[p]
                p += 1
                ln, p = _read_varlen(data, p)
                if mtype == 0x51 and ln == 3:
                    tempos.append((tick, int.from_bytes(data[p:p + 3], "big")))
                p += ln
            elif status in (0xF0, 0xF7):
                ln, p = _read_varlen(data, p)
                p += ln
            else:
                hi = status & 0xF0
                n_data = 1 if hi in (0xC0, 0xD0) else 2
                d = data[p:p + n_data]
                p += n_data
                if hi == 0x90 and d[1] > 0:
                    active.setdefault((status & 0x0F, int(d[0])), []).append(tick)
                elif hi == 0x80 or (hi == 0x90 and d[1] == 0):
                    key = (status & 0x0F, int(d[0]))
                    if active.get(key):
                        t0 = active[key].pop(0)
                        raw.append((t0, tick, int(d[0])))
        pos = tend
    tempos.sort()

    def tick_to_sec(t):
        sec, last_tick, last_tempo = 0.0, 0, tempos[0][1]
        for tt, tempo in tempos:
            if tt >= t:
                break
            sec += (tt - last_tick) * last_tempo / 1e6 / ppq
            last_tick, last_tempo = tt, tempo
        sec += (t - last_tick) * last_tempo / 1e6 / ppq
        return sec

    return sorted((tick_to_sec(a), tick_to_sec(b), m) for (a, b, m) in raw)


def compute_targets(notes, spec, guide_notes=None, ref_midis=None):
    """Per-note correction targets. Returns a list aligned with `notes`:
    None for rests, else {target, dev_cents, applied_cents, status,
    ref_midi, ref_source}. Deviation is measured against the note's
    *sung center* (median of the measured f0 inside the note, passed in
    as ref_midis) when available, falling back to GAME's nominal base
    pitch. Shifting the base by (target - sung center) lands the rendered
    note center on the target, because the chain preserves each note's
    measured median almost exactly (identity diagnostic, 2026-11-26:
    median +0.1c). Notes deviating more than max_cents from their target
    are 'flagged' (reported, never auto-corrected) - the ptfix lesson."""
    mode = spec.get("mode", "chromatic")
    strength = float(spec.get("strength", 0.85))
    max_cents = float(spec.get("max_cents", 100))
    root = pcs = None
    if mode == "scale":
        root = _key_root(spec.get("key", "C"))
        pcs = SCALES[spec.get("scale", "major")]
    out = []
    for ni, (s, e, m, v) in enumerate(notes):
        if not v:
            out.append(None)
            continue
        ref = ref_midis[ni] if ref_midis else None
        ref_source = "measured_median" if ref is not None else "game_base"
        if ref is None:
            ref = m
        tgt = None
        if mode == "chromatic":
            tgt = float(round(m))
        elif mode == "scale":
            best = None
            for cand in range(int(math.floor(m)) - 2, int(math.ceil(m)) + 3):
                if (cand - root) % 12 in pcs:
                    if best is None or abs(cand - m) < abs(best - m):
                        best = cand
            tgt = float(best)
        elif mode == "guide":
            best_ovl, best_midi = 0.03, None
            for (gs, ge, gm) in (guide_notes or []):
                ovl = min(e, ge) - max(s, gs)
                if ovl > best_ovl:
                    best_ovl, best_midi = ovl, gm
            if best_midi is not None:
                tgt = float(best_midi)
        if tgt is None:
            out.append({"target": None, "dev_cents": None,
                        "applied_cents": 0.0, "status": "no_target",
                        "ref_midi": ref, "ref_source": ref_source})
            continue
        dev = (tgt - ref) * 100.0
        if abs(dev) > max_cents:
            out.append({"target": tgt, "dev_cents": dev,
                        "applied_cents": 0.0, "status": "flagged",
                        "ref_midi": ref, "ref_source": ref_source})
        else:
            out.append({"target": tgt, "dev_cents": dev,
                        "applied_cents": dev * strength,
                        "status": "corrected",
                        "ref_midi": ref, "ref_source": ref_source})
    return out


# ---------------------------------------------------------------- harmony
# Quality vocabulary shared with chord_est.py (same interval definitions).
CHORD_QUALITIES = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10],
                   "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
                   "sus4": [0, 5, 7], "dim": [0, 3, 6], "aug": [0, 4, 8],
                   "m7b5": [0, 3, 6, 10]}


def parse_chord_symbol(sym):
    """'Dsus4' -> (root_pc, 'sus4'); 'C' -> (0, '')."""
    s = sym.strip()
    if not s or s[0].upper() not in "ABCDEFG":
        raise ValueError(f"bad chord symbol: {sym!r}")
    root_name = s[0].lower()
    idx = 1
    if idx < len(s) and s[idx] in "#b":
        root_name += s[idx]
        idx += 1
    quality = s[idx:]
    if quality not in CHORD_QUALITIES:
        raise ValueError(f"unknown chord quality in {sym!r}")
    return _key_root(root_name), quality


def load_chart(spec):
    """Harmony spec -> bar list [{start,end,root,quality,chord}].
    Accepts a chord_est report JSON (spec['chord_chart']) or inline
    spec['bars'] entries with root/quality or a chord symbol."""
    off = float(spec.get("chart_offset_s", 0.0))
    raw = None
    if spec.get("chord_chart"):
        data = json.load(open(spec["chord_chart"], encoding="utf-8-sig"))
        raw = data["bars"]
    elif spec.get("bars"):
        raw = spec["bars"]
    if not raw:
        raise ValueError("harmony spec has no chord chart")
    bars = []
    for b in raw:
        if "root" in b and "quality" in b:
            root, quality = int(b["root"]), str(b["quality"])
            chord = b.get("chord") or f"{root}:{quality}"
        else:
            root, quality = parse_chord_symbol(b["chord"])
            chord = b["chord"]
        bars.append({"start": float(b["start"]) + off,
                     "end": float(b["end"]) + off,
                     "root": root, "quality": quality, "chord": chord})
    bars.sort(key=lambda x: x["start"])
    return bars


def chord_at(bars, t):
    for b in bars:
        if b["start"] <= t < b["end"]:
            return b
    if bars and t >= bars[-1]["end"]:
        return bars[-1]
    if bars and t < bars[0]["start"]:
        return bars[0]
    return None


def harmony_target(lead_midi, root, quality, line):
    """Nearest chord tone strictly above/below the lead's rounded pitch."""
    pcs = {(root + iv) % 12 for iv in CHORD_QUALITIES[quality]}
    L = int(round(lead_midi))
    cands = [x for x in range(L - 24, L + 25) if x % 12 in pcs]
    if line == "upper":
        above = [x for x in cands if x > L]
        return min(above) if above else None
    below = [x for x in cands if x < L]
    return max(below) if below else None


def _write_varlen(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def write_smf(notes, path, ppq=480, tempo=500000):
    """Minimal SMF format-0 writer. notes: [(start_s, end_s, midi)]."""
    import struct
    scale = ppq * 1e6 / tempo  # ticks per second
    events = []
    for (s, e, m) in notes:
        t0 = max(0, int(round(s * scale)))
        t1 = max(t0 + 1, int(round(e * scale)))
        events.append((t0, 0x90, int(m), 100))
        events.append((t1, 0x80, int(m), 0))
    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 0x80 else 1))
    track = bytearray()
    track += _write_varlen(0) + b"\xff\x51\x03" + tempo.to_bytes(3, "big")
    last = 0
    for (tick, status, note, vel) in events:
        track += _write_varlen(tick - last)
        track += bytes([status, note, vel])
        last = tick
    track += _write_varlen(0) + b"\xff\x2f\x00"
    with open(path, "wb") as fh:
        fh.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq))
        fh.write(b"MTrk" + struct.pack(">I", len(track)) + bytes(track))


def run_harmony(args, y, T, dur, f0, notes, ort, providers,
                models_dir, fcpe):
    """Render harmony lines from the lead's own segmentation: one harmony
    note per lead note (same start/end), pitch = nearest chord tone on the
    requested side. Timing and note count therefore match the lead by
    construction - the failure mode of free re-segmentation is designed
    out. Notes with no determinable target are muted and reported.

    Rendering is a direct per-note shift of the measured f0 curve
    (post_cents mechanism, production-proven in this chain), NOT a base
    replacement: base replacement under-delivers on large intervals
    (measured 2026-11-26: +4 st target realized ~+2.8 st through the
    smoothed base), while a direct shift of the measured curve by
    (target - sung center) lands on the target. Boundary steps are
    cosine-smoothed over ~5 frames."""
    spec = json.load(open(args.harmony, encoding="utf-8-sig"))
    bars = load_chart(spec)
    lines = spec.get("lines", ["upper", "lower"])
    mel = mel_spectrogram(y)
    stem = args.out[:-4] if args.out.lower().endswith(".wav") else args.out
    report = {"tool": "kinu_fork", "mode": "harmony",
              "input": os.path.basename(args.inp),
              "chart_bars": len(bars), "lines": {}}
    # Sung center per note (median measured f0 in the shrunk window).
    refs = []
    for (s, e, m, v) in notes:
        ref = None
        if v:
            shrink = 0.2 * (e - s)
            seg = f0[int(round((s + shrink) * FPS)):
                     int(round((e - shrink) * FPS))]
            seg = seg[seg > 0]
            if len(seg) >= 3:
                ref = float(69 + 12 * np.log2(np.median(seg) / 440.0))
        refs.append(ref)
    all_ok = True
    for line in lines:
        targets, chords_used = [], []
        shift_curve = np.zeros(T)
        for i, (s, e, m, v) in enumerate(notes):
            if not v:
                targets.append(None)
                chords_used.append(None)
                continue
            bar = chord_at(bars, s)
            tgt = None
            if bar is not None:
                tgt = harmony_target(m, bar["root"], bar["quality"], line)
            targets.append(tgt)
            chords_used.append(bar["chord"] if bar else None)
            if tgt is not None:
                ref = refs[i] if refs[i] is not None else m
                f_lo = int(round(s * FPS))
                f_hi = int(round(e * FPS))
                shift_curve[f_lo:f_hi] = float(tgt) - ref
        kern = np.hanning(5)
        kern /= kern.sum()
        shift_s = np.convolve(np.pad(shift_curve, 2, mode="edge"),
                              kern, mode="valid")
        f0_e = np.where(f0 > 0, f0 * 2 ** (shift_s / 12.0), 0.0)
        for i, (s, e, m, v) in enumerate(notes):
            if v and targets[i] is None:
                f0_e[int(round(s * FPS)):int(round(e * FPS))] = 0.0
        Tm = min(mel.shape[1], len(f0_e))
        out = vocode(ort, providers, models_dir, mel[:, :Tm], f0_e[:Tm])
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        scaled = False
        if peak > 0.98:
            out = out * (0.98 / peak)
            scaled = True
        out_path = f"{stem}_{line}.wav"
        sf.write(out_path, out[:len(y)], SR, subtype="PCM_16")
        log(f"harmony {line}: wrote {out_path}")
        midi_notes = [(s, e, int(t)) for (s, e, m, v), t
                      in zip(notes, targets) if v and t is not None]
        write_smf(midi_notes, f"{stem}_{line}.mid")
        # QC: re-measure the render; per-note residual vs target and
        # chord-tone rate of the measured centers.
        y_out = load_audio_mono(out_path)
        T_out = int(round(len(y_out) / HOP))
        f0_out = f0_100_to_grid(extract_f0_fcpe(y_out, fcpe, models_dir), T_out)
        stats = qc_compare(f0_e, f0_out)
        rows, resids, on_tone = [], [], 0
        n_voiced = n_rendered = 0
        for i, (s, e, m, v) in enumerate(notes):
            if not v:
                continue
            n_voiced += 1
            tgt = targets[i]
            resid = None
            if tgt is not None:
                n_rendered += 1
                shrink = 0.2 * (e - s)
                seg = f0_out[int(round((s + shrink) * FPS)):
                             int(round((e - shrink) * FPS))]
                seg = seg[seg > 0]
                if len(seg) >= 3:
                    med_hz = float(np.median(seg))
                    tgt_hz = 440.0 * 2 ** ((tgt - 69) / 12.0)
                    resid = float(1200.0 * np.log2(med_hz / tgt_hz))
                    resids.append(abs(resid))
                    med_midi = 69 + 12 * np.log2(med_hz / 440.0)
                    bar = chord_at(bars, s)
                    if bar is not None:
                        pcs = {(bar["root"] + iv) % 12
                               for iv in CHORD_QUALITIES[bar["quality"]]}
                        if int(round(med_midi)) % 12 in pcs:
                            on_tone += 1
            rows.append({"index": i, "start": float(s), "end": float(e),
                         "lead_midi": float(m), "chord": chords_used[i],
                         "target": tgt,
                         "interval_semitones": (float(tgt - m)
                                                if tgt is not None else None),
                         "ref_midi": refs[i],
                         "shift_semitones": (
                             float(tgt - (refs[i] if refs[i] is not None
                                          else m))
                             if tgt is not None else None),
                         "residual_cents": resid})
        line_report = {
            "output": os.path.basename(out_path),
            "midi": os.path.basename(f"{stem}_{line}.mid"),
            "peak_scaled": scaled,
            "qc": stats, "qc_pass": qc_verdict(stats),
            "notes_total_voiced": n_voiced,
            "notes_rendered": n_rendered,
            "coverage": (n_rendered / n_voiced) if n_voiced else None,
            "chord_tone_rate_measured": (on_tone / len(resids)) if resids else None,
            "median_abs_residual_cents": (float(np.median(resids))
                                          if resids else None),
            "notes": rows,
        }
        report["lines"][line] = line_report
        log(f"harmony {line}: coverage {n_rendered}/{n_voiced}, "
            f"chord-tone rate "
            f"{line_report['chord_tone_rate_measured']}, "
            f"median |residual| "
            f"{line_report['median_abs_residual_cents']}c, "
            f"curve QC {'PASS' if line_report['qc_pass'] else 'FAIL'}")
        if not line_report["qc_pass"] or n_rendered == 0:
            all_ok = False
    if args.qc:
        with open(args.qc, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
    return 0 if all_ok else 1


# ---------------------------------------------------------------- commands
def ort_providers(ort):
    avail = ort.get_available_providers()
    return [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if p in avail]


def cmd_analyze(args):
    import onnxruntime as ort
    providers = ort_providers(ort)
    models_dir = args.models or default_models_dir()
    y = load_audio_mono(args.inp)
    dur = len(y) / SR
    T = int(round(len(y) / HOP))
    fcpe = ort.InferenceSession(os.path.join(models_dir, "fcpe.onnx"),
                                providers=providers)
    f0_100 = extract_f0_fcpe(y, fcpe, models_dir)
    f0 = f0_100_to_grid(f0_100, T)
    log(f"audio {dur:.1f}s, FCPE voiced {100 * np.mean(f0 > 0):.0f}%")
    if args.lead_midi:
        off = float(args.lead_midi_offset)
        notes = [[a - off, b - off, float(m), True]
                 for (a, b, m) in parse_smf_notes(args.lead_midi)
                 if b - off > 0 and a - off < dur]
        log(f"lead MIDI: {len(notes)} notes, offset {off:.1f}s")
    else:
        game = Game(ort, providers, models_dir)
        notes = [list(n) for n in game.detect(y.astype(np.float32))]
    if args.fixseg:
        fixsegs = json.load(open(args.fixseg, encoding="utf-8-sig"))
        for fs in fixsegs:
            notes = [n for n in notes if n[1] <= fs["start"] or n[0] >= fs["end"]]
            notes.append([fs["start"], fs["end"], fs["midi"], True])
        notes.sort(key=lambda n: n[0])
        log(f"fixseg: {len(fixsegs)} forced voiced segments")
    voiced = sum(1 for n in notes if n[3])
    plan = {
        "version": 1,
        "tool": "kinu_fork",
        "source": os.path.basename(args.inp),
        "sr": SR, "hop": HOP,
        "duration_s": dur,
        "f0_voiced_ratio": float(np.mean(f0 > 0)),
        "notes": [{"start": float(s), "end": float(e), "midi": float(m),
                   "voiced": bool(v)} for (s, e, m, v) in notes],
    }
    with open(args.plan, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    log(f"plan: {len(notes)} notes (voiced {voiced}) -> {args.plan}")
    if voiced == 0:
        log("QC: no voiced notes - unmeasurable")
        return 1
    return 0


def cmd_apply(args):
    import onnxruntime as ort
    providers = ort_providers(ort)
    models_dir = args.models or default_models_dir()
    if args.identity:
        args.vibrato, args.drift, args.smooth = 1.0, 1.0, 0
    y = load_audio_mono(args.inp)
    dur = len(y) / SR
    T = int(round(len(y) / HOP))
    log(f"audio {dur:.1f}s, frames {T}")

    plan = json.load(open(args.plan, encoding="utf-8-sig"))
    notes = [[n["start"], n["end"], n["midi"], n["voiced"]]
             for n in plan["notes"]]
    # Pristine copy: delta is anchored to the ORIGINAL base pitch. If delta
    # were computed against the corrected base, base shifts would cancel
    # out exactly (the kinu_cli pitch_cents trap) and correction would be
    # a no-op while every curve-based QC still passed.
    orig_notes = [list(n) for n in notes]

    fcpe = ort.InferenceSession(os.path.join(models_dir, "fcpe.onnx"),
                                providers=providers)
    f0 = f0_100_to_grid(extract_f0_fcpe(y, fcpe, models_dir), T)
    log(f"FCPE voiced {100 * np.mean(f0 > 0):.0f}%")

    fx_spec = None
    if args.effects:
        fx_spec = json.load(open(args.effects, encoding="utf-8-sig"))
        if isinstance(fx_spec, dict):
            fx_spec = fx_spec.get("effects", [])
        log(f"effects: {len(fx_spec)} window(s)")

    corr_info = None
    corr_spec = None
    if args.correct:
        corr_spec = json.load(open(args.correct, encoding="utf-8-sig"))
        guide_notes = None
        if corr_spec.get("mode") == "guide":
            off = float(corr_spec.get("guide_offset_s", 0.0))
            guide_notes = [(a - off, b - off, m) for (a, b, m)
                           in parse_smf_notes(corr_spec["guide_midi"])]
            log(f"guide MIDI: {len(guide_notes)} notes, offset {off:.1f}s")
        # Sung center per note: median of the measured f0 in the shrunk
        # note window (>=3 voiced frames), else None -> GAME base fallback.
        ref_midis = []
        for (s, e, m, v) in notes:
            ref = None
            if v:
                shrink = 0.2 * (e - s)
                seg = f0[int(round((s + shrink) * FPS)):
                         int(round((e - shrink) * FPS))]
                seg = seg[seg > 0]
                if len(seg) >= 3:
                    ref = float(69 + 12 * np.log2(np.median(seg) / 440.0))
            ref_midis.append(ref)
        corr_info = compute_targets(notes, corr_spec, guide_notes, ref_midis)
        n_shift = n_flag = 0
        for i, ci in enumerate(corr_info):
            if ci is None:
                continue
            if ci["status"] == "flagged":
                n_flag += 1
                log(f"correct note {i} ({notes[i][0]:.2f}-{notes[i][1]:.2f}): "
                    f"dev {ci['dev_cents']:+.0f}c over limit - FLAGGED, "
                    f"not corrected")
            elif ci["status"] == "corrected":
                if abs(ci["applied_cents"]) >= 1.0:
                    n_shift += 1
                notes[i][2] += ci["applied_cents"] / 100.0
        log(f"correction: mode {corr_spec.get('mode')} "
            f"strength {corr_spec.get('strength', 0.85)}: "
            f"{n_shift} notes shifted, {n_flag} flagged")

    overrides = {}
    extensions = []
    post_edits = []
    if args.edits:
        adj = json.load(open(args.edits, encoding="utf-8-sig"))
        adjusted_pitch = set()
        for a in adj:
            t0, t1 = a["t0"], a["t1"]
            if "post_cents" in a:
                post_edits.append((t0, t1, a["post_cents"]))
                log(f"adj post {t0:.2f}-{t1:.2f}: {a['post_cents']:+.0f}c")
                continue
            mode = a.get("mode", "main")
            cands = []
            for i, (s, e, m, v) in enumerate(notes):
                if not v:
                    continue
                ovl = min(e, t1) - max(s, t0)
                if ovl > 0.03:
                    cands.append((ovl, i))
            if not cands:
                log(f"adj {t0:.2f}-{t1:.2f}: NO NOTE FOUND")
                continue
            cands.sort(reverse=True)
            sel = [cands[0][1]] if mode == "main" else [i for _, i in cands]
            for i in sel:
                if "pitch_cents" in a:
                    if i in adjusted_pitch:
                        log(f"adj note {i}: already pitch-adjusted, skip")
                        continue
                    # No pre-compensation: with delta anchored to the
                    # original base (see orig_notes), a base shift survives
                    # into the render. The kinu_cli lineage's /0.88 factor
                    # compensated a delta-cancellation that this fork fixes
                    # structurally, so it is dropped.
                    applied = a["pitch_cents"]
                    notes[i][2] += applied / 100.0
                    adjusted_pitch.add(i)
                    log(f"adj note {i} ({notes[i][0]:.2f}-{notes[i][1]:.2f}): "
                        f"pitch want {a['pitch_cents']:+.0f}c applied {applied:+.0f}c")
                ov = {k: a[k] for k in ("vibrato", "drift", "smooth") if k in a}
                if ov:
                    overrides[i] = ov
                if a.get("extend_ms") and i == sel[0]:
                    old_end = notes[i][1]
                    new_end = old_end + a["extend_ms"] / 1000.0
                    if i + 1 < len(notes) and not notes[i + 1][3]:
                        new_end = min(new_end, notes[i + 1][1])
                        notes[i + 1][0] = new_end
                    notes[i][1] = new_end
                    extensions.append((i, int(round(old_end * FPS)),
                                       int(round(new_end * FPS))))
                    log(f"adj note {i}: extend to {new_end:.2f}s")
    notes = [tuple(n) for n in notes]
    notes_f = [(int(round(s * FPS)), int(round(e * FPS)), m, v)
               for (s, e, m, v) in notes]
    log(f"notes: {len(notes_f)} (voiced {sum(v for *_, v in notes_f)})")

    for (ni, of, nf) in extensions:
        hz = 440.0 * 2 ** ((notes[ni][2] - 69) / 12.0)
        f0[of:nf] = hz
    base = build_base(notes, T, dur)
    base_orig = build_base(orig_notes, T, dur)
    f0midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    delta = np.where(f0 > 0, f0midi - base_orig, 0.0)
    delta_e = apply_edits(notes_f, delta, args.vibrato, args.drift,
                          args.smooth, overrides)
    midi_e = base + delta_e
    fx_rows = None
    fx_outside_max = None
    if fx_spec:
        midi_pre = midi_e.copy()
        midi_e, fx_rows = apply_effects(midi_e, f0 > 0, notes_f, fx_spec)
        inside = np.zeros(T, dtype=bool)
        for fx in fx_spec:
            inside[max(0, int(round(float(fx["t0"]) * FPS))):
                   min(T, int(round(float(fx["t1"]) * FPS)))] = True
        fx_outside_max = float(np.max(np.abs(
            midi_e[~inside] - midi_pre[~inside]))) if (~inside).any() else 0.0
        log(f"effects: curve change outside windows "
            f"max {fx_outside_max:.4f} st (must be 0)")
    f0_e = np.where(f0 > 0, 440.0 * 2 ** ((midi_e - 69) / 12.0), 0.0)
    for (pt0, pt1, pc) in post_edits:
        pf0, pf1 = int(round(pt0 * FPS)), int(round(pt1 * FPS))
        ramp = max(1, int(round(0.025 * FPS)))
        for f in range(max(0, pf0 - ramp), min(len(f0_e), pf1 + ramp)):
            if f0_e[f] <= 0:
                continue
            if f < pf0:
                w = 0.5 - 0.5 * math.cos(math.pi * (f - (pf0 - ramp)) / ramp)
            elif f > pf1:
                w = 0.5 - 0.5 * math.cos(math.pi * ((pf1 + ramp) - f) / ramp)
            else:
                w = 1.0
            f0_e[f] *= 2 ** ((pc / 100.0) * w / 12.0)
    vox = f0 > 0
    if vox.any():
        log(f"|delta| mean {np.mean(np.abs(delta[vox])):.3f} st -> "
            f"{np.mean(np.abs(delta_e[vox])):.3f} st")

    if args.harmony:
        return run_harmony(args, y, T, dur, f0, notes, ort,
                           providers, models_dir, fcpe)

    mel = mel_spectrogram(y)
    for (ni, of, nf) in extensions:
        if 0 < of <= mel.shape[1]:
            mel[:, of:nf] = mel[:, of - 1:of]
    Tm = min(mel.shape[1], len(f0_e))
    t0 = time.time()
    out = vocode(ort, providers, models_dir, mel[:, :Tm], f0_e[:Tm])
    log(f"vocoder done ({time.time() - t0:.1f}s), peak {np.max(np.abs(out)):.3f}")
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    scaled = False
    if peak > 0.98:
        out = out * (0.98 / peak)
        scaled = True
        log(f"peak guard: scaled by {0.98 / peak:.3f}")
    sf.write(args.out, out[:len(y)], SR, subtype="PCM_16")
    log("wrote", args.out)

    # QC: re-measure the rendered output and compare with the target curve.
    y_out = load_audio_mono(args.out)
    T_out = int(round(len(y_out) / HOP))
    f0_out = f0_100_to_grid(extract_f0_fcpe(y_out, fcpe, models_dir), T_out)
    stats = qc_compare(f0_e, f0_out)
    ok = qc_verdict(stats)
    corr_report = None
    if corr_info is not None:
        rows = []
        devs, resids = [], []
        for i, ci in enumerate(corr_info):
            if ci is None:
                continue
            s, e = float(notes[i][0]), float(notes[i][1])
            resid = None
            if ci["status"] == "corrected" and ci["target"] is not None:
                shrink = 0.2 * (e - s)
                f_lo = int(round((s + shrink) * FPS))
                f_hi = int(round((e - shrink) * FPS))
                seg = f0_out[f_lo:f_hi]
                seg = seg[seg > 0]
                if len(seg) >= 3:
                    tgt_hz = 440.0 * 2 ** ((ci["target"] - 69) / 12.0)
                    resid = float(1200.0 * np.log2(np.median(seg) / tgt_hz))
                    resids.append(abs(resid))
                devs.append(abs(ci["dev_cents"]))
            rows.append({"index": i, "start": s, "end": e,
                         "target": ci["target"], "dev_cents": ci["dev_cents"],
                         "applied_cents": ci["applied_cents"],
                         "status": ci["status"], "residual_cents": resid,
                         "ref_midi": ci.get("ref_midi"),
                         "ref_source": ci.get("ref_source")})
        corr_report = {
            "spec": corr_spec,
            "notes": rows,
            "mean_abs_dev_before_cents": float(np.mean(devs)) if devs else None,
            "median_abs_dev_before_cents": float(np.median(devs)) if devs else None,
            "median_abs_residual_cents": float(np.median(resids)) if resids else None,
        }
        if resids:
            log(f"correction QC: mean |dev| before "
                f"{corr_report['mean_abs_dev_before_cents']:.1f}c -> "
                f"median |residual| after "
                f"{corr_report['median_abs_residual_cents']:.1f}c")
    fx_qc = None
    if fx_spec:
        fx_qc = effects_qc(fx_spec, fx_rows, notes_f, f0, f0_out)
        for st in fx_qc:
            if st["mode"] == "kerokero":
                log(f"fx QC kerokero {st['t0']:.2f}-{st['t1']:.2f}: "
                    f"median |dev| {st['median_abs_dev_cents']}c, "
                    f"resid RMS in {st['resid_rms_in_cents']}c -> "
                    f"out {st['resid_rms_out_cents']}c")
            elif st["mode"] == "vibrato_add":
                log(f"fx QC vibrato {st['t0']:.2f}-{st['t1']:.2f}: "
                    f"depth in {st['depth_in_cents']}c -> "
                    f"out {st['depth_out_cents']}c, "
                    f"rate in {st['rate_in_hz']} -> "
                    f"out {st['rate_out_hz']} Hz")
    report = {
        "tool": "kinu_fork", "mode": "apply",
        "input": os.path.basename(args.inp),
        "output": os.path.basename(args.out),
        "identity": bool(args.identity),
        "peak_scaled": scaled,
        "qc": stats,
        "qc_pass": ok,
        "correction": corr_report,
        "effects": fx_rows,
        "effects_qc": fx_qc,
        "effects_outside_curve_max_st": fx_outside_max,
    }
    if args.qc:
        with open(args.qc, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
    if stats is None:
        log("QC: unmeasurable (too few jointly voiced frames)")
    else:
        log(f"QC: median |dev| {stats['median_abs_cents']:.1f}c, "
            f"within50 {stats['within_50c_ratio'] * 100:.1f}%, "
            f"octave {stats['octave_error_ratio'] * 100:.2f}% -> "
            f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(prog="kinu_fork")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze")
    pa.add_argument("inp")
    pa.add_argument("--plan", required=True)
    pa.add_argument("--fixseg", default=None,
                    help="JSON: [{start,end,midi}] forced voiced segments")
    pa.add_argument("--lead-midi", default=None,
                    help="build the plan from this MIDI instead of GAME")
    pa.add_argument("--lead-midi-offset", type=float, default=0.0,
                    help="seconds to subtract from MIDI times (excerpt offset)")
    pa.add_argument("--models", default=None)

    pp = sub.add_parser("apply")
    pp.add_argument("inp")
    pp.add_argument("--plan", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--edits", default=None,
                    help="JSON: [{t0,t1,mode,pitch_cents,post_cents,"
                         "vibrato,drift,smooth,extend_ms}]")
    pp.add_argument("--correct", default=None,
                    help="JSON: {mode: chromatic|scale|guide, strength,"
                         " key, scale, guide_midi, guide_offset_s, max_cents}")
    pp.add_argument("--harmony", default=None,
                    help="JSON: {chord_chart: chord_est report path, or bars:"
                         " [...], lines: [upper, lower], chart_offset_s}")
    pp.add_argument("--effects", default=None,
                    help="JSON: [{t0,t1,mode: kerokero|vibrato_add,"
                         "rate_hz,depth_cents,delay_ms,ramp_ms,edge_ms,seed}]")
    pp.add_argument("--qc", default=None, help="write QC report JSON here")
    pp.add_argument("--vibrato", type=float, default=1.0)
    pp.add_argument("--drift", type=float, default=1.0)
    pp.add_argument("--smooth", type=int, default=0)
    pp.add_argument("--identity", action="store_true")
    pp.add_argument("--models", default=None)

    args = ap.parse_args()
    if args.cmd == "analyze":
        return cmd_analyze(args)
    return cmd_apply(args)


if __name__ == "__main__":
    sys.exit(main())
