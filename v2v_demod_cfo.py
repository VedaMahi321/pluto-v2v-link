"""Frequency-offset tolerant receiver for the bench V2V modem (05_CODE/ISAC_Dashboard/v2v_link.py).

Imports the existing modem unchanged. Up to three preamble candidates are found by differential
correlation (not affected by a constant offset); for each the offset is estimated and removed, timing is
refined, and the frame is accepted only if its CRC passes.

    python v2v_demod_cfo.py          # self-test with simulated offsets, no radio
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ISAC_Dashboard"))
import v2v_link as v  # noqa: E402

SPS, FS = v.SPS, v.SAMPLE_RATE
B = v.BARKER13.astype(np.float32)
REF = np.repeat(B, SPS).astype(np.complex64)
DREF = np.repeat(B[1:] * B[:-1], SPS).astype(np.complex64)


def _decode(mf, start):
    first = start + len(B) * SPS + SPS // 2
    sym = mf[first::SPS]
    if sym.size < 9:
        return None
    bits = (np.real(sym[1:] * np.conj(sym[:-1])) < 0).astype(np.uint8)
    return v.parse_frame(v._bits_to_bytes(bits))


def demodulate(rx, tries=3):
    if len(rx) < len(B) * SPS * 2:
        return None
    mf = np.convolve(rx, np.ones(SPS, dtype=np.complex64) / SPS, mode="same")
    d = mf[SPS:] * np.conj(mf[:-SPS])
    corr = np.correlate(d, DREF, mode="valid")
    mag = np.abs(corr)
    n = np.arange(len(mf))
    for _ in range(tries):
        s = int(np.argmax(mag))
        cfo = np.angle(corr[s]) * FS / (2 * np.pi * SPS)
        mf2 = mf * np.exp(-2j * np.pi * cfo * n / FS)
        lo, hi = max(0, s - SPS), min(len(mf2) - len(REF), s + SPS)
        if hi >= lo:
            q = [abs(np.vdot(REF, mf2[k:k + len(REF)])) for k in range(lo, hi + 1)]
            out = _decode(mf2, lo + int(np.argmax(q)))
            if out is not None:
                return out
        mag[max(0, s - 2 * SPS):s + 2 * SPS + 1] = 0
    return None


def selftest(trials=200, snr_db=15):
    rng = np.random.default_rng(1)
    payload = v.pack_detections([{"range_m": 12.3, "velocity_mps": -4.5, "angle_deg": 7.0}] * 8)
    base = v.modulate(v.build_frame(payload))
    x = np.concatenate([np.zeros(200), base, np.zeros(200)]).astype(np.complex64)
    n = np.arange(len(x))
    sigma = np.sqrt(10 ** (-snr_db / 10) / 2)
    print("frames lost out of %d (SNR %d dB per sample)" % (trials, snr_db))
    print(" CFO kHz   present receiver   offset-tolerant receiver")
    worst = 0
    for cfo in (0, 5, 10, 20, 50):
        lost_a = lost_b = 0
        for _ in range(trials):
            r = x * np.exp(1j * (2 * np.pi * cfo * 1e3 * n / FS + rng.uniform(0, 2 * np.pi)))
            r = (r + sigma * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
            lost_a += v.demodulate(r) != payload
            lost_b += demodulate(r) != payload
        worst = max(worst, lost_b)
        print(" %5d     %8d           %8d" % (cfo, lost_a, lost_b))
    print("PASS" if worst <= trials * 0.02 else "FAIL")


if __name__ == "__main__":
    selftest()
