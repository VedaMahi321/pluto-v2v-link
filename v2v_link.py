"""
V2V link over two ADALM-PLUTO SDRs.

Node A reads radar detections and transmits them. Node B receives and prints
them. That is the whole booth demo.

PHY: DBPSK, Barker-13 preamble, rectangular pulses.
  - Differential encoding means NO carrier phase recovery is needed. That
    single choice removes a Costas loop, a phase-error detector and a loop
    filter. It costs ~3 dB of sensitivity, which is irrelevant over 2 m of
    booth air.
  - No equaliser, no pilot tracking, no FEC. Retransmit instead: the payload
    is 6 bytes per detection at 10 Hz.

Run:
    python v2v_link.py --selftest            # no hardware, verifies the modem
    python v2v_link.py --tx                  # Node A (needs radar + Pluto)
    python v2v_link.py --rx                  # Node B (needs Pluto)
    python v2v_link.py --tx --fake           # Node A without a radar

ponytail: DBPSK + retransmit, no FEC. Add convolutional coding only if the
booth floor turns out noisy enough to matter -- measure first.
"""

import argparse
import struct
import sys
import time
import zlib

import numpy as np

# --- link parameters ---------------------------------------------------------
SAMPLE_RATE = 2_000_000       # Pluto sample rate (Hz)
SPS = 8                       # samples per symbol -> 250 kbaud
CENTER_FREQ = 2_400_000_000   # 2.4 GHz ISM. See note in main() before changing.
TX_GAIN = -20                 # dB attenuation; -20 is low power, booth range
RX_GAIN = 30                  # dB
BUFFER = 32768

BARKER13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.int8)
MAX_DETECTIONS = 16


# =============================================================================
# payload
# =============================================================================
def pack_detections(dets):
    """Detections -> bytes. 6 bytes each: range cm (u16), vel cm/s (i16),
    angle 0.01deg (i16). Truncated to MAX_DETECTIONS."""
    dets = list(dets)[:MAX_DETECTIONS]
    out = bytearray([len(dets)])
    for d in dets:
        r = int(round(float(d.get("range_m", 0.0)) * 100))
        v = int(round(float(d.get("velocity_mps", 0.0)) * 100))
        a = int(round(float(d.get("angle_deg", 0.0)) * 100))
        out += struct.pack("<Hhh",
                           max(0, min(65535, r)),
                           max(-32768, min(32767, v)),
                           max(-32768, min(32767, a)))
    return bytes(out)


def unpack_detections(payload):
    n = payload[0]
    if len(payload) < 1 + 6 * n:
        raise ValueError("payload truncated")
    dets = []
    for i in range(n):
        r, v, a = struct.unpack_from("<Hhh", payload, 1 + 6 * i)
        dets.append({"range_m": r / 100.0,
                     "velocity_mps": v / 100.0,
                     "angle_deg": a / 100.0})
    return dets


def build_frame(payload):
    """[len u16][payload][crc32]"""
    body = struct.pack("<H", len(payload)) + payload
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def parse_frame(bits_bytes):
    if len(bits_bytes) < 6:
        return None
    (n,) = struct.unpack_from("<H", bits_bytes, 0)
    if n > 4096 or len(bits_bytes) < 2 + n + 4:
        return None
    body = bits_bytes[:2 + n]
    (crc,) = struct.unpack_from("<I", bits_bytes, 2 + n)
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        return None
    return body[2:]


# =============================================================================
# modem
# =============================================================================
def _bytes_to_bits(b):
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def _bits_to_bytes(bits):
    n = (len(bits) // 8) * 8
    return np.packbits(bits[:n]).tobytes()


def modulate(frame_bytes):
    """DBPSK. Returns complex64 baseband."""
    bits = _bytes_to_bits(frame_bytes)
    # differential encode: symbol flips when bit is 1
    sym = np.empty(len(bits) + 1, dtype=np.float32)
    sym[0] = 1.0
    for i, b in enumerate(bits):
        sym[i + 1] = -sym[i] if b else sym[i]

    stream = np.concatenate([BARKER13.astype(np.float32), sym])
    baseband = np.repeat(stream, SPS).astype(np.complex64)
    return baseband


def demodulate(rx):
    """Find the preamble, differential-decode, return payload bytes or None."""
    if len(rx) < len(BARKER13) * SPS * 2:
        return None

    # matched filter to symbol rate, then correlate against the preamble
    mf = np.convolve(rx, np.ones(SPS, dtype=np.complex64) / SPS, mode="same")
    ref = np.repeat(BARKER13.astype(np.complex64), SPS)
    corr = np.abs(np.correlate(mf, ref, mode="valid"))
    if corr.size == 0:
        return None
    start = int(np.argmax(corr))
    if corr[start] < 0.25 * SPS * len(BARKER13) * np.mean(np.abs(mf) + 1e-12):
        return None  # no credible preamble

    # sample at symbol centres, just past the preamble
    first = start + len(BARKER13) * SPS + SPS // 2
    if first >= len(mf):
        return None
    sym = mf[first::SPS]
    if sym.size < 9:
        return None

    # differential decode: bit = 1 when consecutive symbols differ in sign.
    # Works regardless of absolute carrier phase -- that is the whole point.
    d = np.real(sym[1:] * np.conj(sym[:-1]))
    bits = (d < 0).astype(np.uint8)

    return parse_frame(_bits_to_bytes(bits))


# =============================================================================
# radio
# =============================================================================
def open_pluto(uri, tx):
    import adi  # pyadi-iio; only needed on hardware
    sdr = adi.Pluto(uri)
    sdr.sample_rate = SAMPLE_RATE
    if tx:
        sdr.tx_lo = CENTER_FREQ
        sdr.tx_hardwaregain_chan0 = TX_GAIN
        sdr.tx_cyclic_buffer = True
    else:
        sdr.rx_lo = CENTER_FREQ
        sdr.gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0 = RX_GAIN
        sdr.rx_buffer_size = BUFFER
    return sdr


def run_tx(uri, fake, period):
    if fake:
        get = _fake_detections
    else:
        from radar_engine import engine
        engine.start()
        time.sleep(2)
        get = lambda: engine.get_status()["detections"]

    sdr = open_pluto(uri, tx=True)
    print(f"Node A transmitting on {CENTER_FREQ/1e9:.3f} GHz. Ctrl-C to stop.")
    try:
        while True:
            dets = get()
            wave = modulate(build_frame(pack_detections(dets)))
            sdr.tx_destroy_buffer()
            sdr.tx(wave * (2 ** 12))          # scale to Pluto's DAC range
            print(f"  TX {len(dets):2d} detections", flush=True)
            time.sleep(period)
    except KeyboardInterrupt:
        sdr.tx_destroy_buffer()
        print("\nstopped")


def run_rx(uri):
    sdr = open_pluto(uri, tx=False)
    print(f"Node B listening on {CENTER_FREQ/1e9:.3f} GHz. Ctrl-C to stop.")
    good = bad = 0
    try:
        while True:
            payload = demodulate(np.asarray(sdr.rx(), dtype=np.complex64))
            if payload is None:
                bad += 1
                continue
            good += 1
            dets = unpack_detections(payload)
            print(f"[{good} ok / {bad} miss] {len(dets)} detections")
            for d in dets[:5]:
                # gate matches config.py ADAS_WARNING_RANGE_M / ADAS_CLOSING_MPS
                warn = "  <-- ADAS" if (d["range_m"] <= 15.0
                                        and d["velocity_mps"] <= -0.5) else ""
                print(f"    {d['range_m']:6.2f} m  {d['velocity_mps']:6.2f} m/s"
                      f"  {d['angle_deg']:6.1f} deg{warn}")
    except KeyboardInterrupt:
        print("\nstopped")


def _fake_detections():
    t = time.time()
    return [{"range_m": 12.0 + 6 * np.sin(t / 3),
             "velocity_mps": -3.4,
             "angle_deg": 5.4},
            {"range_m": 31.2, "velocity_mps": -0.6, "angle_deg": -22.0}]


# =============================================================================
# self-check -- runs the whole modem with no hardware
# =============================================================================
def selftest():
    dets = [{"range_m": 34.26, "velocity_mps": -0.62, "angle_deg": 5.4},
            {"range_m": 8.40,  "velocity_mps": -2.10, "angle_deg": 3.2},
            {"range_m": 37.12, "velocity_mps": -4.95, "angle_deg": -32.1}]

    # payload round-trip
    back = unpack_detections(pack_detections(dets))
    assert len(back) == 3
    for a, b in zip(dets, back):
        assert abs(a["range_m"] - b["range_m"]) < 0.01
        assert abs(a["velocity_mps"] - b["velocity_mps"]) < 0.01
        assert abs(a["angle_deg"] - b["angle_deg"]) < 0.01
    print("payload round-trip        OK")

    frame = build_frame(pack_detections(dets))
    tx = modulate(frame)

    rng = np.random.default_rng(0)
    for snr_db in (30, 20, 10, 6, 3, 0, -3):
        ok = 0
        for _ in range(20):
            # random phase rotation + delay + AWGN. The phase rotation is the
            # point: DBPSK must decode without knowing it.
            phase = np.exp(1j * rng.uniform(0, 2 * np.pi))
            pad = rng.integers(50, 400)
            sig = np.concatenate([np.zeros(pad, np.complex64), tx * phase,
                                  np.zeros(200, np.complex64)])
            n = 10 ** (-snr_db / 20) * (rng.standard_normal(len(sig))
                                        + 1j * rng.standard_normal(len(sig)))
            got = demodulate((sig + n).astype(np.complex64))
            ok += (got == pack_detections(dets))
        print(f"link @ {snr_db:2d} dB SNR       {ok}/20 frames recovered")
        if snr_db >= 20:
            assert ok == 20, f"modem failed at {snr_db} dB"

    # CRC must reject corruption
    bad = bytearray(frame)
    bad[4] ^= 0xFF
    assert parse_frame(bytes(bad)) is None
    print("CRC rejects corruption    OK")
    print("\nall checks passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--tx", action="store_true", help="Node A")
    g.add_argument("--rx", action="store_true", help="Node B")
    g.add_argument("--selftest", action="store_true", help="no hardware")
    p.add_argument("--fake", action="store_true", help="TX without a radar")
    p.add_argument("--uri", default="ip:192.168.2.1", help="Pluto URI")
    p.add_argument("--period", type=float, default=0.5, help="TX interval (s)")
    a = p.parse_args()

    if a.selftest:
        selftest()
    elif a.tx:
        run_tx(a.uri, a.fake, a.period)
    else:
        run_rx(a.uri)


if __name__ == "__main__":
    sys.exit(main())
