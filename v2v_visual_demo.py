"""
Live view for the V2V link in v2v_link.py.

Shows the transmitted waveform, the received spectrum and the decoded
packets, so the link can be watched while it runs.

Run (two terminals, or two machines):
    python v2v_visual_demo.py --tx --fake          # Node A, no radar needed
    python v2v_visual_demo.py --tx                 # Node A, real radar
    python v2v_visual_demo.py --rx                 # Node B, the live dashboard

Node B (--rx) is the one to put on the booth screen -- it's the dashboard.
Node A (--tx) can stay in a terminal, or run --tx --visual for a small
transmit-side panel too (see below).

REQUIRES: matplotlib (pip install matplotlib), pyadi-iio (already needed by
v2v_link.py), and two Plutos wired per PLUTO_DUAL_SETUP.md (read that first
if this is the first time both Plutos are on one host -- they ship with the
IDENTICAL default IP and will collide until one is reconfigured).

ponytail: reuses v2v_link's modem/radio code as-is, adds only the plotting
loop. No new protocol, no new dependency beyond matplotlib.
"""

import argparse
import sys
import threading
import time
from collections import deque

import numpy as np

import v2v_link as vl  # the verified modem -- do not reimplement it here


# =============================================================================
# RX dashboard -- the one that goes on the booth screen
# =============================================================================
def run_rx_visual(uri):
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    sdr = vl.open_pluto(uri, tx=False)

    state = {
        "good": 0, "bad": 0, "last_dets": [], "last_ok": False,
        "last_payload_len": 0, "history": deque(maxlen=40),
        "sample": None, "error": None, "closed": False,
    }
    lock = threading.Lock()
    stop = threading.Event()

    fig = plt.figure(figsize=(14, 8), facecolor="#0b1220")
    fig.suptitle("NITK 6G ISAC — V2V LINK — NODE B (RX)  ·  2.400 GHz ISM  ·  DBPSK",
                 color="#e6edf7", fontsize=14, fontweight="bold")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.1, 1.4], hspace=0.55, wspace=0.25)

    ax_wave = fig.add_subplot(gs[0, :])
    ax_spec = fig.add_subplot(gs[1, :])
    ax_stat = fig.add_subplot(gs[2, 0])
    ax_tbl = fig.add_subplot(gs[2, 1])

    for ax in (ax_wave, ax_spec, ax_stat, ax_tbl):
        ax.set_facecolor("#0b1220")
        for spine in ax.spines.values():
            spine.set_color("#2a3a55")
        ax.tick_params(colors="#7f94b8", labelsize=8)

    ax_wave.set_title("RAW BASEBAND (I, real part) — last buffer", color="#9fb4d8", fontsize=10, loc="left")
    ax_spec.set_title("LIVE SPECTRUM", color="#9fb4d8", fontsize=10, loc="left")
    ax_stat.axis("off")
    ax_tbl.axis("off")

    (wave_line,) = ax_wave.plot([], [], color="#00c6b4", linewidth=0.6)
    ax_wave.set_xlim(0, 4000)
    ax_wave.set_ylim(-1.05, 1.05)

    (spec_line,) = ax_spec.plot([], [], color="#4d9cff", linewidth=0.9)
    freqs = np.fft.fftshift(np.fft.fftfreq(vl.BUFFER, d=1 / vl.SAMPLE_RATE)) / 1e3
    ax_spec.set_xlim(freqs[0], freqs[-1])
    ax_spec.set_ylim(-80, 20)
    ax_spec.set_xlabel("kHz from 2.400 GHz", color="#7f94b8", fontsize=8)
    ax_spec.set_ylabel("dB", color="#7f94b8", fontsize=8)

    status_text = ax_stat.text(0.02, 0.95, "", va="top", ha="left",
                                color="#e6edf7", fontsize=12, family="monospace",
                                transform=ax_stat.transAxes)
    table_text = ax_tbl.text(0.02, 0.95, "", va="top", ha="left",
                              color="#e6edf7", fontsize=11, family="monospace",
                              transform=ax_tbl.transAxes)

    def receive_loop():
        while not stop.is_set():
            try:
                rx = np.asarray(sdr.rx(), dtype=np.complex64)
                payload = vl.demodulate(rx)
                with lock:
                    state["sample"] = rx
                    state["error"] = None
                    if payload is None:
                        state["bad"] += 1
                        state["last_ok"] = False
                        state["history"].append(0)
                    else:
                        state["good"] += 1
                        state["last_dets"] = vl.unpack_detections(payload)
                        state["last_payload_len"] = len(payload)
                        state["last_ok"] = True
                        state["history"].append(1)
            except Exception as exc:
                with lock:
                    state["error"] = f"{type(exc).__name__}: {exc}"
                    state["bad"] += 1
                    state["last_ok"] = False
                    state["history"].append(0)
                stop.wait(0.25)

    def close():
        if stop.is_set():
            return
        stop.set()
        with lock:
            state["closed"] = True
        destroy = getattr(sdr, "rx_destroy_buffer", None)
        if callable(destroy):
            destroy()

    worker = threading.Thread(target=receive_loop, name="v2v-rx", daemon=True)
    worker.start()
    fig.canvas.mpl_connect("close_event", lambda _event: close())

    def update(_frame):
        nonlocal freqs
        with lock:
            rx = None if state["sample"] is None else state["sample"].copy()
            error = state["error"]
            good = state["good"]
            bad = state["bad"]
            last_ok = state["last_ok"]
            payload_len = state["last_payload_len"]
            history = list(state["history"])
            dets = list(state["last_dets"])

        if rx is None:
            status_text.set_text("LINK STATUS\n" + "-" * 28 +
                                 "\nwaiting for RX samples...")
            return wave_line, spec_line

        n = min(4000, len(rx))
        wave_line.set_data(np.arange(n), np.real(rx[:n]))

        spec = np.fft.fftshift(np.fft.fft(rx * np.hanning(len(rx))))
        mag_db = 20 * np.log10(np.abs(spec) + 1e-9)
        mag_db -= mag_db.max()  # normalise to 0 dB peak, easier to read live
        freqs = np.fft.fftshift(np.fft.fftfreq(len(rx), d=1 / vl.SAMPLE_RATE)) / 1e3
        spec_line.set_data(freqs, mag_db)
        ax_spec.set_xlim(freqs[0], freqs[-1])

        total = good + bad
        rate = 100.0 * good / total if total else 0.0
        bar = "".join("#" if v else "." for v in history)
        last_status = error or ("CRC OK" if last_ok else "no preamble / bad CRC")
        status = (
            f"LINK STATUS\n"
            f"{'-'*28}\n"
            f"frames decoded   {good:5d}\n"
            f"frames missed    {bad:5d}\n"
            f"decode rate      {rate:5.1f}%\n"
            f"last frame       {last_status}\n"
            f"payload bytes    {payload_len}\n\n"
            f"recent: [{bar}]\n"
        )
        status_text.set_text(status)

        if dets:
            lines = ["DECODED DETECTIONS (Node A -> Node B)", "-" * 40,
                     " range(m)  vel(m/s)  angle(deg)"]
            for d in dets[:6]:
                warn = "  <-- ADAS" if (d["range_m"] <= 15.0 and d["velocity_mps"] <= -0.5) else ""
                lines.append(f"  {d['range_m']:7.2f}  {d['velocity_mps']:8.2f}  "
                             f"{d['angle_deg']:9.1f}{warn}")
            table_text.set_text("\n".join(lines))
        else:
            table_text.set_text("DECODED DETECTIONS\n" + "-" * 40 +
                                 "\n  (waiting for first frame...)")

        return wave_line, spec_line

    ani = animation.FuncAnimation(fig, update, interval=150, blit=False, cache_frame_data=False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    try:
        plt.show()
    finally:
        close()


# =============================================================================
# TX side panel -- optional, small, for the Node A screen if you want one
# =============================================================================
def run_tx_visual(uri, fake, period):
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    if fake:
        get = vl._fake_detections
    else:
        from radar_engine import engine
        engine.start()
        time.sleep(2)
        get = lambda: engine.get_status()["detections"]

    sdr = vl.open_pluto(uri, tx=True)

    fig, (ax_wave, ax_stat) = plt.subplots(2, 1, figsize=(8, 6),
                                            facecolor="#0b1220",
                                            gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("NITK 6G ISAC — V2V LINK — NODE A (TX)", color="#e6edf7",
                 fontsize=13, fontweight="bold")
    for ax in (ax_wave, ax_stat):
        ax.set_facecolor("#0b1220")
        for spine in ax.spines.values():
            spine.set_color("#2a3a55")
        ax.tick_params(colors="#7f94b8", labelsize=8)
    ax_stat.axis("off")

    (line,) = ax_wave.plot([], [], color="#00c6b4", linewidth=0.8)
    ax_wave.set_title("TRANSMITTED BASEBAND (real part)", color="#9fb4d8", fontsize=10, loc="left")
    ax_wave.set_ylim(-1.05, 1.05)
    status_text = ax_stat.text(0.02, 0.9, "", va="top", color="#e6edf7",
                                fontsize=12, family="monospace",
                                transform=ax_stat.transAxes)

    state = {"count": 0, "dets": 0, "wave": None, "error": None}
    lock = threading.Lock()
    stop = threading.Event()

    def transmit_loop():
        while not stop.is_set():
            try:
                dets = get()
                wave = vl.modulate(vl.build_frame(vl.pack_detections(dets)))
                sdr.tx_destroy_buffer()
                sdr.tx(wave * (2 ** 12))
                with lock:
                    state["count"] += 1
                    state["dets"] = len(dets)
                    state["wave"] = wave
                    state["error"] = None
            except Exception as exc:
                with lock:
                    state["error"] = f"{type(exc).__name__}: {exc}"
                stop.wait(0.25)
            stop.wait(max(0.15, period))

    def close():
        if stop.is_set():
            return
        stop.set()
        destroy = getattr(sdr, "tx_destroy_buffer", None)
        if callable(destroy):
            destroy()

    worker = threading.Thread(target=transmit_loop, name="v2v-tx", daemon=True)
    worker.start()
    fig.canvas.mpl_connect("close_event", lambda _event: close())

    def update(_frame):
        with lock:
            count = state["count"]
            det_count = state["dets"]
            wave = None if state["wave"] is None else state["wave"].copy()
            error = state["error"]
        if wave is None:
            status_text.set_text("TX STATUS\n" + "-" * 28 +
                                 "\nwaiting for TX samples...")
            return (line,)
        n = min(4000, len(wave))
        line.set_data(np.arange(n), np.real(wave[:n]))
        ax_wave.set_xlim(0, n)

        lines = ["TX STATUS", "-" * 28, f"frames sent      {count:5d}",
                 f"detections       {det_count:5d}", f"carrier       {vl.CENTER_FREQ/1e9:.3f} GHz",
                 f"TX gain         {vl.TX_GAIN:4d} dB"]
        if error:
            lines.append(f"error            {error}")
        status_text.set_text("\n".join(lines))
        return (line,)

    ani = animation.FuncAnimation(fig, update, interval=max(150, int(period * 1000)),
                                   blit=False, cache_frame_data=False)
    plt.tight_layout()
    try:
        plt.show()
    finally:
        close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--tx", action="store_true", help="Node A, transmit-side dashboard")
    g.add_argument("--rx", action="store_true", help="Node B, receive-side dashboard (booth screen)")
    p.add_argument("--fake", action="store_true", help="TX without a radar")
    p.add_argument("--uri", default="ip:192.168.2.1", help="Pluto URI")
    p.add_argument("--period", type=float, default=0.5, help="TX interval (s)")
    a = p.parse_args()

    if a.rx:
        run_rx_visual(a.uri)
    else:
        run_tx_visual(a.uri, a.fake, a.period)


if __name__ == "__main__":
    sys.exit(main())
