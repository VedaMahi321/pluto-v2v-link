# pluto-v2v-link

[![selftest](https://github.com/VedaMahi321/pluto-v2v-link/actions/workflows/selftest.yml/badge.svg)](https://github.com/VedaMahi321/pluto-v2v-link/actions/workflows/selftest.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416847.svg)](https://doi.org/10.5281/zenodo.25416847)

A small vehicle-to-vehicle data link between two ADALM-PLUTO software-defined radios, written in Python.
One node sends short detection packets (range, speed, angle); the other receives, checks and decodes them.

## Physical layer
- DBPSK with differential encoding, so no carrier-phase recovery loop is needed
- Barker-13 preamble for frame sync, CRC-32 on every frame
- 250 kbaud, 2.4 GHz ISM band, low transmit gain (bench use)
- `v2v_demod_cfo.py`: a second receiver with a differential preamble search and carrier-frequency-offset correction

## Files
| File | What it does |
|---|---|
| `v2v_link.py` | Packet format, framing, modulator, demodulator, TX/RX loops, self-test |
| `v2v_visual_demo.py` | Live view: TX waveform, RX spectrum, decoded packets |
| `v2v_demod_cfo.py` | CFO-tolerant demodulator (simulation-tested) |

## Run
```
pip install numpy matplotlib pyadi-iio
python v2v_link.py --selftest          # no hardware needed
python v2v_link.py --tx --fake         # node A, synthetic detections
python v2v_link.py --rx                # node B
python v2v_visual_demo.py --rx         # node B with live plots
```
Both Plutos ship with IP 192.168.2.1; change one in its `config.txt` before using two on one PC.

## Status
- Self-test passes (frames recovered at moderate SNR, corrupted frames rejected by the CRC).
- Run live between two Plutos on the bench. Not tested over distance or on moving vehicles; no range or packet-error-rate figures yet.
- The CFO receiver is tested in simulation only.

This is a bench link for experiments, not a standard V2X stack (not 802.11p or C-V2X).

## Credits
Uses Analog Devices' [pyadi-iio](https://github.com/analogdevicesinc/pyadi-iio) to talk to the ADALM-PLUTO.

## Licence
MIT
