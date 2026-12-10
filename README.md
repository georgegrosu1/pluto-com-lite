# pluto-com-lite – ADALM-PLUTO transceiver & spectrum analyzer

Desktop app (PySide6 + pyqtgraph) to **transmit**, **receive** and **analyze the spectrum** with an
ADALM-PLUTO. Every setting is checked live against sampling and transmission theory. Errors block
Start, and most come with a one-click fix.

```
run.bat            # connects to the first Pluto found (USB)
run.bat --sim      # built-in simulator, no hardware needed
```

![Spectrum analyzer, 3D view of the 2.4 GHz ISM band](docs/screenshots/spectrum_3d.png)

## Screenshots

The screenshots below were taken with the built-in simulator (`run.bat --sim`).

**Transmit:** a QPSK packet stream with a preview of its spectrum and waveform, and the live checks.

![Transmit tab](docs/screenshots/transmit.png)

**Receive:** the same packets decoded, with signal meters, live spectrum, constellation and the message list.

![Receive tab](docs/screenshots/receive.png)

**Spectrum analyzer, 2D view:** a stitched sweep of the FM broadcast band, shown as a trace with a waterfall below it.

![Spectrum analyzer, 2D view](docs/screenshots/spectrum_2d.png)

**Device:** limits read from the hardware, status, loopback, XO correction and a summary of the theory.

![Device tab](docs/screenshots/device.png)

## Tabs

| Tab | What it does |
|---|---|
| **Transmit** | Carrier, sample rate, RF filter, attenuation, digital peak level. Signals: **data packets** (text or a file, 2-FSK / GFSK / BPSK / QPSK), CW tone, two-tone, band-limited noise, chirp. Mode: repeat forever (cyclic buffer) or send once (streamed). Shows a preview of the waveform's spectrum and time trace, the occupied bandwidth, PAPR and a rough output power. |
| **Receive** | Live spectrum, time trace, constellation (PSK) or FM-discriminator trace (FSK), level meter with ADC-clip indicator, AGC gain, RSSI, USB throughput, carrier offset, SNR, frame counters. Decoded messages are listed; received files go to `received/`. Can record IQ (`.cf32`). |
| **Spectrum analyzer** | Start/stop or centre/span, presets. Spans wider than the instantaneous bandwidth are swept and stitched automatically. Settings: FFT size → RBW, window, averaging, live / average / max-hold traces, peak marker, auto scale. **2D** view: trace + waterfall. **3D** view: OpenGL surface (frequency × time × power). |
| **Device** | Model, firmware and limits read from the device, temperature, TX state, **loopback** (digital TX→RX for zero-emission testing), XO correction, a summary of the theory. |

## Built-in checks

| Rule | Why |
|---|---|
| LO, sample rate, bandwidths, gain and attenuation inside the limits **read from the device** | Your Pluto runs in AD9364 mode: 70 MHz – 6 GHz |
| Tone offset \|f\| < fs/2, inside the RF filter, < 0.4·fs | Nyquist for complex sampling; filter roll-off |
| RF bandwidth ≤ fs, and ≥ occupied bandwidth | The analog filter is the anti-alias / reconstruction filter |
| fs/Rs must be an integer ≥ 2 (≥ 4 recommended) | Pulse shaping and timing |
| Occupied BW = Rs(1+β) (PSK) or Rs(1+h) (FSK, Carson) ≤ 0.8·fs | Aliasing and the half-band filter roll-off |
| FSK: deviation + max offset < fs/2; PSK: max offset < fs/2M | Discriminator / M-th-power estimator range |
| RX and TX must use the same sample rate while both run | The AD936x has one baseband clock |
| Digital peak ≤ 0 dBFS (PAPR shown); RX clip indicator | DAC / ADC clipping |
| Cyclic tones adjusted to an integer number of cycles | No phase jump (spurs) where the buffer wraps |
| fs ≤ 6 MSPS for decoding and streamed TX | USB 2.0 sustains about 7 MSPS without gaps (measured) |
| Sweeps: manual gain recommended; stale DMA blocks are flushed after every retune | Comparable levels between sweep segments |
| Notes below 600 MHz and outside the AD9363 datasheet range | Mixer harmonic responses; no preselector |

## Setup

```
C:\ProgramData\miniconda3\python.exe -m venv .venv
.venv\Scripts\pip install -r requirements.txt
conda create -p .libiio -c conda-forge libiio=0.25      # libiio.dll, found by pluto_com_lite/iio_loader.py
```

Use the **libiio 0.25** stack. With the Pluto's older firmware daemon (iiod 0.18), libiio 1.0 over USB
left the TX DMA stuck ("Resource busy") and needed a Pluto reboot.

## Tests

```
.venv\Scripts\python -m pytest tests -q
```

The tests cover the modem (all modulations through a channel with frequency offset, noise and
random buffer splits; noise-only false alarms), the theory checks, sweep planning, power
normalization and coherent tones. Tested on the Pluto: all modulations in cyclic and send-once modes
through **digital loopback** with no checksum failures at 100 % USB throughput; sweep freshness after
retune; full 70 MHz – 6 GHz sweep.

## Notes

* **Testing without radiating:** Device tab → Loopback = Digital. TX samples go straight to RX
  inside the AD936x.
* Stopping TX sets −89.75 dB attenuation and powers down the TX LO, so there is no LO leakage.
* Levels are in dBFS. The "≈ dBm" output figure is an uncalibrated estimate.
* Below ~600 MHz (e.g. the FM band) the readings depend on where the LO sits, because of the
  mixer's harmonic responses. Use a band-pass filter for accurate measurements there.

## Layout

```
pluto_com_lite/
  iio_loader.py      finds libiio.dll (shims ctypes.find_library)
  device.py          PlutoRadio (pyadi-iio) and SimulatedRadio, same API
  limits.py          hardware limits + the theory checks (Issue objects with fixes)
  workers.py         QThreads: RX stream/demod, spectrum sweep, streamed TX
  dsp/framing.py     preamble/sync, PN9 whitening, CRC32, fragmentation/reassembly
  dsp/modem.py       2-FSK/GFSK/BPSK/QPSK modulator + streaming burst receiver
  dsp/spectrum.py    windows/ENBW/RBW, Welch PSD, sweep plan, peak decimation
  dsp/signals.py     tones (coherent), noise, chirp
  ui/                main window and tabs
tests/               pytest suite
```
