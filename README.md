# pluto-com-lite – ADALM-PLUTO transceiver & spectrum analyzer

Desktop app (PySide6 + pyqtgraph) to **transmit**, **receive** and **analyze the spectrum** with an
ADALM-PLUTO. Every setting is checked live against sampling and transmission theory. Errors block
Start, and most come with a one-click fix.

```
run.bat                          # first Pluto found (USB); none attached -> simulator mode
run.bat --sim                    # simulator mode, even with a Pluto attached
run.bat --uri ip:192.168.2.1     # a given device; if it cannot be opened -> simulator mode
```

`run.bat` is the only entry point. On the first start it also sets up the environment (see
[Setup](#setup)). When no Pluto is found the app opens straight in **simulator mode**: the
window title shows `[SIMULATOR]` and the device label is highlighted. To switch to the
hardware later, plug in the Pluto, then **Disconnect → Scan → Connect**.

![Spectrum analyzer, 3D view of the 2.4 GHz ISM band](docs/screenshots/spectrum_3d.png)

## Screenshots

The screenshots below were taken in simulator mode (`run.bat --sim`).

**Transmit:** an image scaled down and re-encoded as JPEG (with a preview of what the receiver will get), protected with Golay FEC and sent with QPSK.

![Transmit tab](docs/screenshots/transmit.png)

**Receive:** the same image rebuilt from the packets, with signal meters, FEC statistics, live spectrum, constellation and the message list.

![Receive tab](docs/screenshots/receive.png)

**Spectrum analyzer, 2D view:** a stitched sweep of the FM broadcast band, shown as a trace with a waterfall below it.

![Spectrum analyzer, 2D view](docs/screenshots/spectrum_2d.png)

**Device:** limits read from the hardware, status, loopback, XO correction and a summary of the theory.

![Device tab](docs/screenshots/device.png)

## Tabs

| Tab | What it does |
|---|---|
| **Transmit** | Carrier, sample rate, RF filter, attenuation, digital peak level. Signals: **data packets** (a typed message, a text file, an image, a sound file or any file, see [Sending files](#sending-files)), CW tone, two-tone, band-limited noise, chirp. Mode: repeat forever (cyclic buffer) or send once (streamed). Shows a preview of the encoded file (image, playable audio), the waveform's spectrum and time trace, the payload size and airtime, the occupied bandwidth, PAPR and a rough output power. |
| **Receive** | Live spectrum, time trace, constellation (PSK/QAM) or FM-discriminator trace (FSK), level meter with ADC-clip indicator, AGC gain, RSSI, USB throughput, carrier offset, SNR, frame counters, FEC in use and bits it corrected, progress of a file being received. Text, images (with a preview) and audio (with a Play button) are rebuilt and saved to `received/`; double-click a row to open the file. Can record IQ (`.cf32`). |
| **Spectrum analyzer** | Start/stop or centre/span, presets. Spans wider than the instantaneous bandwidth are swept and stitched automatically. Settings: FFT size → RBW, window, averaging, live / average / max-hold traces, peak marker, auto scale. **2D** view: trace + waterfall. **3D** view: OpenGL surface (frequency × time × power). |
| **Device** | Model, firmware and limits read from the device, temperature, TX state, **loopback** (digital TX→RX for zero-emission testing), XO correction, a summary of the theory. |

## Sending files

Every transmission goes through four configurable stages, set in the Transmit tab:

| Stage | Options |
|---|---|
| **1. Payload** | Typed message, or a file. The type comes from the extension (or is chosen by hand): text (`.txt`, `.md`, `.csv`, `.json`, ...), image (`.jpg`, `.png`, `.bmp`, `.gif`, `.webp`, `.tif`, ...), sound (`.wav`, `.flac`, `.ogg`, `.mp3`, `.aiff`, ...) or any other file. |
| **2. Source encoding** | **Text:** UTF-8, optional zlib. **Image:** scaled to a maximum size, colour or grayscale, JPEG / WebP (quality 1-100) or PNG (lossless). **Sound:** mono, resampled to 8-44.1 kHz, cut to a maximum duration, normalized, then IMA ADPCM 4-bit, mu-law 8-bit, PCM 8-bit or PCM 16-bit. **Other files:** raw bytes, optional zlib. |
| **3. Channel coding** | FEC: none, Repetition 3 (rate 1/3, soft combining), Hamming (7,4) (fixes 1 bit in 7) or Golay (24,12) (fixes 3 bits in 24), with an optional block interleaver against error bursts. |
| **4. Modulation** | 2-FSK, GFSK, BPSK, QPSK, 8PSK or 16QAM, with symbol rate, roll-off, modulation index and BT. |

The file is wrapped in a small container (type, codec, name, sizes), so the receiver rebuilds
it without any settings of its own: images are saved as JPEG / WebP / PNG and sound as a
16-bit WAV file. The frame header carries the FEC choice and is always Golay-protected, so
the receiver only needs to match the modulation and symbol rate (use **Copy carrier / rate /
modulation from TX tab**). Files up to about 15 MB can be fragmented (65535 frames of 240
bytes), but the generated waveform is limited to 16.8 M samples, so in practice the source
encoding settings decide how much fits.

Frame on air:

```
| lead-in | preamble | sync 0x1ACFFC1D | header 8 B, Golay (24,12) | payload + CRC-32, selected FEC |
             BPSK for PSK/QAM            '------------- PN9 whitened, interleaved -------------'
```

Measured in the simulator channel (QPSK at 125 kBd, 1.5 dB SNR over 1 MHz): 12 of 25 frames
without FEC, 23-25 of 25 with any of the codes. In the GUI, a 1280x800 PNG test card (97 kB)
became a 4.6 kB JPEG and went through in 20 frames, a 4 s WAV (345 kB) became 15.7 kB of IMA
ADPCM, and a text file arrived byte-identical.

## Built-in checks

| Rule | Why |
|---|---|
| LO, sample rate, bandwidths, gain and attenuation inside the limits **read from the device** | Your Pluto runs in AD9364 mode: 70 MHz – 6 GHz |
| Tone offset \|f\| < fs/2, inside the RF filter, < 0.4·fs | Nyquist for complex sampling; filter roll-off |
| RF bandwidth ≤ fs, and ≥ occupied bandwidth | The analog filter is the anti-alias / reconstruction filter |
| fs/Rs must be an integer ≥ 2 (≥ 4 recommended) | Pulse shaping and timing |
| Occupied BW = Rs(1+β) (PSK/QAM) or Rs(1+h) (FSK, Carson) ≤ 0.8·fs | Aliasing and the half-band filter roll-off |
| FSK: deviation + max offset < fs/2; PSK/QAM: max offset < fs/2M (M = 2, 4, 8) | Discriminator / M-th-power estimator range |
| 8PSK / 16QAM: SNR note (~14 / ~17 dB) | Denser constellations need more SNR; use FEC on weak links |
| Waveform ≤ 16.8 M samples | Memory; encode the file smaller or use fewer samples per symbol |
| RX and TX must use the same sample rate while both run | The AD936x has one baseband clock |
| Digital peak ≤ 0 dBFS (PAPR shown); RX clip indicator | DAC / ADC clipping |
| Cyclic tones adjusted to an integer number of cycles | No phase jump (spurs) where the buffer wraps |
| fs ≤ 6 MSPS for decoding and streamed TX | USB 2.0 sustains about 7 MSPS without gaps (measured) |
| Sweeps: manual gain recommended; stale DMA blocks are flushed after every retune | Comparable levels between sweep segments |
| Notes below 600 MHz and outside the AD9363 datasheet range | Mixer harmonic responses; no preselector |

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/): dependencies are declared in
`pyproject.toml` and pinned in `uv.lock`, and `.python-version` selects Python 3.12.

Run `run.bat`. On the first start it:

1. installs uv if it is missing (official installer, into `%USERPROFILE%\.local\bin`);
2. runs `uv sync`: uv downloads Python 3.12 if needed and installs the locked packages into
   `.venv`;
3. if conda is found, installs libiio into `.libiio` (`libiio.dll`, found by
   `pluto_com_lite/iio_loader.py`). Without conda the app still runs, in simulator mode only.
   To add the hardware support later:
   `conda create -p .libiio -c conda-forge libiio=0.25`.

After that `run.bat` starts the app with `uv run pluto-com-lite`, which also brings `.venv` back in
line with `uv.lock` whenever the dependencies change. Without `run.bat`:

```
uv sync                          # create / update .venv
uv run pluto-com-lite --sim      # start the app (same options as run.bat)
uv add <package>                 # add a dependency (updates pyproject.toml and uv.lock)
```

Use the **libiio 0.25** stack. With the Pluto's older firmware daemon (iiod 0.18), libiio 1.0 over USB
left the TX DMA stuck ("Resource busy") and needed a Pluto reboot.

## Tests

```
uv run pytest
```

The tests cover the modem (all six modulations and all four FEC codes through a channel with
frequency offset, noise and random buffer splits; FEC gain at low SNR; noise-only false
alarms), the FEC codes (Golay minimum distance, error-correction capacity, header CRC), the
media codecs (image formats, audio codecs with SNR limits, text, raw files, long names), the
theory checks, sweep planning, power normalization, coherent tones and the start-up rule (first Pluto found, else simulator mode, never an error dialog). Tested on the Pluto: all modulations in cyclic and send-once modes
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
run.bat              the single entry point: first-run setup (uv, libiio), then starts the app
pyproject.toml       project metadata and dependencies; uv.lock pins them
pluto_com_lite/
  app.py             command line, Qt application (`pluto-com-lite` entry point)
  iio_loader.py      finds libiio.dll (shims ctypes.find_library)
  device.py          PlutoRadio (pyadi-iio) and SimulatedRadio, same API
  limits.py          hardware limits + the theory checks (Issue objects with fixes)
  media.py           source encoding: text, images (Qt), audio codecs, file container
  workers.py         QThreads: RX stream/demod, spectrum sweep, streamed TX
  dsp/fec.py         repetition, Hamming (7,4), Golay (24,12), interleaver
  dsp/framing.py     preamble/sync, FEC-coded header and body, PN9 whitening, CRC,
                     fragmentation/reassembly
  dsp/modem.py       2-FSK/GFSK/BPSK/QPSK/8PSK/16QAM modulator + streaming burst receiver
                     with soft-decision demapping
  dsp/spectrum.py    windows/ENBW/RBW, Welch PSD, sweep plan, peak decimation
  dsp/signals.py     tones (coherent), noise, chirp
  ui/                main window and tabs
tests/               pytest suite
```
