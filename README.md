# pluto-com-lite – ADALM-PLUTO transceiver & spectrum analyzer

Desktop app (PySide6 + pyqtgraph) to **transmit**, **receive** and **analyze the spectrum** with an
ADALM-PLUTO. Every setting is checked live against sampling and transmission theory. Errors block
Start, and most come with a one-click fix.

![Spectrum analyzer, 3D view of the 2.4 GHz ISM band](docs/screenshots/spectrum_3d.png)

## Setup

The app runs on Windows 10 / 11. It needs no hardware to try out: without a Pluto it opens in
**simulator mode**. Steps 2 and 3 are only needed to use an ADALM-PLUTO.

1. **Get the code.** Clone the repository, or download it as a ZIP from GitHub and extract it:

   ```
   git clone https://github.com/georgegrosu1/pluto-com-lite.git
   cd pluto-com-lite
   ```

2. **Hardware only: install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)** with
   the default options. `run.bat` uses it once, to install the libiio 0.25 library (the driver
   layer the app uses to talk to the Pluto) into the project's `.libiio` folder. It finds conda
   on the `PATH` or in the default install folders (`%USERPROFILE%\miniconda3`,
   `C:\ProgramData\miniconda3`, or the same for Anaconda).

3. **Hardware only: connect the Pluto** with its USB cable. It shows up as a USB drive and as a
   network adapter (`192.168.2.1`). If Windows does not recognise it, install the
   [PlutoSDR USB drivers](https://github.com/analogdevicesinc/plutosdr-m2k-drivers-win/releases)
   from Analog Devices and plug it in again.

4. **Run `run.bat`**: double-click it, or start it from a terminal in the project folder. The
   first start needs an internet connection and takes a few minutes. It:
   * installs [uv](https://docs.astral.sh/uv/) if it is missing (official installer, into
     `%USERPROFILE%\.local\bin`);
   * runs `uv sync`: uv downloads Python 3.12 if needed and installs the pinned packages into
     `.venv`;
   * installs libiio 0.25 into `.libiio` if conda was found (step 2).

5. **The app opens.** With a Pluto attached it connects to it. Without one it opens in simulator
   mode: the window title shows `[SIMULATOR]` and the device label is highlighted. To switch to a
   Pluto plugged in later: **Disconnect → Scan → Connect**.

6. **Next time**, just run `run.bat` again (it starts in seconds). Options:

   ```
   run.bat                          # first Pluto found (USB); none attached -> simulator mode
   run.bat --sim                    # simulator mode, even with a Pluto attached
   run.bat --uri ip:192.168.2.1     # a given device; if it cannot be opened -> simulator mode
   run.bat --reset-settings         # forget the saved settings, start with the defaults
   ```

**If something goes wrong**

| Message or problem | What to do |
|---|---|
| `libiio was not installed: the app will run in simulator mode only` | Install Miniconda (step 2), delete `.libiio\nolibiio` and run `run.bat` again. Or install libiio by hand: `conda create -p .libiio -c conda-forge libiio=0.25` |
| `uv could not be installed` | Install uv by hand ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), then run `run.bat` again. |
| `Setup failed` | Delete the `.venv` folder and run `run.bat` again. |
| The Pluto is not found (simulator mode although it is plugged in) | Check that it shows up as a USB drive; install the USB drivers (step 3); then **Disconnect → Scan → Connect**, or try `run.bat --uri ip:192.168.2.1`. |
| TX hangs with "Resource busy" | Use libiio **0.25** (what `run.bat` installs), not 1.0: with the Pluto's older firmware, libiio 1.0 over USB left the TX DMA stuck until the Pluto was rebooted. |

## Screenshots

The screenshots below were taken in simulator mode (`run.bat --sim`).

**Transmit:** an image scaled down and re-encoded as JPEG (with a preview of what the receiver will get), protected with Golay FEC and sent with QPSK.

![Transmit tab](docs/screenshots/transmit.png)

**Receive:** the same image rebuilt from the packets, with signal meters, FEC statistics, live spectrum, constellation and the message list.

![Receive tab](docs/screenshots/receive.png)

**Spectrum analyzer, 2D view:** a stitched sweep of the FM broadcast band, shown as a trace with a waterfall below it.

![Spectrum analyzer, 2D view](docs/screenshots/spectrum_2d.png)

**Channel tab (simulator mode):** Rayleigh frequency-selective fading (3GPP ETU, 2 Hz Doppler) with a 250 kBd QPSK signal on air. The channel response |H(f)| with the signal's band, the path gains against the average profile, |H(f, t)| as a waterfall and the band-average fade depth over time.

![Channel tab](docs/screenshots/channel_sim.png)

**Device:** limits read from the hardware, status, loopback, XO correction and a summary of the theory.

![Device tab](docs/screenshots/device.png)

## Tabs

| Tab | What it does |
|---|---|
| **Transmit** | Carrier, sample rate, RF filter, attenuation, digital peak level. Signals: **data packets** (a typed message, a text file, an image, a sound file or any file, see [Sending files](#sending-files)), CW tone, two-tone, band-limited noise, chirp. Mode: repeat forever (cyclic buffer) or send once (streamed). Shows a preview of the encoded file (image, playable audio), the waveform's spectrum and time trace, the payload size and airtime, the occupied bandwidth, PAPR and a rough output power. |
| **Channel** | Simulator mode only. Sets the simulated channel (fading, delay profile, Doppler, path loss, frequency offset) and shows it live: |H(f)|, path gains, |H(f, t)| waterfall, fade depth over time, coherence time / bandwidth and checks against the TX signal (see [Channel simulator](#channel-simulator-simulator-mode)). |
| **Receive** | Live spectrum, time trace, constellation (PSK/QAM) or FM-discriminator trace (FSK), level meter with ADC-clip indicator, AGC gain, RSSI, USB throughput, carrier offset, SNR, frame counters, FEC in use and bits it corrected, progress of a file being received. Text, images (with a preview) and audio (with a Play button) are rebuilt; double-click a row to open the file. **Saves** the decoded files, the demodulated frames and the raw IQ, and decodes saved recordings (File menu, see [Saving to disk](#saving-to-disk)). Simulator mode: a one-line summary of the channel with an *Edit…* button that opens the Channel tab. |
| **Spectrum analyzer** | Start/stop or centre/span, presets. Spans wider than the instantaneous bandwidth are swept and stitched automatically. Settings: FFT size → RBW, window, averaging, live / average / max-hold traces, peak marker, auto scale. The less used settings (window, averages, usable fraction, DC suppression; colormap and waterfall history) are folded under *Advanced* and *Waterfall*, with a summary of their values. **2D** view: trace + waterfall. **3D** view: OpenGL surface (frequency × time × power). **Records the raw IQ** of every capture (SigMF, one capture segment per sweep step). **Centre on TX carrier** gives a gap-free waterfall of the transmitted signal. Simulator mode: the same channel summary line. |
| **Device** | Model, firmware and limits read from the device, temperature, TX state, **loopback** (digital TX→RX for zero-emission testing), XO correction, a summary of the theory. |

### Keyboard shortcuts

| Key | Action |
|---|---|
| **F5** | Start / stop in the current tab (TX, RX, analyzer *Run*) |
| **F6** | Single sweep (Spectrum analyzer) |
| **Ctrl+R** | Record raw IQ on / off (Receive, Spectrum analyzer) |
| **Esc** | Stop transmitting, from any tab |
| **Ctrl+O** | Decode a recording |
| **Ctrl+Q** | Quit |

They are also in the **Run** and **File** menus, and the buttons' tooltips name them. A shortcut
only does what its button could: a start blocked by an error in the Checks box stays blocked.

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
the receiver only needs to match the modulation and symbol rate. In simulator mode the Receive
tab does that by itself (**Follow the Transmit tab**, on by default: carrier, sample rate and
modulation are locked to the Transmit tab's); untick it, or with a Pluto, use **Copy carrier /
rate / modulation from TX tab**. Files up to about 15 MB can be fragmented (65535 frames of 240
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

## Saving to disk

The Receive and Spectrum analyzer tabs have a **Save to disk** group. Everything goes to one
**output folder** (default `received/`, git-ignored), shared by every tab: change it in either
tab, or with File → *Output folder...*, and the other follows. File → *Open output folder*
opens it in the file explorer.

| What | Where | Content |
|---|---|---|
| **Raw IQ** (Receive, Spectrum analyzer) | `rx_<time>_<LO>_<fs>.sigmf-data` / `spectrum_<time>_<range>_<fs>.sigmf-data` + `.sigmf-meta` | [SigMF](https://sigmf.org) recording: complex float32 samples (`cf32_le`, ADC full scale = 1.0) and JSON metadata with the sample rate, hardware, gain, RF bandwidth and one *capture segment* per tuning: centre frequency, start sample, UTC time (spectrum analyzer: sweep and step number of every capture). In the Receive tab every decoded frame is an *annotation* (sample span, band, label such as `file #12 3/20 ok`, SNR / CFO). |
| **Demodulated frames** (Receive) | `demod_<time>_<LO>/` | `symbols.cf32`: each frame's symbols after synchronization, carrier / phase recovery and (OFDM) equalization; `payloads.bin`: the decoded payload bytes (FEC corrected, CRC checked); `frames.csv`: one row per frame with time, sample index, CRC result, header (kind, message id, fragment i/n, FEC, interleaver), bits fixed by the FEC, CFO, SNR, sync correlation and the offsets into the two files; `meta.json`: LO, sample rate, modem parameters. |
| **Decoded messages and files** (Receive) | output folder | Rebuilt files under their own name (`_1`, `_2`, ... when the name exists); typed text messages appended to `messages.txt`. On by default; when off, files are only shown in the list. |

* **Record raw IQ** can be pressed before *Start RX* / *Run* / *Single sweep* (the button is
  "armed") so the recording starts with the first sample; *Single sweep* then records exactly one
  sweep. The recording stops by itself at the size limit (default 2048 MB; 1 MSPS = 8 MB/s) or when
  the sample rate changes (a SigMF file has one sample rate); a retune starts a new capture segment.
* **File → Decode a recording...** (Ctrl+O) runs a saved recording (SigMF, or a raw `.cf32` at the
  Receive tab's sample rate) through the same demodulator, with the Receive tab's demodulator
  settings, and shows the progress in its status line (File → *Stop decoding* stops it). The messages appear
  in the list and are saved as selected; with *Demodulated frames* on, the frames are saved too.
  Capture segments are treated as discontinuities (the receiver restarts at each one).
* Read a recording in Python with `pluto_com_lite.recording.read_iq(path)` (returns the samples,
  the sample rate and the metadata), or with any SigMF tool (GNU Radio, inspectrum, SigDigger, ...).

## Channel simulator (simulator mode)

Without a Pluto (or with `run.bat --sim`) the transmitted waveform reaches the simulated receiver
through a **fading channel**. It is set in the **Channel** tab, which appears next to
Transmit in simulator mode; the Spectrum analyzer and Receive tabs show a one-line summary of it
with an *Edit…* button:

| Setting | Options |
|---|---|
| **Fading** | None (AWGN only), **Rayleigh** (no direct path), **Rician** (direct path + scattered paths, K factor, direct-path Doppler) |
| **Type** | **Flat** (one path: the whole band fades together) or **frequency selective** (multipath: notches move across the band) |
| **Delay profile** | 3GPP EPA / EVA / ETU, ITU Pedestrian A / B, Vehicular A / B, two-ray, or custom delays (ns) and gains (dB) |
| **Max Doppler** | f_d in Hz (shown as km/h at the TX carrier): how fast the channel changes |
| **Path loss, frequency offset** | Set the received level (SNR) and the TX/RX oscillator mismatch |

The engine (`pluto_com_lite/dsp/fading.py`) is a port of the Rayleigh / Rician fading channel of
[cognitive-aether](https://github.com/georgegrosu1/cognitive-aether), itself a re-implementation of
MATLAB's `comm.RayleighChannel` / `comm.RicianChannel`. Each path is a GMEDS sum of sinusoids
(Jakes Doppler spectrum, uncorrelated paths and I/Q), Rician paths add a direct component, and
fractional path delays use sinc interpolation taps. For the live simulator it was made
**streaming** (state kept between blocks, so a continuous signal sees a continuous channel) and
**vectorized**: the Doppler processes are evaluated on a coarse grid, and between grid points the
output is a crossfade of two combined impulse responses filtered with batched FFTs. About 9 ms
per 65k-sample block at 1 MSPS and 42 ms per 1M-sample block at 20 MSPS (ETU, 9 paths). Fixed
along the way: the Rician direct-path term, the path-gain normalization and the sinusoid indices,
and the interpolation taps now span the whole delay spread.

The Channel tab shows the channel live, also while nothing is transmitted: |H(f)| over the band
(with the occupied band of the TX signal), the current gain of each path against the profile's
average, |H(f, t)| as a 30 s waterfall and the band-average gain (fade depth) over time. It also
shows the coherence time (0.423 / f_d), the rms delay spread and coherence bandwidth
(1 / 5 τ_rms), the average SNR in the signal band, and checks against the TX signal: frames longer
than the coherence time, a signal wider than the coherence bandwidth (single carrier: ISI; OFDM:
fine while the longest delay fits in the cyclic prefix), f_d < fs / 10.

For a complete session (load a file, set the channel, watch it, save raw / demodulated / decoded
results) see [End-to-end simulation](#end-to-end-simulation-walkthrough).

Recordings made in simulator mode store the channel settings in their metadata
(`pluto:sim_channel`). The digital loopback (Device tab) bypasses the channel, like the AD936x
BIST loopback.

## End-to-end simulation (walkthrough)

This walkthrough sends a file through a simulated fading channel and saves everything along the
way: the faded signal as raw IQ, the demodulated frames and the decoded file. No hardware is
needed. The settings below were checked with an image, a sound file and a typed text: all three
were decoded through the channel within a few seconds.

**0. Start in simulator mode.** `run.bat --sim` (or plain `run.bat` without a Pluto attached).
The **Channel** tab appears between Transmit and Receive.

**1. Transmit: load the data and choose how it is sent.**

| Setting | Value |
|---|---|
| Signal | *Data packets* |
| 1. Payload | *File (text / image / sound / any)* → **Browse...**: an image (`.png`, `.jpg`, ...), a sound file (`.wav`, `.flac`, `.ogg`, `.mp3`, ...) or a text file. Or *Typed message* and type the text. |
| 2. Source encoding | Image: *Max size* 320 px, *Format* JPEG, *Quality* 60. The preview shows what the receiver will get. Sound: *Sample rate* 8000 Hz, *Codec* IMA ADPCM 4-bit, *Max duration* a few seconds. Text: *Compress (zlib)*. |
| 3. Channel coding | *FEC* Golay (24,12), *Interleave* on: corrects bit errors and spreads error bursts from fades. |
| 4. Modulation | *OFDM*, *FFT size* 64, *Cyclic prefix* 1/4, *Used subcarriers* 48, *Pilot every* 8, *Subcarrier mod.* QPSK. With the default 1 MSPS sample rate it occupies 766 kHz. |
| Transmission | *Repeat continuously (cyclic buffer)*: a fragment lost in a fade arrives again on the next pass. |

*Derived* shows the payload size, the number of frames and the time per pass. Press **Start TX** (F5).

**2. Channel: set the fading.**

| Setting | Value |
|---|---|
| Fading | *Rayleigh* |
| Type | *Frequency selective (multipath)* |
| Delay profile | *3GPP EVA (vehicular, 2.51 us)* |
| Max Doppler | 5 Hz (≈ 12.4 km/h at 433.92 MHz) |
| Path loss | 40 dB (the default 1.234 kHz frequency offset can stay) |

The text under the settings explains the result: coherence time ≈ 85 ms, rms delay spread
357 ns, coherence bandwidth ≈ 561 kHz. That is narrower than the 766 kHz signal, so the channel
is frequency selective for it. OFDM handles that because the longest echo (2.5 µs) fits in the
16 µs cyclic prefix. The plots show |H(f)| moving across the signal's band, the path gains, the
|H(f, t)| waterfall and the fade depth over time. *New channel realization* gives the same
statistics with new random fades.

**3. Spectrum analyzer: watch the faded signal and record it.**

1. **Centre on TX carrier**: centre = TX carrier, span = 0.75 × the TX sample rate, so every
   capture is one gap-free block.
2. Press **⏺ Record** (Ctrl+R) to arm it, then **Run** (F5). The notches of the channel drift
   through the signal in the trace and the waterfall.
3. After a few seconds press **Stop** (F5). The recording closes: at 1 MSPS it grows by 8 MB/s.

**4. Receive: demodulate, decode and save.**

1. *Follow the Transmit tab* is ticked, so the carrier, sample rate and OFDM settings already match
   the transmitter.
2. In *Save to disk*, keep *Decoded messages and files* on, tick *Demodulated frames*, and press
   **⏺ Record raw IQ** to arm it.
3. Press **Start RX** (F5). This also stops the analyzer if it is still running (both use the
   one receive chain). Watch the SNR, the frame counters (*ok / CRC / hdr*), *Bits fixed by FEC*
   and the constellation. The file appears in *Received messages* once all its fragments have
   arrived: images show a preview, sound gets a *Play* button, double-click opens the file.
4. Press **Stop RX** (F5). This closes the recording and the demodulated-frame files.

**5. The results.** They are in the output folder (default `received/`; **File → Open output
folder**):

| File | Content |
|---|---|
| `rx_<time>_<LO>_<fs>.sigmf-data` + `.sigmf-meta` | Raw IQ as the receiver got it (after the channel). Every decoded frame is an annotation (e.g. `file #82 16/20 ok`, SNR, CFO) and the channel settings are stored under `pluto:sim_channel`. |
| `spectrum_<time>_<range>_<fs>.sigmf-data` + `.sigmf-meta` | Raw IQ recorded by the analyzer, one capture segment per block, with the channel settings. |
| `demod_<time>_<LO>/` | `symbols.cf32` (each frame's equalized symbols), `payloads.bin` (decoded payloads), `frames.csv` (one row per frame: CRC, fragment, FEC corrections, SNR, CFO, ...) and `meta.json` (receiver and channel settings). |
| `<file name>` / `messages.txt` | The decoded file under its own name (e.g. `banner.jpg`, `tone.wav`); typed text is appended to `messages.txt`. |

**6. Replay and analyze offline.** **File → Decode a recording...** (Ctrl+O) runs a saved
`rx_*.sigmf-data` through the demodulator again with the Receive tab's settings, for example with
other demodulator settings. In Python, `pluto_com_lite.recording.read_iq(path)` returns the
samples, the sample rate and the metadata. Any SigMF tool (GNU Radio, inspectrum, ...) opens them
too.

**Things to try**

* **Single carrier vs OFDM:** set *Delay profile* to *3GPP ETU (urban, 5 us)* (coherence
  bandwidth ≈ 202 kHz) and the modulation to *QPSK* at 250 kBd (337.5 kHz wide). The Channel tab
  warns about inter-symbol interference (there is no single-carrier equalizer), and many more frames
  fail their CRC than with OFDM in the same channel. (In EVA, QPSK at 250 kBd is still "nearly
  flat".)
* **Faster fading:** raise *Max Doppler* to 50–150 Hz. The coherence time drops to 8.5–2.8 ms
  against a 2 ms OFDM frame, and the checks warn that the gain and phase change within a frame.
* **Flat fading:** set *Type* to *Flat*. The whole band fades together, and deep fades drop whole
  frames. The fade-depth plot shows when.
* **Weaker signal:** raise *Path loss* step by step (50, 55, 60 dB). The SNR in the Channel tab
  drops, *Bits fixed by FEC* grows, then frames are lost.
* **Direct path:** use *Rician* with a *Rician K* of 5–10 for a link with line of sight.

## Built-in checks

Each tab's *Checks* box is a one-line summary (errors, warnings, notes). It opens by itself
when an error or a warning appears, with **Apply suggested fixes** when a fix is known, and
closes again when all is clear. Click the summary to open or close it.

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

## Development

The project is managed with [uv](https://docs.astral.sh/uv/): dependencies are declared in
`pyproject.toml` and pinned in `uv.lock`, and `.python-version` selects Python 3.12. `run.bat`
starts the app with `uv run pluto-com-lite`, which also brings `.venv` back in line with
`uv.lock` whenever the dependencies change. Without `run.bat`:

```
uv sync                          # create / update .venv
uv run pluto-com-lite --sim      # start the app (same options as run.bat)
uv add <package>                 # add a dependency (updates pyproject.toml and uv.lock)
```

libiio (`libiio.dll`) is found by `pluto_com_lite/iio_loader.py`: in `.libiio`, in the folder
named by the `LIBIIO_DIR` environment variable, or on the `PATH`.

## Tests

```
uv run pytest
```

The tests cover the modem (all six modulations and all four FEC codes through a channel with
frequency offset, noise and random buffer splits; FEC gain at low SNR; noise-only false
alarms), the FEC codes (Golay minimum distance, error-correction capacity, header CRC), the
media codecs (image formats, audio codecs with SNR limits, text, raw files, long names), saving to
disk (SigMF round trip, capture segments and annotations, size limit, demodulated-frame files for
FSK / QAM / OFDM, decoded files, offline decoding of a recording, the RX and spectrum workers and
tabs recording from the simulator), the fading channel (Rayleigh / Rician statistics, Jakes
autocorrelation J0, Doppler band limits, K factor, path-gain normalization, block-split invariance
of every filter path, exact static two-ray response, the simulator applying fading and path loss,
links through Rician flat fading and OFDM vs single carrier in ETU, the Channel tab and summary lines), the UI (action buttons always on screen, the Checks box opening and closing, the folded analyzer settings, one output folder for every tab, the File menu, the Receive tab following the Transmit tab, keyboard shortcuts, TX start never sending a stale waveform, settings restored in the next session, bad or stale saved values ignored), the theory
checks, sweep planning, power normalization, coherent tones and the start-up rule (first Pluto found, else simulator mode, never an error dialog). Tested on the Pluto: all modulations in cyclic and send-once modes
through **digital loopback** with no checksum failures at 100 % USB throughput; sweep freshness after
retune; full 70 MHz – 6 GHz sweep; raw IQ + demodulated-frame recording through digital loopback
(QPSK: 179 of 179 frames annotated in the recording and decoded again offline from it) and a
recorded sweep.

## Notes

* **Settings are kept between sessions:** carrier, rates, modulation, FEC, source encoding, the
  message or file to send, the analyzer range and display, the simulated channel, the output
  folders, the window size, the splitters and the open tab. TX always starts off. Not kept: the
  loopback mode and XO correction (they belong to one device) and the 3D view. They are stored
  per user (the registry on Windows); File → *Reset settings...* or `--reset-settings` clears
  them.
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
  device.py          PlutoRadio (pyadi-iio) and SimulatedRadio (with the channel simulator), same API
  limits.py          hardware limits + the theory checks (Issue objects with fixes)
  media.py           source encoding: text, images (Qt), audio codecs, file container
  recording.py       SigMF raw IQ recorder / reader, demodulated-frame files, decoded-file saving
  workers.py         QThreads: RX stream/demod, spectrum sweep, streamed TX, recording decoder
  dsp/fec.py         repetition, Hamming (7,4), Golay (24,12), interleaver
  dsp/framing.py     preamble/sync, FEC-coded header and body, PN9 whitening, CRC,
                     fragmentation/reassembly
  dsp/modem.py       2-FSK/GFSK/BPSK/QPSK/8PSK/16QAM modulator + streaming burst receiver
                     with soft-decision demapping
  dsp/spectrum.py    windows/ENBW/RBW, Welch PSD, sweep plan, peak decimation
  dsp/fading.py      Rayleigh / Rician fading channel, flat and frequency selective (GMEDS,
                     port of cognitive-aether), streaming for the simulator
  dsp/signals.py     tones (coherent), noise, chirp
  ui/                main window, tabs (Channel tab: channel_tab.py, channel_panel.py),
                     persist.py (settings kept between sessions)
tests/               pytest suite
```
