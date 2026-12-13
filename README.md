# DroneRPM

DroneRPM is a real-time acoustic propeller RPM monitoring application for BLDC motors and drones. It captures microphone audio, processes the signal with digital filters and FFT analysis, detects blade-passing harmonics, estimates RPM, and displays the results in a dark aerospace-style desktop interface.

> DroneRPM estimates RPM from sound. It is experimental measurement software and should not be presented as a replacement for an optical tachometer or direct ESC telemetry without validation.

## Features

- Automatic or user-selected microphone input
- Continuous mono microphone acquisition
- DC removal, band-pass filtering, and mains-frequency notch filtering
- Hann-windowed FFT analysis
- Spectral peak and harmonic analysis
- Blade Passing Frequency (BPF) and RPM estimation
- Confidence, SNR, RMS, peak, and clipping indicators
- Optional motor-off noise calibration
- Real-time spectrum, waveform, and harmonic displays
- RPM history and system diagnostics
- Synthetic signal test scripts

## Requirements

- Windows
- Python 3.10 or newer
- A working microphone
- A Python environment with the following packages:

  - NumPy
  - SciPy
  - Matplotlib
  - SoundDevice
  - Tkinter

Tkinter is normally included with the Windows Python installation.

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| Desktop UI | Tkinter and ttk |
| Scientific Computing | NumPy |
| Digital Signal Processing | SciPy |
| FFT and Signal Analysis | NumPy FFT and SciPy signal-processing functions |
| Audio Acquisition | SoundDevice and PortAudio |
| Visualization | Matplotlib |
| Threading and Buffering | Python `queue`, threading-compatible callbacks, and Tkinter `root.after()` |
| Development Environment | Visual Studio Code |
| Operating System | Windows |
| Virtual Environment | Python `venv` |

## Building the Project

There is no separate compiled build step. DroneRPM runs directly as a Python desktop application.

### 1. Get the project

Clone or download the repository, then open the project directory in a terminal:

```powershell
cd C:\Users\ford\Documents\DroneRPM
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib sounddevice
```

### 5. Verify the environment

```powershell
python -c "import numpy, scipy, matplotlib, sounddevice, tkinter; print('Dependencies available')"
```

### 6. Build a standalone executable, optionally

To distribute the application as a Windows executable, install PyInstaller:

```powershell
python -m pip install pyinstaller
python -m PyInstaller --noconsole --name DroneRPM main.py
```

The executable and distribution files are generated in `dist\DroneRPM\`. Packaging has not been validated against every Windows audio-device configuration, so testing on the target microphone and Windows installation is recommended.

## Installation

Open PowerShell in the project directory:

```powershell
cd C:\Users\ford\Documents\DroneRPM
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow scripts for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib sounddevice
```

## Running the Application

Run the application from the repository root:

```powershell
python main.py
```

For this project's virtual environment:

```powershell
.\.venv\Scripts\python.exe main.py
```

Do not run [gui/dashboard.py](gui/dashboard.py) directly as the application entrypoint. [main.py](main.py) imports and initializes the complete dashboard.

## Using the Dashboard

1. Open **OVERVIEW**.
2. Confirm that the microphone status and sampling-rate information are correct.
3. Select **START MONITORING**.
4. Start or test the motor under controlled, safe conditions.
5. Read the current RPM, BPF, confidence, and harmonic structure.
6. Select **STOP MONITORING** to end acquisition.
7. Use **RESET** to clear the processor and RPM history.

Keep hands, clothing, hair, and loose objects clear of all propellers. Use appropriate rotor guards and eye protection.

## Noise Calibration

For best results:

1. Turn the motor OFF.
2. Open **CALIBRATION**.
3. Confirm that the intended microphone is active.
4. Select **START CALIBRATION**.
5. Remain quiet while the system records five seconds of background audio.
6. Wait for the **Noise profile: CALIBRATED** status.

Noise calibration is a reference profile, not a guarantee that all interference will be removed. A profile can be invalidated by moving the microphone or changing the acoustic environment.

## Dashboard Pages

- **OVERVIEW**: Four primary measurements, signal quality, and live plots.
- **LIVE MONITORING**: Real-time operating state and measurement summary.
- **SIGNAL ANALYSIS**: Detected peaks, BPF, and harmonic evidence.
- **RPM HISTORY**: Recorded valid RPM statistics for the current session.
- **CALIBRATION**: Background noise profiling and calibration status.
- **CONFIGURATION**: Current fixed application configuration.
- **SYSTEM DIAGNOSTICS**: Microphone state, buffers, overflow counts, and detection counts.
- **ABOUT**: Project and technology information.

## Configuration

Default runtime values are configured in [main.py](main.py), [gui/dashboard.py](gui/dashboard.py), and [processing/pipeline.py](processing/pipeline.py):

| Setting | Default |
|---|---:|
| Sampling rate | 44,100 Hz |
| Input channels | Mono |
| Audio block | 4,096 samples |
| FFT size | 16,384 |
| Propeller blades | 2 |
| Minimum RPM | 1,000 |
| Maximum RPM | 20,000 |
| Band-pass range | 20–3000 Hz |
| Notch frequency | 60 Hz |

The configured microphone device is initially automatic. The dashboard configuration currently provides status information; changing runtime values requires the corresponding initialization parameters or a future configuration editor.

## Synthetic Tests

Run the clean synthetic test:

```powershell
python testing\test_clean.py
```

Run the noise-resistant synthetic test:

```powershell
python testing\test_noise.py
```

Run RPM accuracy comparisons:

```powershell
python testing\test_accuracy.py
```

Using the virtual environment explicitly:

```powershell
.\.venv\Scripts\python.exe testing\test_clean.py
.\.venv\Scripts\python.exe testing\test_noise.py
.\.venv\Scripts\python.exe testing\test_accuracy.py
```

The synthetic tests provide known-frequency examples only. They do not establish real-world accuracy.

## Validation

For meaningful physical validation:

1. Securely mount the motor and propeller behind a guard.
2. Use an independent optical tachometer or another trusted RPM reference.
3. Record multiple RPM points across the operating range.
4. Test quiet, fan-noise, speech, music, and combined-noise conditions.
5. Compare RPM absolute error and mean absolute percentage error.
6. Record false-detection rate and valid-detection rate.
7. Repeat measurements after changing microphone position or calibration conditions.

Do not claim an accuracy percentage until independent reference measurements are available.

## Processing Architecture

```text
Microphone
  -> Thread-safe audio queue
  -> DC removal and filtering
  -> Optional noise-profile reduction
  -> Hann-windowed FFT
  -> Peak detection
  -> Harmonic candidate evaluation
  -> RPM calculation
  -> Temporal smoothing and confidence
  -> Tkinter dashboard
```

Relevant modules:

- [acquisition/microphone.py](acquisition/microphone.py): device enumeration and audio acquisition
- [processing/filtering.py](processing/filtering.py): DC, band-pass, and notch filtering
- [processing/noise_reduction.py](processing/noise_reduction.py): noise spectrum and spectral reduction
- [processing/fft_analysis.py](processing/fft_analysis.py): FFT and spectrum helpers
- [detection/peak_detection.py](detection/peak_detection.py): spectral peak detection
- [detection/harmonic_analysis.py](detection/harmonic_analysis.py): harmonic matching
- [detection/bpf_detection.py](detection/bpf_detection.py): BPF candidate evaluation
- [estimation/rpm_calculation.py](estimation/rpm_calculation.py): RPM conversion and smoothing
- [estimation/confidence.py](estimation/confidence.py): confidence evaluation
- [processing/pipeline.py](processing/pipeline.py): complete processing pipeline
- [gui/dashboard.py](gui/dashboard.py): Tkinter interface and visualization

## Troubleshooting

### No microphone is detected

- Confirm that the microphone is enabled in Windows Sound settings.
- Close applications that have exclusive microphone ownership.
- Verify the device appears in the **SYSTEM DIAGNOSTICS** page.
- Restart the application after connecting a USB microphone.

### A module cannot be imported

Run commands from the repository root and ensure the virtual environment is active:

```powershell
cd C:\Users\ford\Documents\DroneRPM
.\.venv\Scripts\python.exe -c "import numpy, scipy, matplotlib, sounddevice"
```

### The application starts but does not detect RPM

- Use the motor and propeller in a quiet, controlled environment.
- Confirm that the blade count is correct.
- Verify that the RPM is inside the configured 1,000–20,000 RPM range.
- Calibrate motor-off background noise.
- Inspect the confidence and harmonic count.
- Move the microphone closer without placing it in a dangerous airflow zone.

### The selected RPM or confidence is unstable

- Reduce microphone clipping.
- Reposition or secure the microphone.
- Perform noise calibration in the actual test environment.
- Avoid fan noise, speech, and competing tones near BPF harmonics.
- Real-world acoustic results require reference tachometer validation.
