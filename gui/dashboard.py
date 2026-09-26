import tkinter as tk
from tkinter import ttk
import numpy as np
import time
import csv
import os

from processing.filtering import bandpass_filter, mains_notch_filter
from processing.noise_reduction import (
    AdaptiveNoiseSuppressor,
    normalize_signal
)

from processing.fft_analysis import compute_fft

from detection.bpf_detection import detect_bpf

from estimation.rpm_calculation import calculate_rpm

from estimation.confidence import (
    calculate_snr,
    calculate_confidence
)

from gui.waveform import WaveformPlot
from gui.spectrum import SpectrumPlot
from gui.waterfall import WaterfallPlot
from gui.telemetry import TelemetryPlot


class Dashboard:

    def __init__(self, root, microphone):

        self.root = root
        self.microphone = microphone

        self.running = False

        self.last_rpm = None
        self.smoothed_rpm = None

        self.sample_rate = microphone.sample_rate
        self.noise_suppressor = AdaptiveNoiseSuppressor()

        self.create_gui()

    def create_gui(self):
        self.root.title("DroneRPM | Acoustic Analysis")
        self.root.geometry("1180x820")
        self.root.minsize(980, 680)

        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        self.root.configure(background="#111820")
        style.configure(".", background="#111820", foreground="#DCE5E8", font=("Segoe UI", 9))
        style.configure("TFrame", background="#111820")
        style.configure("Panel.TFrame", background="#1B262E")
        style.configure("TLabel", background="#111820", foreground="#DCE5E8")
        style.configure("Muted.TLabel", background="#1B262E", foreground="#94A5A9")
        style.configure("Value.TLabel", background="#1B262E", foreground="#67E8C1", font=("Segoe UI Semibold", 16))
        style.configure("Title.TLabel", background="#111820", foreground="#F3F7F5", font=("Segoe UI Semibold", 18))
        style.configure("TLabelFrame", background="#1B262E", foreground="#AFC1C3", bordercolor="#34434A")
        style.configure("TLabelFrame.Label", background="#1B262E", foreground="#67E8C1", font=("Segoe UI Semibold", 9))
        style.configure("TButton", background="#26363D", foreground="#EAF2EF", padding=(10, 6), bordercolor="#405159")
        style.map("TButton", background=[("active", "#344850"), ("disabled", "#202B30")])
        style.configure("TEntry", fieldbackground="#25333A", foreground="#EAF2EF", insertcolor="#EAF2EF")
        style.configure("TCombobox", fieldbackground="#25333A", foreground="#EAF2EF", arrowcolor="#67E8C1")
        style.configure("Accent.TButton", background="#087F69", foreground="#FFFFFF", padding=(12, 7))
        style.map("Accent.TButton", background=[("active", "#0A9A7F")])
        style.configure("TCheckbutton", background="#1B262E", foreground="#DCE5E8")
        style.configure("TScale", background="#1B262E", troughcolor="#34434A")
        style.configure("TNotebook", background="#111820", bordercolor="#34434A")
        style.configure("TNotebook.Tab", background="#1B262E", foreground="#AFC1C3", padding=(14, 8))
        style.map("TNotebook.Tab", background=[("selected", "#087F69")], foreground=[("selected", "#FFFFFF")])

        shell = ttk.Frame(self.root, padding=(16, 12))
        shell.pack(fill="both", expand=True)

        heading = ttk.Frame(shell)
        heading.pack(fill="x", pady=(0, 10))
        ttk.Label(heading, text="DRONERPM", style="Title.TLabel").pack(side="left")
        ttk.Label(heading, text="ACOUSTIC ROTOR ANALYSIS", foreground="#94A5A9").pack(side="left", padx=14, pady=(7, 0))

        controls = ttk.LabelFrame(shell, text="Acquisition & Processing", padding=(12, 8))
        controls.pack(fill="x", pady=(0, 10))
        controls.columnconfigure(8, weight=1)

        ttk.Label(controls, text="Blades").grid(row=0, column=0, sticky="w")
        self.blade_var = tk.IntVar(value=2)
        ttk.Combobox(controls, textvariable=self.blade_var, values=[2, 3, 4], width=5, state="readonly").grid(row=0, column=1, padx=(6, 16))
        ttk.Label(controls, text="RPM range").grid(row=0, column=2, sticky="w")
        self.min_rpm_var = tk.IntVar(value=1000)
        self.max_rpm_var = tk.IntVar(value=20000)
        ttk.Entry(controls, textvariable=self.min_rpm_var, width=8).grid(row=0, column=3, padx=(6, 4))
        ttk.Label(controls, text="to").grid(row=0, column=4)
        ttk.Entry(controls, textvariable=self.max_rpm_var, width=8).grid(row=0, column=5, padx=(4, 16))
        ttk.Label(controls, text="Noise reduction").grid(row=0, column=6, sticky="w")
        self.noise_mode_var = tk.StringVar(value="Spectral")
        noise_mode_box = ttk.Combobox(controls, textvariable=self.noise_mode_var, values=["Spectral", "Wiener", "Off"], width=10, state="readonly")
        noise_mode_box.grid(row=0, column=7, padx=(6, 10))
        noise_mode_box.bind("<<ComboboxSelected>>", self.set_noise_mode)

        ttk.Label(controls, text="Band-pass").grid(row=1, column=0, sticky="w", pady=(9, 0))
        self.filter_var = tk.StringVar(value="Drone (80-3000 Hz)")
        filter_box = ttk.Combobox(controls, textvariable=self.filter_var, values=["Drone (80-3000 Hz)", "Wide (40-8000 Hz)", "Voice (120-4000 Hz)"], width=20, state="readonly")
        filter_box.grid(row=1, column=1, columnspan=2, sticky="w", padx=(6, 16), pady=(9, 0))
        self.mains_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="50/60 Hz hum", variable=self.mains_var).grid(row=1, column=3, columnspan=2, sticky="w", pady=(9, 0))
        ttk.Label(controls, text="Strength").grid(row=1, column=5, sticky="e", pady=(9, 0))
        self.strength_var = tk.DoubleVar(value=0.8)
        ttk.Scale(controls, from_=0.0, to=2.0, variable=self.strength_var, command=self.set_noise_strength, length=120).grid(row=1, column=6, columnspan=2, sticky="w", padx=(6, 8), pady=(9, 0))
        self.strength_label = ttk.Label(controls, text="0.8", width=4)
        self.strength_label.grid(row=1, column=8, sticky="w", pady=(9, 0))

        actions = ttk.Frame(controls, style="Panel.TFrame")
        actions.grid(row=2, column=0, columnspan=10, sticky="e", pady=(10, 0))
        self.start_button = ttk.Button(actions, text="Start", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left", padx=3)
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=3)
        self.calibrate_button = ttk.Button(actions, text="Calibrate noise", command=self.start_calibration)
        self.calibrate_button.pack(side="left", padx=3)
        self.reset_profile_button = ttk.Button(actions, text="Reset profile", command=self.reset_noise_profile)
        self.reset_profile_button.pack(side="left", padx=3)

        info_frame = ttk.Frame(shell)
        info_frame.pack(fill="x", pady=(0, 10))
        self.rpm_label = self.create_value(info_frame, "ROTOR SPEED", "----", 0)
        self.bpf_label = self.create_value(info_frame, "BLADE-PASS", "----", 1)
        self.snr_label = self.create_value(info_frame, "SIGNAL / NOISE", "----", 2)
        self.confidence_label = self.create_value(info_frame, "CONFIDENCE", "----", 3)
        self.status_label = self.create_value(info_frame, "STATE", "STOPPED", 4)

        self.views = ttk.Notebook(shell)
        self.views.pack(fill="both", expand=True)
        waveform_frame = ttk.Frame(self.views, padding=5)
        spectrum_frame = ttk.Frame(self.views, padding=5)
        waterfall_frame = ttk.Frame(self.views, padding=5)
        telemetry_frame = ttk.Frame(self.views, padding=5)
        self.views.add(spectrum_frame, text="Spectrum")
        self.views.add(waveform_frame, text="Waveform")
        self.views.add(waterfall_frame, text="Waterfall")
        self.views.add(telemetry_frame, text="RPM history")

        self.waveform = WaveformPlot(waveform_frame)
        self.waveform.set_show_raw(True)

        plot_controls = ttk.Frame(spectrum_frame)
        plot_controls.pack(fill="x", padx=4, pady=(0, 4))
        self.spectrum = SpectrumPlot(spectrum_frame)
        self.plot_harmonics_var = tk.BooleanVar(value=True)
        self.plot_noise_var = tk.BooleanVar(value=True)
        self.plot_peak_var = tk.BooleanVar(value=True)
        self.plot_log_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(plot_controls, text="Harmonics", variable=self.plot_harmonics_var, command=lambda: self.spectrum.set_show_harmonics(self.plot_harmonics_var.get())).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(plot_controls, text="Noise floor", variable=self.plot_noise_var, command=lambda: self.spectrum.set_show_noise_floor(self.plot_noise_var.get())).pack(side="left", padx=12)
        ttk.Checkbutton(plot_controls, text="Peak hold", variable=self.plot_peak_var, command=lambda: self.spectrum.set_show_peak_hold(self.plot_peak_var.get())).pack(side="left", padx=12)
        ttk.Checkbutton(plot_controls, text="Log frequency", variable=self.plot_log_var, command=lambda: self.spectrum.set_log_frequency(self.plot_log_var.get())).pack(side="left", padx=12)
        self.waterfall = WaterfallPlot(waterfall_frame)
        self.telemetry = TelemetryPlot(telemetry_frame)

        self.footer = ttk.Label(shell, text="Ready", style="Muted.TLabel", anchor="w")
        self.footer.pack(fill="x", pady=(8, 0))

    def create_value(
        self,
        parent,
        title,
        value,
        column
    ):

        frame = ttk.Frame(
            parent,
            padding=(9, 5),
            style="Panel.TFrame"
        )

        frame.grid(
            row=0,
            column=column,
            sticky="ew"
        )

        parent.columnconfigure(
            column,
            weight=1
        )

        ttk.Label(
            frame,
            text=title,
            style="Muted.TLabel"
        ).pack()

        label = ttk.Label(
            frame,
            text=value,
            style="Value.TLabel"
        )

        label.pack()

        return label

    def set_noise_mode(self, _event=None):
        modes = {
            "Spectral": "spectral_subtraction",
            "Wiener": "wiener",
            "Off": "bypass"
        }
        self.noise_suppressor.set_mode(modes[self.noise_mode_var.get()])

    def set_noise_strength(self, value):
        strength = float(value)
        self.noise_suppressor.set_strength(strength)
        self.strength_label.config(text=f"{strength:.1f}")

    def start_calibration(self):
        self.noise_suppressor.start_calibration()
        self.footer.config(text="Capturing ambient noise; keep the area around the microphone quiet")

    def reset_noise_profile(self):
        self.noise_suppressor.reset_profile()
        self.footer.config(text="Noise profile cleared")

    def filter_cutoffs(self):
        presets = {
            "Drone (80-3000 Hz)": (80, 3000),
            "Wide (40-8000 Hz)": (40, 8000),
            "Voice (120-4000 Hz)": (120, 4000)
        }
        return presets.get(self.filter_var.get(), (80, 3000))

    def start(self):

        try:

            self.min_rpm_var.get()
            self.max_rpm_var.get()

        except tk.TclError:

            self.footer.config(
                text="Invalid RPM range"
            )

            return

        self.running = True

        self.last_rpm = None
        self.smoothed_rpm = None

        self.microphone.clear_queue()

        self.microphone.start()

        self.start_button.config(
            state="disabled"
        )

        self.stop_button.config(
            state="normal"
        )

        self.status_label.config(
            text="LISTENING"
        )

        self.footer.config(
            text="Microphone active"
        )

        self.process_audio()

    def stop(self):

        self.running = False

        self.microphone.stop()

        self.start_button.config(
            state="normal"
        )

        self.stop_button.config(
            state="disabled"
        )

        self.status_label.config(
            text="STOPPED"
        )

        self.footer.config(
            text="Microphone stopped"
        )

    def process_audio(self):

        if not self.running:
            return

        audio = self.microphone.get_audio()

        if audio is not None:

            self.analyze(audio)

        self.root.after(
            40,
            self.process_audio
        )

    def analyze(self, audio):

        # ==========================
        # PREPROCESSING
        # ==========================

        low_cut, high_cut = self.filter_cutoffs()
        filtered = bandpass_filter(
            audio,
            self.sample_rate,
            low_cut=low_cut,
            high_cut=min(high_cut, self.sample_rate * 0.48),
            zero_phase=True
        )

        if self.mains_var.get():
            filtered = mains_notch_filter(filtered, self.sample_rate, mains_freq=50, num_harmonics=3)
            filtered = mains_notch_filter(filtered, self.sample_rate, mains_freq=60, num_harmonics=3)

        was_calibrating = self.noise_suppressor.is_calibrating
        cleaned = self.noise_suppressor.process(filtered)
        if was_calibrating and self.noise_suppressor.is_calibrating:
            self.footer.config(text=f"Capturing ambient noise ({len(self.noise_suppressor._calib_frames)}/15)")
        elif was_calibrating:
            self.footer.config(text="Ambient noise profile ready")

        cleaned_peak = float(max(np.max(np.abs(cleaned)), 1e-12))
        cleaned = normalize_signal(
            cleaned
        )

        # ==========================
        # FFT
        # ==========================

        frequencies, magnitude = compute_fft(
            cleaned,
            self.sample_rate
        )

        if len(frequencies) == 0:
            return

        # ==========================
        # BPF DETECTION
        # ==========================

        try:

            min_rpm = self.min_rpm_var.get()
            max_rpm = self.max_rpm_var.get()
            blade_count = self.blade_var.get()

        except tk.TclError:

            return

        detection = detect_bpf(
            frequencies,
            magnitude,
            min_rpm=min_rpm,
            max_rpm=max_rpm,
            blade_count=blade_count
        )

        bpf = None
        rpm = None
        snr = 0
        confidence = 0

        if detection is not None:

            bpf = detection["bpf"]

            rpm = calculate_rpm(
                bpf,
                blade_count
            )

            snr = calculate_snr(
                magnitude,
                frequencies,
                bpf
            )

            confidence = calculate_confidence(
                snr,
                detection["score"]
            )

        # ==========================
        # RPM SMOOTHING
        # ==========================

        if rpm is not None:

            if self.smoothed_rpm is None:

                self.smoothed_rpm = rpm

            else:

                alpha = 0.25

                self.smoothed_rpm = (
                    alpha * rpm +
                    (1 - alpha) *
                    self.smoothed_rpm
                )

            self.last_rpm = self.smoothed_rpm

        # ==========================
        # UPDATE GUI
        # ==========================

        self.waveform.update(
            cleaned,
            self.sample_rate,
            raw_signal=normalize_signal(audio)
        )

        self.spectrum.update(
            frequencies,
            magnitude,
            bpf,
            harmonics=detection.get("harmonics") if detection else None,
            noise_floor=self.noise_floor_for_plot(len(audio), cleaned_peak),
            search_range=detection.get("search_range") if detection else None,
            rpm=self.last_rpm
        )
        self.waterfall.update(frequencies, magnitude)
        self.telemetry.update(self.last_rpm if rpm is not None else None, confidence)

        if self.last_rpm is not None:

            self.rpm_label.config(
                text=f"{self.last_rpm:.0f}"
            )

        else:

            self.rpm_label.config(
                text="----"
            )

        if bpf is not None:

            self.bpf_label.config(
                text=f"{bpf:.1f} Hz"
            )

            self.snr_label.config(
                text=f"{snr:.1f} dB"
            )

            self.confidence_label.config(
                text=f"{confidence:.0f}%"
            )

            if confidence >= 70:

                self.status_label.config(
                    text="RPM DETECTED"
                )

            elif confidence >= 40:

                self.status_label.config(
                    text="LOW CONFIDENCE"
                )

            else:

                self.status_label.config(
                    text="UNCERTAIN"
                )

        else:

            self.bpf_label.config(
                text="----"
            )

            self.snr_label.config(
                text="----"
            )

            self.confidence_label.config(
                text="----"
            )

            self.status_label.config(
                text="NO SIGNAL"
            )

    def noise_floor_for_plot(self, signal_length, normalization_peak):
        profile = self.noise_suppressor.profile.noise_magnitude
        expected_bins = signal_length // 2 + 1
        if profile is None or len(profile) != expected_bins:
            return None

        noise_floor = profile / (signal_length * normalization_peak)
        if len(noise_floor) > 2:
            noise_floor = noise_floor.copy()
            noise_floor[1:-1] *= 2.0
        return noise_floor.astype("float32")