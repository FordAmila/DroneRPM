import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from acquisition.microphone import Microphone
from processing.pipeline import DroneRPMProcessor


class DroneRPMDashboard:

    # =====================================================
    # COLORS
    # =====================================================

    BG = "#101318"
    PANEL = "#181C23"
    PANEL_2 = "#1E232C"
    TEXT = "#E8EAED"
    MUTED = "#8B949E"
    GRID = "#30363D"
    ACCENT = "#58A6FF"
    GREEN = "#3FB950"
    YELLOW = "#D29922"
    RED = "#F85149"

    # =====================================================
    # INIT
    # =====================================================

    def __init__(
        self,
        root,
        samplerate=44100,
        device=None,
        blade_count=2
    ):

        self.root = root

        self.root.title(
            "DroneRPM-Acoustic"
        )

        self.root.geometry(
            "1280x850"
        )

        self.root.minsize(
            1000,
            700
        )

        self.root.configure(
            bg=self.BG
        )

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.samplerate = samplerate
        self.device = device
        self.blade_count = blade_count

        # -------------------------------------------------
        # Microphone
        # -------------------------------------------------

        self.microphone = Microphone(
            samplerate=samplerate,
            blocksize=4096,
            channels=1,
            device=device
        )

        # -------------------------------------------------
        # Processor
        # -------------------------------------------------

        self.processor = DroneRPMProcessor(
            samplerate=samplerate,
            blade_count=blade_count,
            min_rpm=1000,
            max_rpm=20000,
            n_fft=16384
        )

        self.running = False

        # -------------------------------------------------
        # Style
        # -------------------------------------------------

        self.setup_styles()

        # -------------------------------------------------
        # GUI
        # -------------------------------------------------

        self.create_interface()

    # =====================================================
    # STYLES
    # =====================================================

    def setup_styles(self):

        style = ttk.Style()

        try:
            style.theme_use(
                "clam"
            )
        except Exception:
            pass

        style.configure(
            "Start.TButton",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            padding=(
                18,
                8
            ),
            background=self.GREEN,
            foreground="white",
            borderwidth=0
        )

        style.map(
            "Start.TButton",
            background=[
                (
                    "active",
                    "#56D364"
                )
            ]
        )

        style.configure(
            "Stop.TButton",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            padding=(
                18,
                8
            ),
            background=self.RED,
            foreground="white",
            borderwidth=0
        )

        style.map(
            "Stop.TButton",
            background=[
                (
                    "active",
                    "#FF6B63"
                )
            ]
        )

    # =====================================================
    # MAIN INTERFACE
    # =====================================================

    def create_interface(self):

        # -------------------------------------------------
        # Main shell and navigation
        # -------------------------------------------------

        shell = tk.Frame(self.root, bg=self.BG)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(
            shell,
            bg="#0B0F14",
            width=190,
            highlightthickness=1,
            highlightbackground=self.GRID
        )
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Label(
            sidebar,
            text="DRONERPM",
            font=("Segoe UI", 14, "bold"),
            fg=self.TEXT,
            bg="#0B0F14"
        )
        brand.pack(anchor="w", padx=18, pady=(20, 2))

        brand_subtitle = tk.Label(
            sidebar,
            text="ACOUSTIC PROPULSION",
            font=("Segoe UI", 7, "bold"),
            fg=self.MUTED,
            bg="#0B0F14"
        )
        brand_subtitle.pack(anchor="w", padx=18, pady=(0, 18))

        self.nav_buttons = {}
        sections = [
            ("OVERVIEW", "OVERVIEW"),
            ("LIVE MONITORING", "LIVE"),
            ("SIGNAL ANALYSIS", "ANALYSIS"),
            ("RPM HISTORY", "HISTORY"),
            ("CALIBRATION", "CALIBRATION"),
            ("CONFIGURATION", "CONFIGURATION"),
            ("SYSTEM DIAGNOSTICS", "DIAGNOSTICS"),
            ("ABOUT", "ABOUT"),
        ]

        for label, section in sections:
            button = tk.Button(
                sidebar,
                text=label,
                command=lambda s=section: self.show_section(s),
                bd=0,
                relief="flat",
                cursor="hand2",
                anchor="w",
                padx=18,
                pady=9,
                font=("Segoe UI", 9, "bold"),
                fg=self.MUTED,
                bg="#0B0F14",
                activebackground=self.PANEL,
                activeforeground=self.TEXT
            )
            button.pack(fill="x", pady=1)
            self.nav_buttons[section] = button

        sidebar_footer = tk.Label(
            sidebar,
            text="ENGINEERING MONITOR\nLOCAL SESSION",
            justify="left",
            font=("Segoe UI", 7),
            fg=self.MUTED,
            bg="#0B0F14"
        )
        sidebar_footer.pack(side="bottom", anchor="w", padx=18, pady=16)

        content = tk.Frame(shell, bg=self.BG)
        content.pack(side="left", fill="both", expand=True)

        main = tk.Frame(content, bg=self.BG)
        main.pack(fill="both", expand=True, padx=24, pady=20)
        self.content_frame = content
        self.overview_frame = main

        # -------------------------------------------------
        # HEADER
        # -------------------------------------------------

        header = tk.Frame(
            main,
            bg=self.BG
        )

        header.pack(
            fill="x",
            pady=(0, 18)
        )

        title_frame = tk.Frame(
            header,
            bg=self.BG
        )

        title_frame.pack(
            side="left"
        )

        title = tk.Label(
            title_frame,
            text="DroneRPM",
            font=(
                "Segoe UI",
                25,
                "bold"
            ),
            fg=self.TEXT,
            bg=self.BG
        )

        title.pack(
            anchor="w"
        )

        subtitle = tk.Label(
            title_frame,
            text="ACOUSTIC PROPULSION ANALYSIS",
            font=(
                "Segoe UI",
                9,
                "bold"
            ),
            fg=self.MUTED,
            bg=self.BG
        )

        subtitle.pack(
            anchor="w",
            pady=(2, 0)
        )

        # -------------------------------------------------
        # Header status
        # -------------------------------------------------

        status_container = tk.Frame(
            header,
            bg=self.BG
        )

        status_container.pack(
            side="right"
        )

        self.status_dot = tk.Label(
            status_container,
            text="●",
            font=(
                "Segoe UI",
                14
            ),
            fg=self.MUTED,
            bg=self.BG
        )

        self.status_dot.pack(
            side="left",
            padx=(0, 7)
        )

        self.status_label = tk.Label(
            status_container,
            text="READY",
            font=(
                "Segoe UI",
                10,
                "bold"
            ),
            fg=self.MUTED,
            bg=self.BG
        )

        self.status_label.pack(
            side="left"
        )

        # -------------------------------------------------
        # METRICS
        # -------------------------------------------------

        metrics = tk.Frame(
            main,
            bg=self.BG
        )

        metrics.pack(
            fill="x",
            pady=(0, 16)
        )

        self.rpm_label = self.create_metric(
            metrics,
            "RPM",
            "----",
            primary=True
        )

        self.bpf_label = self.create_metric(
            metrics,
            "BLADE PASSING FREQUENCY",
            "--- Hz"
        )

        self.confidence_label = self.create_metric(
            metrics,
            "CONFIDENCE",
            "-- %"
        )

        self.harmonic_label = self.create_metric(
            metrics,
            "HARMONICS",
            "0 / 6"
        )

        # -------------------------------------------------
        # CONTROLS
        # -------------------------------------------------

        controls = tk.Frame(
            main,
            bg=self.BG
        )

        controls.pack(
            fill="x",
            pady=(0, 15)
        )

        self.start_button = ttk.Button(
            controls,
            text="START MONITORING",
            command=self.start,
            style="Start.TButton"
        )

        self.start_button.pack(
            side="left"
        )

        self.stop_button = ttk.Button(
            controls,
            text="STOP",
            command=self.stop,
            style="Stop.TButton",
            state="disabled"
        )

        self.stop_button.pack(
            side="left",
            padx=8
        )

        config_label = tk.Label(
            controls,
            text=(
                f"MIC  •  {self.samplerate // 1000} kHz"
                f"     •     {self.blade_count}-BLADE PROP"
            ),
            font=(
                "Segoe UI",
                9
            ),
            fg=self.MUTED,
            bg=self.BG
        )

        config_label.pack(
            side="right"
        )

        # -------------------------------------------------
        # VISUALIZATION PANEL
        # -------------------------------------------------

        plot_container = tk.Frame(
            main,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.GRID
        )

        plot_container.pack(
            fill="both",
            expand=True
        )

        # -------------------------------------------------
        # Matplotlib
        # -------------------------------------------------

        self.figure = plt.Figure(
            figsize=(12, 7),
            dpi=100,
            facecolor=self.PANEL
        )

        grid = self.figure.add_gridspec(
            2,
            2,
            height_ratios=[1.45, 1],
            hspace=0.42,
            wspace=0.25
        )

        self.ax_spectrum = self.figure.add_subplot(
            grid[0, :]
        )

        self.ax_waveform = self.figure.add_subplot(
            grid[1, 0]
        )

        self.ax_harmonic = self.figure.add_subplot(
            grid[1, 1]
        )

        self.configure_axes(
            self.ax_spectrum
        )

        self.configure_axes(
            self.ax_waveform
        )

        self.configure_axes(
            self.ax_harmonic
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=plot_container
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        self.draw_initial_plots()

    # =====================================================
    # METRIC CARD
    # =====================================================

    def create_metric(
        self,
        parent,
        title,
        value,
        primary=False
    ):

        frame = tk.Frame(
            parent,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.GRID
        )

        frame.pack(
            side="left",
            fill="both",
            expand=True,
            padx=4
        )

        title_label = tk.Label(
            frame,
            text=title,
            font=(
                "Segoe UI",
                8,
                "bold"
            ),
            fg=self.MUTED,
            bg=self.PANEL
        )

        title_label.pack(
            anchor="w",
            padx=14,
            pady=(11, 0)
        )

        value_label = tk.Label(
            frame,
            text=value,
            font=(
                "Segoe UI",
                24 if primary else 19,
                "bold"
            ),
            fg=self.ACCENT if primary else self.TEXT,
            bg=self.PANEL
        )

        value_label.pack(
            anchor="w",
            padx=14,
            pady=(1, 10)
        )

        return value_label

    # =====================================================
    # AXIS STYLE
    # =====================================================

    def configure_axes(
        self,
        ax
    ):

        ax.set_facecolor(
            self.PANEL
        )

        ax.tick_params(
            colors=self.MUTED,
            labelsize=8
        )

        for spine in ax.spines.values():

            spine.set_color(
                self.GRID
            )

        ax.grid(
            True,
            color=self.GRID,
            alpha=0.45,
            linewidth=0.7
        )

        ax.xaxis.label.set_color(
            self.MUTED
        )

        ax.yaxis.label.set_color(
            self.MUTED
        )

        ax.title.set_color(
            self.TEXT
        )

        ax.title.set_fontsize(
            10
        )

        ax.title.set_fontweight(
            "bold"
        )

    # =====================================================
    # INITIAL PLOTS
    # =====================================================

    def draw_initial_plots(self):

        self.ax_spectrum.set_title(
            "FREQUENCY SPECTRUM",
            loc="left"
        )

        self.ax_spectrum.set_xlabel(
            "Frequency (Hz)",
            fontsize=8
        )

        self.ax_spectrum.set_ylabel(
            "Magnitude",
            fontsize=8
        )

        self.ax_spectrum.set_xlim(
            20,
            3000
        )

        self.ax_waveform.set_title(
            "TIME-DOMAIN WAVEFORM",
            loc="left"
        )

        self.ax_waveform.set_xlabel(
            "Time (s)",
            fontsize=8
        )

        self.ax_waveform.set_ylabel(
            "Amplitude",
            fontsize=8
        )

        self.ax_harmonic.set_title(
            "BPF HARMONIC STRUCTURE",
            loc="left"
        )

        self.ax_harmonic.set_xlabel(
            "Harmonic",
            fontsize=8
        )

        self.ax_harmonic.set_ylabel(
            "Magnitude",
            fontsize=8
        )

        self.canvas.draw_idle()

    # =====================================================
    # START
    # =====================================================

    def start(self):

        if self.running:
            return

        try:

            self.microphone.clear_queue()

            self.processor.reset()

            self.microphone.start()

            self.running = True

            self.start_button.config(
                state="disabled"
            )

            self.stop_button.config(
                state="normal"
            )

            self.set_status(
                "LISTENING",
                self.ACCENT
            )

            self.update()

        except Exception as error:

            self.set_status(
                "ERROR",
                self.RED
            )

            print(
                f"Microphone error: {error}"
            )

    # =====================================================
    # STOP
    # =====================================================

    def stop(self):

        if not self.running:
            return

        self.running = False

        try:
            self.microphone.stop()
        except Exception:
            pass

        self.start_button.config(
            state="normal"
        )

        self.stop_button.config(
            state="disabled"
        )

        self.set_status(
            "READY",
            self.MUTED
        )

    # =====================================================
    # STATUS
    # =====================================================

    def set_status(
        self,
        text,
        color
    ):

        self.status_label.config(
            text=text,
            fg=color
        )

        self.status_dot.config(
            fg=color
        )

    def show_section(self, section):
        """Switch between the visible dashboard workspaces."""
        for name, button in self.nav_buttons.items():
            if name == section:
                button.config(
                    fg=self.ACCENT,
                    bg=self.PANEL
                )
            else:
                button.config(
                    fg=self.MUTED,
                    bg="#0B0F14"
                )

        if section == "OVERVIEW":
            if hasattr(self, "section_frame") and self.section_frame.winfo_exists():
                self.section_frame.pack_forget()
            self.overview_frame.pack(
                fill="both",
                expand=True,
                padx=24,
                pady=20
            )
            return

        if section in ("LIVE", "ANALYSIS", "HISTORY"):
            if hasattr(self, "section_frame") and self.section_frame.winfo_exists():
                self.section_frame.pack_forget()
            self.overview_frame.pack(
                fill="both",
                expand=True,
                padx=24,
                pady=20
            )
            if section == "LIVE":
                self.set_status("LIVE MONITOR", self.ACCENT)
            elif section == "ANALYSIS":
                self.set_status("SIGNAL ANALYSIS", self.ACCENT)
            else:
                self.set_status("RPM HISTORY", self.ACCENT)
            return

        self.overview_frame.pack_forget()

        if not hasattr(self, "section_frame"):
            self.section_frame = tk.Frame(
                self.content_frame,
                bg=self.BG
            )

        self.section_frame.pack(
            fill="both",
            expand=True,
            padx=24,
            pady=20
        )

        for child in self.section_frame.winfo_children():
            child.destroy()

        title = tk.Label(
            self.section_frame,
            text=section,
            font=("Segoe UI", 22, "bold"),
            fg=self.TEXT,
            bg=self.BG
        )
        title.pack(anchor="w", pady=(4, 18))

        if section == "CALIBRATION":
            self.build_calibration_page()
        elif section == "CONFIGURATION":
            self.build_configuration_page()
        elif section == "DIAGNOSTICS":
            self.build_diagnostics_page()
        elif section == "ABOUT":
            self.build_about_page()

    def build_calibration_page(self):
        panel = tk.Frame(
            self.section_frame,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.GRID
        )
        panel.pack(fill="x", padx=0, pady=8)

        tk.Label(
            panel,
            text="NOISE CALIBRATION",
            font=("Segoe UI", 11, "bold"),
            fg=self.ACCENT,
            bg=self.PANEL
        ).pack(anchor="w", padx=18, pady=(14, 6))

        tk.Label(
            panel,
            text="Turn the motor OFF. Then capture five seconds of ambient microphone audio.",
            font=("Segoe UI", 10),
            fg=self.TEXT,
            bg=self.PANEL
        ).pack(anchor="w", padx=18)

        self.calibration_status = tk.Label(
            panel,
            text="Noise profile: NOT CALIBRATED",
            font=("Segoe UI", 10, "bold"),
            fg=self.YELLOW,
            bg=self.PANEL
        )
        self.calibration_status.pack(anchor="w", padx=18, pady=(12, 12))

        ttk.Button(
            panel,
            text="CALIBRATE NOISE - 5 SEC",
            command=self.start_noise_calibration,
            style="Start.TButton"
        ).pack(anchor="w", padx=18, pady=(0, 18))

    def start_noise_calibration(self):
        if self.running:
            self.calibration_status.config(
                text="Stop monitoring before calibrating background noise.",
                fg=self.YELLOW
            )
            return

        self.microphone.clear_queue()
        try:
            self.microphone.start()
        except Exception as error:
            self.calibration_status.config(
                text=f"Calibration failed: {error}",
                fg=self.RED
            )
            return

        self.calibration_status.config(
            text="Calibrating... 5 seconds",
            fg=self.ACCENT
        )
        self.calibration_samples = []
        self.collect_calibration_audio()

    def collect_calibration_audio(self):
        if not hasattr(self, "calibration_samples"):
            return

        elapsed = getattr(self, "calibration_elapsed", 0)
        audio = self.microphone.get_audio()
        if len(audio):
            self.calibration_samples.append(audio)

        elapsed += 1
        self.calibration_elapsed = elapsed

        if elapsed < 5:
            self.calibration_status.config(
                text=f"Calibrating... {5 - elapsed} seconds",
                fg=self.ACCENT
            )
            self.root.after(1000, self.collect_calibration_audio)
            return

        try:
            self.microphone.stop()
        except Exception:
            pass

        if not self.calibration_samples:
            self.calibration_status.config(
                text="Calibration failed: no microphone audio received.",
                fg=self.RED
            )
            self.calibration_elapsed = 0
            return

        combined = np.concatenate(self.calibration_samples)
        success = self.processor.calibrate_noise(combined)
        self.calibration_samples = []
        self.calibration_elapsed = 0

        if success:
            self.calibration_status.config(
                text="Noise profile: CALIBRATED",
                fg=self.GREEN
            )
        else:
            self.calibration_status.config(
                text="Calibration failed: insufficient calibration audio.",
                fg=self.RED
            )

    def build_configuration_page(self):
        panel = tk.Frame(
            self.section_frame,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.GRID
        )
        panel.pack(fill="x")

        values = [
            ("Blade count", str(self.blade_count)),
            ("Minimum RPM", str(self.processor.min_rpm)),
            ("Maximum RPM", str(self.processor.max_rpm)),
            ("Sampling rate", str(self.samplerate)),
            ("FFT size", str(self.processor.n_fft)),
        ]

        for label, value in values:
            row = tk.Frame(panel, bg=self.PANEL)
            row.pack(fill="x", padx=18, pady=7)
            tk.Label(
                row,
                text=label,
                width=24,
                anchor="w",
                fg=self.TEXT,
                bg=self.PANEL
            ).pack(side="left")
            tk.Label(
                row,
                text=value,
                anchor="w",
                fg=self.ACCENT,
                bg=self.PANEL
            ).pack(side="left")

    def build_diagnostics_page(self):
        diagnostics = (
            self.microphone.get_diagnostics()
            if hasattr(self, "microphone")
            else {}
        )

        panel = tk.Frame(
            self.section_frame,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.GRID
        )
        panel.pack(fill="x")

        rows = [
            ("Audio device", diagnostics.get("device") or "Auto-select"),
            ("Sampling rate", f"{diagnostics.get('samplerate', self.samplerate)} Hz"),
            ("Input channels", str(diagnostics.get("channels", 1))),
            ("Audio buffer", str(diagnostics.get("buffer_size", 0))),
            ("Overflow count", str(diagnostics.get("overflow_count", 0))),
            ("RMS level", f"{diagnostics.get('rms', 0.0):.4f}"),
            ("Peak level", f"{diagnostics.get('peak', 0.0):.4f}"),
            ("Valid detections", str(self.processor.valid_detection_count)),
            ("Rejected detections", str(self.processor.rejected_detection_count)),
            ("Noise profile", "CALIBRATED" if self.processor.noise_profile is not None else "NOT CALIBRATED"),
        ]

        for label, value in rows:
            row = tk.Frame(panel, bg=self.PANEL)
            row.pack(fill="x", padx=18, pady=5)
            tk.Label(
                row,
                text=label,
                width=24,
                anchor="w",
                fg=self.MUTED,
                bg=self.PANEL
            ).pack(side="left")
            tk.Label(
                row,
                text=value,
                anchor="w",
                fg=self.TEXT,
                bg=self.PANEL
            ).pack(side="left")

    def build_about_page(self):
        tk.Label(
            self.section_frame,
            text="DRONERPM  |  Acoustic Propulsion Analysis System",
            font=("Segoe UI", 12, "bold"),
            fg=self.TEXT,
            bg=self.BG
        ).pack(anchor="w")

    # =====================================================
    # PROCESSING
    # =====================================================

    def update(self):

        if not self.running:
            return

        try:

            audio = self.microphone.get_audio()

            if audio is not None:

                result = self.processor.process(
                    audio
                )

                self.update_metrics(
                    result
                )

                self.update_plots(
                    result
                )

        except Exception as error:

            self.set_status(
                "PROCESSING ERROR",
                self.RED
            )

            print(
                f"Processing error: {error}"
            )

        self.root.after(
            100,
            self.update
        )

    # =====================================================
    # METRICS
    # =====================================================

    def update_metrics(
        self,
        result
    ):

        rpm = result.get(
            "rpm"
        )

        bpf = result.get(
            "bpf"
        )

        confidence = result.get(
            "confidence",
            0
        )

        harmonics = result.get(
            "detected_harmonics",
            0
        )

        # -------------------------------------------------
        # RPM
        # -------------------------------------------------

        if rpm is None:

            self.rpm_label.config(
                text="----"
            )

        else:

            self.rpm_label.config(
                text=f"{rpm:,.0f}"
            )

        # -------------------------------------------------
        # BPF
        # -------------------------------------------------

        if bpf is None:

            self.bpf_label.config(
                text="--- Hz"
            )

        else:

            self.bpf_label.config(
                text=f"{bpf:.1f} Hz"
            )

        # -------------------------------------------------
        # Confidence
        # -------------------------------------------------

        self.confidence_label.config(
            text=f"{confidence:.0f}%"
        )

        # -------------------------------------------------
        # Harmonics
        # -------------------------------------------------

        self.harmonic_label.config(
            text=f"{harmonics} / 6"
        )

        # -------------------------------------------------
        # Status
        # -------------------------------------------------

        if confidence >= 80:

            self.set_status(
                "HIGH CONFIDENCE",
                self.GREEN
            )

        elif confidence >= 60:

            self.set_status(
                "GOOD SIGNAL",
                self.GREEN
            )

        elif confidence >= 40:

            self.set_status(
                "MODERATE SIGNAL",
                self.YELLOW
            )

        elif rpm is not None:

            self.set_status(
                "LOW CONFIDENCE",
                self.YELLOW
            )

        else:

            self.set_status(
                "LISTENING",
                self.MUTED
            )

    # =====================================================
    # PLOTS
    # =====================================================

    def update_plots(
        self,
        result
    ):

        waveform = result.get(
            "waveform"
        )

        frequencies = result.get(
            "frequencies"
        )

        magnitude = result.get(
            "magnitude"
        )

        peaks = result.get(
            "peaks",
            []
        )

        bpf = result.get(
            "bpf"
        )

        # =================================================
        # SPECTRUM
        # =================================================

        self.ax_spectrum.clear()

        self.configure_axes(
            self.ax_spectrum
        )

        self.ax_spectrum.set_title(
            "FREQUENCY SPECTRUM",
            loc="left"
        )

        if (
            frequencies is not None
            and magnitude is not None
            and len(frequencies) > 0
        ):

            self.ax_spectrum.plot(
                frequencies,
                magnitude,
                linewidth=1.3,
                color=self.ACCENT
            )

        # -------------------------------------------------
        # Peaks
        # -------------------------------------------------

        if peaks:

            peak_freqs = [
                peak["frequency"]
                for peak in peaks
            ]

            peak_mags = [
                peak["magnitude"]
                for peak in peaks
            ]

            self.ax_spectrum.scatter(
                peak_freqs,
                peak_mags,
                s=18,
                color=self.YELLOW,
                zorder=5
            )

        # -------------------------------------------------
        # BPF
        # -------------------------------------------------

        if bpf is not None:

            self.ax_spectrum.axvline(
                bpf,
                linestyle="--",
                linewidth=1.5,
                color=self.GREEN
            )

            ymax = (
                self.ax_spectrum.get_ylim()[1]
            )

            self.ax_spectrum.text(
                bpf,
                ymax * 0.85,
                f" BPF {bpf:.1f} Hz",
                color=self.GREEN,
                fontsize=8,
                fontweight="bold"
            )

        self.ax_spectrum.set_xlim(
            20,
            3000
        )

        self.ax_spectrum.set_xlabel(
            "Frequency (Hz)",
            fontsize=8
        )

        self.ax_spectrum.set_ylabel(
            "Magnitude",
            fontsize=8
        )

        # =================================================
        # WAVEFORM
        # =================================================

        self.ax_waveform.clear()

        self.configure_axes(
            self.ax_waveform
        )

        self.ax_waveform.set_title(
            "TIME-DOMAIN WAVEFORM",
            loc="left"
        )

        if (
            waveform is not None
            and len(waveform) > 0
        ):

            max_samples = min(
                len(waveform),
                self.samplerate
            )

            time = (
                np.arange(
                    max_samples
                )
                /
                self.samplerate
            )

            self.ax_waveform.plot(
                time,
                waveform[:max_samples],
                linewidth=0.8,
                color=self.ACCENT
            )

        self.ax_waveform.set_xlabel(
            "Time (s)",
            fontsize=8
        )

        self.ax_waveform.set_ylabel(
            "Amplitude",
            fontsize=8
        )

        # =================================================
        # HARMONICS
        # =================================================

        self.ax_harmonic.clear()

        self.configure_axes(
            self.ax_harmonic
        )

        self.ax_harmonic.set_title(
            "BPF HARMONIC STRUCTURE",
            loc="left"
        )

        if bpf is not None:

            harmonic_numbers = np.arange(
                1,
                7
            )

            harmonic_frequencies = (
                bpf *
                harmonic_numbers
            )

            harmonic_amplitudes = []

            for harmonic_frequency in (
                harmonic_frequencies
            ):

                amplitude = 0.0

                if peaks:

                    nearest = min(
                        peaks,
                        key=lambda peak:
                        abs(
                            peak["frequency"]
                            -
                            harmonic_frequency
                        )
                    )

                    error = abs(
                        nearest["frequency"]
                        -
                        harmonic_frequency
                    )

                    tolerance = max(
                        harmonic_frequency * 0.04,
                        8
                    )

                    if error <= tolerance:

                        amplitude = (
                            nearest["magnitude"]
                        )

                harmonic_amplitudes.append(
                    amplitude
                )

            self.ax_harmonic.bar(
                harmonic_numbers,
                harmonic_amplitudes,
                color=self.ACCENT,
                width=0.65
            )

            self.ax_harmonic.set_xticks(
                harmonic_numbers
            )

            self.ax_harmonic.set_xticklabels(
                [
                    f"{n}×"
                    for n in harmonic_numbers
                ]
            )

        self.ax_harmonic.set_xlabel(
            "Harmonic",
            fontsize=8
        )

        self.ax_harmonic.set_ylabel(
            "Magnitude",
            fontsize=8
        )

        self.canvas.draw_idle()

    # =====================================================
    # CLOSE
    # =====================================================

    def close(self):

        self.running = False

        try:

            self.microphone.stop()

        except Exception:

            pass

        self.root.destroy()


# =========================================================
# RUN DASHBOARD
# =========================================================

def run_dashboard():

    root = tk.Tk()

    app = DroneRPMDashboard(
        root,
        samplerate=44100,
        device=None,
        blade_count=2
    )

    root.mainloop()