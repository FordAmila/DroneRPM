import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from acquisition.microphone import Microphone
from processing.pipeline import DroneRPMProcessor


class DroneRPMDashboard:
    BG = "#0B0F14"
    SIDEBAR = "#10151D"
    PANEL = "#151C26"
    PANEL_2 = "#1B2430"
    TEXT = "#F1F5F9"
    MUTED = "#94A3B8"
    BORDER = "#283444"
    GRID = "#283444"
    ACCENT = "#42A5F5"
    CYAN = "#22D3EE"
    GREEN = "#22C55E"
    YELLOW = "#F59E0B"
    RED = "#EF4444"

    def __init__(self, root, samplerate=44100, device=None, blade_count=2):
        self.root = root
        self.root.title("DroneRPM - Acoustic Propulsion Analysis")
        self.root.geometry("1280x850")
        self.root.minsize(1000, 700)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.samplerate = samplerate
        self.device = device
        self.blade_count = blade_count
        self.running = False
        self.calibrating = False
        self.last_result = {
            "rpm": None,
            "bpf": None,
            "confidence": 0.0,
            "detected_harmonics": 0,
            "harmonics": [],
        }
        self.rpm_history = []
        self.rpm_history_time = []

        self.microphone = Microphone(
            samplerate=samplerate,
            blocksize=4096,
            channels=1,
            device=device
        )
        self.processor = DroneRPMProcessor(
            samplerate=samplerate,
            blade_count=blade_count,
            min_rpm=1000,
            max_rpm=20000,
            n_fft=16384
        )

        self.setup_styles()
        self.create_interface()

    def setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(16, 8),
            background=self.GREEN,
            foreground="#07130B",
            borderwidth=0
        )
        style.map("Primary.TButton", background=[("active", "#34D399"), ("disabled", "#334155")])

        style.configure(
            "Danger.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(16, 8),
            background=self.RED,
            foreground="#FFFFFF",
            borderwidth=0
        )
        style.map("Danger.TButton", background=[("active", "#F87171"), ("disabled", "#334155")])

        style.configure(
            "IdleStop.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(16, 8),
            background="#1E293B",
            foreground="#94A3B8",
            borderwidth=0
        )
        style.map(
            "IdleStop.TButton",
            background=[("active", "#334155"), ("disabled", "#1E293B")],
            foreground=[("disabled", "#94A3B8")]
        )

        style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(16, 8),
            background=self.PANEL_2,
            foreground=self.TEXT,
            borderwidth=1,
            relief="flat"
        )
        style.map("Secondary.TButton", background=[("active", "#26354A")])

    def create_interface(self):
        shell = tk.Frame(self.root, bg=self.BG)
        shell.pack(fill="both", expand=True)

        self.sidebar = tk.Frame(
            shell,
            bg=self.SIDEBAR,
            width=205,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        logo = tk.Frame(self.sidebar, bg=self.SIDEBAR)
        logo.pack(fill="x", padx=18, pady=(18, 20))
        tk.Label(
            logo,
            text="DRONERPM",
            font=("Segoe UI", 15, "bold"),
            fg=self.TEXT,
            bg=self.SIDEBAR
        ).pack(anchor="w")
        tk.Label(
            logo,
            text="ACOUSTIC PROPULSION",
            font=("Segoe UI", 7, "bold"),
            fg=self.MUTED,
            bg=self.SIDEBAR
        ).pack(anchor="w", pady=(2, 0))

        self.nav_buttons = {}
        navigation = [
            ("OVERVIEW", "OVERVIEW"),
            ("LIVE MONITORING", "LIVE"),
            ("SIGNAL ANALYSIS", "ANALYSIS"),
            ("RPM HISTORY", "HISTORY"),
            ("CALIBRATION", "CALIBRATION"),
            ("CONFIGURATION", "CONFIGURATION"),
            ("SYSTEM DIAGNOSTICS", "DIAGNOSTICS"),
            ("ABOUT", "ABOUT"),
        ]

        for label, key in navigation:
            button = tk.Button(
                self.sidebar,
                text=label,
                command=lambda k=key: self.show_section(k),
                bd=0,
                relief="flat",
                anchor="w",
                padx=18,
                pady=10,
                cursor="hand2",
                font=("Segoe UI", 9, "bold"),
                fg=self.MUTED,
                bg=self.SIDEBAR,
                activeforeground=self.TEXT,
                activebackground=self.PANEL_2
            )
            button.pack(fill="x", pady=1)
            self.nav_buttons[key] = button

        footer = tk.Frame(self.sidebar, bg=self.SIDEBAR)
        footer.pack(side="bottom", fill="x", padx=18, pady=16)
        tk.Label(
            footer,
            text="SYSTEM STATUS",
            font=("Segoe UI", 7, "bold"),
            fg=self.MUTED,
            bg=self.SIDEBAR
        ).pack(anchor="w")
        self.sidebar_status = tk.Label(
            footer,
            text="LOCAL / READY",
            font=("Segoe UI", 8, "bold"),
            fg=self.GREEN,
            bg=self.SIDEBAR
        )
        self.sidebar_status.pack(anchor="w", pady=(4, 10))
        tk.Label(
            footer,
            text="Version 1.0",
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.SIDEBAR
        ).pack(anchor="w")

        content = tk.Frame(shell, bg=self.BG)
        content.pack(side="left", fill="both", expand=True)
        self.content_frame = content

        header = tk.Frame(
            content,
            bg=self.BG,
            height=78,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        header.pack(fill="x")
        header.pack_propagate(False)

        title_group = tk.Frame(header, bg=self.BG)
        title_group.pack(side="left", padx=24, pady=15)
        tk.Label(
            title_group,
            text="DroneRPM",
            font=("Segoe UI", 21, "bold"),
            fg=self.TEXT,
            bg=self.BG
        ).pack(anchor="w")
        tk.Label(
            title_group,
            text="ACOUSTIC PROPULSION ANALYSIS",
            font=("Segoe UI", 8, "bold"),
            fg=self.MUTED,
            bg=self.BG
        ).pack(anchor="w", pady=(1, 0))

        header_right = tk.Frame(header, bg=self.BG)
        header_right.pack(side="right", padx=24)

        self.system_status_dot = tk.Label(
            header_right,
            text="\u25cf",
            font=("Segoe UI", 11),
            fg=self.GREEN,
            bg=self.BG
        )
        self.system_status_dot.pack(side="left", padx=(0, 7))

        status_text = tk.Frame(header_right, bg=self.BG)
        status_text.pack(side="left")
        self.status_label = tk.Label(
            status_text,
            text="SYSTEM READY",
            font=("Segoe UI", 9, "bold"),
            fg=self.GREEN,
            bg=self.BG
        )
        self.status_label.pack(anchor="e")
        self.mic_status_label = tk.Label(
            status_text,
            text="MICROPHONE / AUTO",
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.BG
        )
        self.mic_status_label.pack(anchor="e")

        self.timestamp_label = tk.Label(
            header_right,
            text="",
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.BG,
            width=20
        )
        self.timestamp_label.pack(side="left", padx=(18, 0))

        self.page_container = tk.Frame(content, bg=self.BG)
        self.page_container.pack(fill="both", expand=True)

        self.overview_page = tk.Frame(self.page_container, bg=self.BG)
        self.current_section = None
        self.build_overview()
        self.show_section("OVERVIEW")
        self.update_timestamp()

    def build_overview(self):
        page = self.overview_page
        page.pack(fill="both", expand=True)

        toolbar = tk.Frame(page, bg=self.BG)
        toolbar.pack(fill="x", padx=18, pady=(14, 10))

        self.start_button = ttk.Button(
            toolbar,
            text="START MONITORING",
            command=self.start,
            style="Primary.TButton"
        )
        self.start_button.pack(side="left")

        self.stop_button = ttk.Button(
            toolbar,
            text="STOP MONITORING",
            command=self.stop,
            style="IdleStop.TButton",
            state="disabled"
        )
        self.stop_button.pack(side="left", padx=8)

        ttk.Button(
            toolbar,
            text="CALIBRATE NOISE",
            command=lambda: self.show_section("CALIBRATION"),
            style="Secondary.TButton"
        ).pack(side="left")

        ttk.Button(
            toolbar,
            text="RESET",
            command=self.reset,
            style="Secondary.TButton"
        ).pack(side="left", padx=8)

        device_info = tk.Frame(toolbar, bg=self.BG)
        device_info.pack(side="right")
        tk.Label(
            device_info,
            text=(
                f"MIC: AUTO   |   {self.samplerate / 1000:.1f} kHz   |   "
                f"{self.blade_count} BLADES   |   FFT {self.processor.n_fft:,}"
            ),
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.BG
        ).pack()

        cards = tk.Frame(page, bg=self.BG)
        cards.pack(fill="x", padx=18)
        cards.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="metric")

        self.rpm_card = self.create_metric_card(cards, "LIVE RPM", "----", "RPM", self.CYAN, 0)
        self.bpf_card = self.create_metric_card(cards, "BLADE PASSING FREQUENCY", "---", "Hz", self.ACCENT, 1)
        self.confidence_card = self.create_metric_card(cards, "DETECTION CONFIDENCE", "--", "%", self.GREEN, 2)
        self.harmonic_card = self.create_metric_card(cards, "HARMONIC STRUCTURE", "0 / 6", "", self.ACCENT, 3)

        quality = tk.Frame(page, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER)
        quality.pack(fill="x", padx=18, pady=(10, 8))

        quality_labels = [
            ("RMS", "rms"),
            ("PEAK", "peak"),
            ("SNR", "snr"),
            ("NOISE", "noise"),
            ("ACQUISITION", "acquisition"),
        ]
        self.quality_labels = {}
        for index, (label, key) in enumerate(quality_labels):
            frame = tk.Frame(quality, bg=self.PANEL)
            frame.pack(side="left", fill="x", expand=True, padx=10, pady=8)
            tk.Label(
                frame,
                text=label,
                font=("Segoe UI", 7, "bold"),
                fg=self.MUTED,
                bg=self.PANEL
            ).pack(anchor="w")
            value = tk.Label(
                frame,
                text="N/A",
                font=("Segoe UI", 9, "bold"),
                fg=self.TEXT,
                bg=self.PANEL
            )
            value.pack(anchor="w", pady=(2, 0))
            self.quality_labels[key] = value

        plot_container = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        plot_container.pack(fill="both", expand=True, padx=18, pady=(0, 18))

        self.figure = plt.Figure(figsize=(12, 6.3), dpi=100, facecolor=self.PANEL)
        self.figure.subplots_adjust(
            left=0.075,
            right=0.975,
            top=0.94,
            bottom=0.09,
            hspace=0.48,
            wspace=0.24
        )
        grid = self.figure.add_gridspec(
            2,
            2,
            height_ratios=[1.45, 1.0],
            hspace=0.48,
            wspace=0.24
        )
        self.ax_spectrum = self.figure.add_subplot(grid[0, :])
        self.ax_waveform = self.figure.add_subplot(grid[1, 0])
        self.ax_harmonic = self.figure.add_subplot(grid[1, 1])
        self.configure_axes(self.ax_spectrum)
        self.configure_axes(self.ax_waveform)
        self.configure_axes(self.ax_harmonic)

        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_container)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self.setup_plot_artists()
        self.canvas.draw_idle()

    def create_metric_card(self, parent, label, value, unit, accent, column):
        card = tk.Frame(
            parent,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 7, 0))

        tk.Label(
            card,
            text=label,
            font=("Segoe UI", 8, "bold"),
            fg=self.MUTED,
            bg=self.PANEL
        ).pack(anchor="w", padx=14, pady=(12, 4))

        row = tk.Frame(card, bg=self.PANEL)
        row.pack(anchor="w", padx=14, pady=(0, 8))
        value_label = tk.Label(
            row,
            text=value,
            font=("Segoe UI", 24, "bold"),
            fg=accent,
            bg=self.PANEL
        )
        value_label.pack(side="left")
        unit_label = tk.Label(
            row,
            text=unit,
            font=("Segoe UI", 9, "bold"),
            fg=self.MUTED,
            bg=self.PANEL
        )
        unit_label.pack(side="left", padx=(8, 0), pady=(8, 0))

        detail = tk.Label(
            card,
            text="NO VALID READING",
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.PANEL
        )
        detail.pack(anchor="w", padx=14, pady=(0, 10))

        if "CONFIDENCE" in label:
            indicator = tk.Frame(card, bg=self.PANEL)
            indicator.pack(fill="x", padx=14, pady=(0, 12))
            track = tk.Frame(indicator, bg=self.PANEL_2, height=4)
            track.pack(fill="x")
            bar = tk.Frame(track, bg=accent, width=0, height=4)
            bar.place(x=0, y=0, relheight=1)
            card.confidence_bar = bar
            card.confidence_track = track

        if "HARMONIC" in label:
            indicator = tk.Frame(card, bg=self.PANEL)
            indicator.pack(fill="x", padx=14, pady=(0, 12))
            card.harmonic_cells = []
            for _ in range(6):
                cell = tk.Frame(indicator, bg=self.PANEL_2, height=4)
                cell.pack(side="left", fill="x", expand=True, padx=(0, 4))
                card.harmonic_cells.append(cell)

        card.value_label = value_label
        card.unit_label = unit_label
        card.detail_label = detail
        card.accent = accent
        return card

    def configure_axes(self, ax):
        ax.set_facecolor(self.PANEL)
        ax.tick_params(colors=self.MUTED, labelsize=8)
        ax.grid(True, color=self.GRID, alpha=0.5, linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color(self.BORDER)
        ax.title.set_color("#CBD5E1")
        ax.title.set_fontsize(9)
        ax.title.set_fontweight("bold")
        ax.xaxis.label.set_color(self.MUTED)
        ax.yaxis.label.set_color(self.MUTED)

    def setup_plot_artists(self):
        self.ax_spectrum.set_title("FREQUENCY SPECTRUM", loc="left")
        self.ax_spectrum.set_xlabel("Frequency (Hz)")
        self.ax_spectrum.set_ylabel("Magnitude (dB)")
        self.ax_spectrum.set_xlim(20, 3000)
        self.ax_spectrum.set_ylim(-120, 5)
        self.spectrum_line, = self.ax_spectrum.plot([], [], color="#38BDF8", linewidth=1.35)
        self.spectrum_fill = None
        self.peak_scatter = self.ax_spectrum.scatter([], [], s=18, color=self.YELLOW, zorder=5)
        self.bpf_line = self.ax_spectrum.axvline(20, color=self.GREEN, linestyle="--", linewidth=1.4, visible=False)
        self.bpf_text = self.ax_spectrum.text(
            20, -12, "", color=self.GREEN, fontsize=8,
            bbox=dict(facecolor="#0F4A2A", edgecolor=self.GREEN, boxstyle="round,pad=0.25"),
            visible=False
        )
        self.harmonic_lines = []
        self.harmonic_texts = []

        self.ax_waveform.set_title("TIME-DOMAIN WAVEFORM", loc="left")
        self.ax_waveform.set_xlabel("Time (seconds)")
        self.ax_waveform.set_ylabel("Amplitude")
        self.waveform_line, = self.ax_waveform.plot([], [], color="#10B981", linewidth=0.75)
        self.waveform_line.set_clip_on(True)

        self.ax_harmonic.set_title("BPF HARMONIC STRUCTURE", loc="left")
        self.ax_harmonic.set_xlabel("Harmonic")
        self.ax_harmonic.set_ylabel("Detected frequency")
        self.ax_harmonic.set_xticks(range(1, 7))
        self.ax_harmonic.set_xticklabels(["1x", "2x", "3x", "4x", "5x", "6x"])

    def show_section(self, section):
        self.current_section = section
        for key, button in self.nav_buttons.items():
            if key == section:
                button.config(fg=self.CYAN, bg=self.PANEL_2, highlightthickness=2, highlightbackground=self.CYAN)
            else:
                button.config(fg=self.MUTED, bg=self.SIDEBAR, highlightthickness=0)

        for child in self.page_container.winfo_children():
            child.pack_forget()

        if section == "OVERVIEW":
            self.overview_page.pack(fill="both", expand=True)
            return
        self.build_standard_page(section)

    def build_standard_page(self, section):
        page = tk.Frame(self.page_container, bg=self.BG)
        page.pack(fill="both", expand=True)

        header = tk.Label(
            page,
            text={
                "LIVE": "LIVE MONITORING",
                "ANALYSIS": "SIGNAL ANALYSIS",
                "HISTORY": "RPM HISTORY",
                "CALIBRATION": "NOISE CALIBRATION",
                "CONFIGURATION": "CONFIGURATION",
                "DIAGNOSTICS": "SYSTEM DIAGNOSTICS",
                "ABOUT": "ABOUT",
            }.get(section, section),
            font=("Segoe UI", 17, "bold"),
            fg=self.TEXT,
            bg=self.BG
        )
        header.pack(anchor="w", padx=18, pady=(14, 10))

        if section in ("LIVE", "ANALYSIS"):
            self.build_live_analysis_page(page, section)
        elif section == "HISTORY":
            self.build_history_page(page)
        elif section == "CALIBRATION":
            self.build_calibration_page(page)
        elif section == "CONFIGURATION":
            self.build_configuration_page(page)
        elif section == "DIAGNOSTICS":
            self.build_diagnostics_page(page)
        else:
            self.build_about_page(page)

    def build_live_analysis_page(self, page, section):
        cards = tk.Frame(page, bg=self.BG)
        cards.pack(fill="x", padx=18)
        cards.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="live")

        self.create_readonly_metric(cards, "RPM", "----", "RPM", self.CYAN, 0)
        self.create_readonly_metric(cards, "BPF", "---", "Hz", self.ACCENT, 1)
        self.create_readonly_metric(cards, "CONFIDENCE", "--", "%", self.GREEN, 2)
        count = self.last_result.get("detected_harmonics", 0)
        self.create_readonly_metric(cards, "HARMONICS", f"{count} / 6", "", self.ACCENT, 3)

        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="both", expand=True, padx=18, pady=14)

        if section == "ANALYSIS":
            tk.Label(
                panel,
                text="FFT spectrum, peak list, and harmonic candidate evidence",
                font=("Segoe UI", 9),
                fg=self.MUTED,
                bg=self.PANEL
            ).pack(anchor="w", padx=14, pady=(12, 4))
            peaks = self.last_result.get("peaks", [])
            bpf = self.last_result.get("bpf")
            text = "No validated peaks."
            if bpf is not None:
                text = f"Selected BPF: {bpf:.2f} Hz"
            if peaks:
                text += "\nDominant peaks: " + ", ".join(
                    f"{peak['frequency']:.1f} Hz" for peak in peaks[:8]
                )
            tk.Label(
                panel,
                text=text,
                justify="left",
                font=("Consolas", 10),
                fg=self.TEXT,
                bg=self.PANEL,
                wraplength=900
            ).pack(anchor="w", padx=14, pady=10)
        else:
            tk.Label(
                panel,
                text="Monitoring controls are available from OVERVIEW.",
                font=("Segoe UI", 10),
                fg=self.TEXT,
                bg=self.PANEL
            ).pack(anchor="w", padx=14, pady=14)

    def create_readonly_metric(self, parent, label, value, unit, accent, column):
        card = tk.Frame(
            parent,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 7, 0))
        tk.Label(card, text=label, font=("Segoe UI", 8, "bold"), fg=self.MUTED, bg=self.PANEL).pack(
            anchor="w", padx=14, pady=(12, 4)
        )
        row = tk.Frame(card, bg=self.PANEL)
        row.pack(anchor="w", padx=14, pady=(0, 14))
        tk.Label(row, text=value, font=("Segoe UI", 22, "bold"), fg=accent, bg=self.PANEL).pack(side="left")
        tk.Label(row, text=unit, font=("Segoe UI", 9, "bold"), fg=self.MUTED, bg=self.PANEL).pack(
            side="left", padx=(8, 0), pady=(8, 0)
        )

    def build_history_page(self, page):
        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="both", expand=True, padx=18, pady=12)

        if self.rpm_history:
            values = np.asarray(self.rpm_history, dtype=np.float64)
            stats = (
                f"Average: {np.mean(values):.0f} RPM   "
                f"Minimum: {np.min(values):.0f} RPM   "
                f"Maximum: {np.max(values):.0f} RPM   "
                f"Std Dev: {np.std(values):.1f} RPM   "
                f"Count: {len(values)}"
            )
        else:
            stats = "Average: N/A   Minimum: N/A   Maximum: N/A   Std Dev: N/A   Count: 0"

        tk.Label(
            panel,
            text=stats,
            font=("Segoe UI", 10, "bold"),
            fg=self.TEXT,
            bg=self.PANEL
        ).pack(anchor="w", padx=14, pady=14)

    def build_calibration_page(self, page):
        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="x", padx=18, pady=12)

        tk.Label(
            panel,
            text="AMBIENT NOISE PROFILE",
            font=("Segoe UI", 11, "bold"),
            fg=self.ACCENT,
            bg=self.PANEL
        ).pack(anchor="w", padx=18, pady=(16, 6))
        tk.Label(
            panel,
            text="Turn the motor OFF. Capture five seconds of ambient microphone audio.",
            font=("Segoe UI", 9),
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
        self.calibration_status.pack(anchor="w", padx=18, pady=(12, 10))

        self.calibration_progress = ttk.Progressbar(
            panel,
            orient="horizontal",
            length=420,
            mode="determinate",
            maximum=5
        )
        self.calibration_progress.pack(anchor="w", padx=18, pady=(0, 14))

        ttk.Button(
            panel,
            text="START CALIBRATION",
            command=self.start_noise_calibration,
            style="Primary.TButton"
        ).pack(anchor="w", padx=18, pady=(0, 18))

    def build_configuration_page(self, page):
        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="x", padx=18, pady=12)

        devices = self.microphone.list_input_devices()
        rows = [
            ("Microphone", "AUTO" if not devices else devices[0]["name"]),
            ("Sampling rate", f"{self.samplerate / 1000:.1f} kHz"),
            ("FFT size", f"{self.processor.n_fft:,}"),
            ("Audio block", "4096 samples"),
            ("Propeller blades", str(self.blade_count)),
            ("RPM range", f"{self.processor.min_rpm:,} - {self.processor.max_rpm:,} RPM"),
            ("Bandpass", "20 - 3000 Hz"),
            ("Notch filter", "60 Hz"),
        ]
        for label, value in rows:
            row = tk.Frame(panel, bg=self.PANEL)
            row.pack(fill="x", padx=18, pady=6)
            tk.Label(row, text=label, width=24, anchor="w", font=("Segoe UI", 9), fg=self.MUTED, bg=self.PANEL).pack(side="left")
            tk.Label(row, text=value, anchor="w", font=("Segoe UI", 9, "bold"), fg=self.TEXT, bg=self.PANEL).pack(side="left")

    def build_diagnostics_page(self, page):
        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="x", padx=18, pady=12)

        diagnostics = self.microphone.get_diagnostics()
        rows = [
            ("Audio device", diagnostics.get("device") or "Auto-select"),
            ("Acquisition", "RUNNING" if diagnostics.get("running") else "STOPPED"),
            ("Sampling rate", f"{diagnostics.get('samplerate', self.samplerate)} Hz"),
            ("Input channels", str(diagnostics.get("channels", 1))),
            ("Audio buffer", str(diagnostics.get("buffer_size", 0))),
            ("Overflows", str(diagnostics.get("overflow_count", 0))),
            ("Underflows", str(diagnostics.get("underflow_count", 0))),
            ("RMS level", f"{diagnostics.get('rms', 0.0):.4f}"),
            ("Peak level", f"{diagnostics.get('peak', 0.0):.4f}"),
            ("Valid detections", str(self.processor.valid_detection_count)),
            ("Rejected detections", str(self.processor.rejected_detection_count)),
            ("Noise profile", "CALIBRATED" if self.processor.noise_profile is not None else "NOT CALIBRATED"),
        ]
        for label, value in rows:
            row = tk.Frame(panel, bg=self.PANEL)
            row.pack(fill="x", padx=18, pady=5)
            tk.Label(row, text=label, width=24, anchor="w", font=("Segoe UI", 9), fg=self.MUTED, bg=self.PANEL).pack(side="left")
            tk.Label(row, text=value, anchor="w", font=("Segoe UI", 9, "bold"), fg=self.TEXT, bg=self.PANEL).pack(side="left")

    def build_about_page(self, page):
        panel = tk.Frame(
            page,
            bg=self.PANEL,
            highlightthickness=1,
            highlightbackground=self.BORDER
        )
        panel.pack(fill="x", padx=18, pady=12)
        text = (
            "DroneRPM is an acoustic propulsion analysis system using microphone acquisition,\n"
            "FFT signal analysis, harmonic BPF detection, RPM estimation, and confidence evaluation.\n\n"
            "Technology: Python, Tkinter, Matplotlib, NumPy, SciPy, SoundDevice\n"
            "Version: 1.0"
        )
        tk.Label(
            panel,
            text=text,
            justify="left",
            font=("Segoe UI", 10),
            fg=self.TEXT,
            bg=self.PANEL
        ).pack(anchor="w", padx=18, pady=18)

    def start(self):
        if self.running:
            return
        try:
            self.microphone.clear_queue()
            self.processor.reset()
            self.rpm_history.clear()
            self.rpm_history_time.clear()
            self.microphone.start()
            self.running = True
            self.start_button.config(state="disabled")
            self.stop_button.config(state="normal", style="Danger.TButton")
            self.set_status("LIVE MONITORING", self.CYAN)
            self.sidebar_status.config(text="LOCAL / LIVE", fg=self.CYAN)
            self.mic_status_label.config(text="MICROPHONE / CONNECTED")
            self.update()
        except Exception as error:
            self.set_status("SYSTEM ERROR", self.RED)
            self.mic_status_label.config(text="MICROPHONE / ERROR")
            self.sidebar_status.config(text="LOCAL / ERROR", fg=self.RED)
            print(f"Microphone error: {error}")

    def stop(self):
        if not self.running:
            return
        self.running = False
        try:
            self.microphone.stop()
        except Exception:
            pass
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled", style="IdleStop.TButton")
        self.set_status("SYSTEM READY", self.GREEN)
        self.sidebar_status.config(text="LOCAL / READY", fg=self.GREEN)
        self.mic_status_label.config(text="MICROPHONE / STOPPED")

    def reset(self):
        self.processor.reset()
        self.rpm_history.clear()
        self.rpm_history_time.clear()
        self.last_result = {
            "rpm": None,
            "bpf": None,
            "confidence": 0.0,
            "detected_harmonics": 0,
            "harmonics": [],
        }
        self.update_metrics(self.last_result)
        self.update_plots(self.last_result)

    def set_status(self, text, color):
        self.status_label.config(text=text, fg=color)
        self.system_status_dot.config(fg=color)

    def update_timestamp(self):
        self.timestamp_label.config(text=time.strftime("%Y-%m-%d  %H:%M:%S"))
        self.root.after(1000, self.update_timestamp)

    def update(self):
        if not self.running:
            return
        try:
            audio = self.microphone.get_audio()
            if audio is not None and len(audio) > 0:
                result = self.processor.process(audio)
                self.last_result = result
                rpm = result.get("rpm")
                if rpm is not None:
                    self.rpm_history.append(float(rpm))
                    self.rpm_history_time.append(time.time())
                    if len(self.rpm_history) > 300:
                        self.rpm_history.pop(0)
                        self.rpm_history_time.pop(0)
                self.update_metrics(result)
                self.update_plots(result)
        except Exception as error:
            self.set_status("PROCESSING ERROR", self.RED)
            print(f"Processing error: {error}")
        self.root.after(100, self.update)

    def update_metrics(self, result):
        rpm = result.get("rpm")
        bpf = result.get("bpf")
        confidence = float(result.get("confidence", 0.0) or 0.0)
        harmonics = int(result.get("detected_harmonics", 0) or 0)
        status = result.get("detection_status", "NO SIGNAL")

        self.rpm_card.value_label.config(text=f"{rpm:,.0f}" if rpm is not None else "----")
        self.rpm_card.detail_label.config(
            text="VALID MEASUREMENT" if rpm is not None else "NO VALID READING",
            fg=self.GREEN if rpm is not None else self.MUTED
        )
        self.bpf_card.value_label.config(text=f"{bpf:.1f}" if bpf is not None else "---")
        self.bpf_card.detail_label.config(
            text="SELECTED BPF" if bpf is not None else "NO VALID READING",
            fg=self.GREEN if bpf is not None else self.MUTED
        )

        confidence_color = self.RED
        quality = "VERY LOW"
        if confidence >= 80:
            confidence_color, quality = self.GREEN, "HIGH CONFIDENCE"
        elif confidence >= 60:
            confidence_color, quality = self.GREEN, "GOOD"
        elif confidence >= 40:
            confidence_color, quality = self.YELLOW, "MODERATE"
        elif confidence >= 20:
            confidence_color, quality = self.YELLOW, "LOW"
        self.confidence_card.value_label.config(text=f"{confidence:.0f}")
        self.confidence_card.value_label.config(fg=confidence_color)
        self.confidence_card.detail_label.config(text=quality, fg=confidence_color)
        track_width = max(1, self.confidence_card.confidence_track.winfo_width())
        self.confidence_card.confidence_bar.place(
            x=0, y=0, width=max(0, int(track_width * confidence / 100.0)), height=4
        )

        self.harmonic_card.value_label.config(text=f"{harmonics} / 6")
        self.harmonic_card.detail_label.config(
            text="HARMONIC MATCH" if harmonics else "NO HARMONIC MATCH",
            fg=self.GREEN if harmonics else self.MUTED
        )
        for index, cell in enumerate(self.harmonic_card.harmonic_cells):
            cell.config(bg=self.ACCENT if index < harmonics else self.PANEL_2)

        if result:
            rms = result.get("rms")
            peak = result.get("peak")
            snr = result.get("snr_db")
            self.quality_labels["rms"].config(text=f"{rms:.4f}" if rms is not None else "N/A")
            self.quality_labels["peak"].config(text=f"{peak:.4f}" if peak is not None else "N/A")
            self.quality_labels["snr"].config(text=f"{snr:.1f} dB" if snr is not None else "N/A")
            self.quality_labels["noise"].config(
                text="CALIBRATED" if result.get("noise_calibrated") else "NOT CALIBRATED",
                fg=self.GREEN if result.get("noise_calibrated") else self.MUTED
            )
            self.quality_labels["acquisition"].config(
                text="RUNNING" if self.running else "STOPPED",
                fg=self.CYAN if self.running else self.MUTED
            )

        if status == "VALID" and rpm is not None:
            self.set_status("VALID DETECTION", self.GREEN)
        elif status == "LOW CONFIDENCE":
            self.set_status("LOW CONFIDENCE", self.YELLOW)
        elif status == "AMBIGUOUS":
            self.set_status("AMBIGUOUS SIGNAL", self.YELLOW)
        elif self.running:
            self.set_status("NO SIGNAL", self.MUTED)

    def update_plots(self, result):
        waveform = result.get("waveform")
        frequencies = result.get("frequencies")
        magnitude = result.get("magnitude")
        peaks = result.get("peaks", [])
        bpf = result.get("bpf")
        harmonics = result.get("harmonics", [])

        if frequencies is not None and magnitude is not None and len(frequencies):
            db = 20.0 * np.log10(np.maximum(magnitude, 1e-12))
            db = np.maximum(db, -120.0)
            db -= float(np.max(db)) if np.max(db) > 0 else 0.0
            self.spectrum_line.set_data(frequencies, db)
            if self.spectrum_fill is not None:
                self.spectrum_fill.remove()
            self.spectrum_fill = self.ax_spectrum.fill_between(
                frequencies, -120.0, db, color="#38BDF8", alpha=0.10
            )

            if peaks:
                peak_frequencies = [peak["frequency"] for peak in peaks]
                peak_magnitudes = []
                for peak_frequency in peak_frequencies:
                    index = int(np.argmin(np.abs(frequencies - peak_frequency)))
                    peak_magnitudes.append(db[index])
                self.peak_scatter.set_offsets(np.column_stack((peak_frequencies, peak_magnitudes)))
            else:
                self.peak_scatter.set_offsets(np.empty((0, 2)))

            if bpf is not None:
                self.bpf_line.set_xdata([bpf, bpf])
                self.bpf_line.set_visible(True)
                y = max(-20.0, float(np.max(db)))
                self.bpf_text.set_position((min(bpf + 18, 2960), y))
                self.bpf_text.set_text(f"BPF  {bpf:.1f} Hz")
                self.bpf_text.set_visible(True)
            else:
                self.bpf_line.set_visible(False)
                self.bpf_text.set_visible(False)

            for line in self.harmonic_lines:
                line.remove()
            for text in self.harmonic_texts:
                text.remove()
            self.harmonic_lines.clear()
            self.harmonic_texts.clear()
            if bpf is not None:
                for harmonic in harmonics:
                    number = harmonic.get("harmonic")
                    expected = harmonic.get("expected_frequency")
                    detected = harmonic.get("frequency")
                    if number is not None and expected is not None and expected <= 3000:
                        color = self.GREEN if harmonic.get("detected") else self.PANEL_2
                        line = self.ax_spectrum.axvline(
                            detected if detected is not None else expected,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            alpha=0.75
                        )
                        self.harmonic_lines.append(line)

        if waveform is not None and len(waveform):
            max_samples = min(len(waveform), self.samplerate)
            signal = np.asarray(waveform[:max_samples], dtype=np.float32)
            time_axis = np.arange(len(signal), dtype=np.float64) / self.samplerate
            self.waveform_line.set_data(time_axis, signal)
            peak = max(0.05, float(np.max(np.abs(signal))) * 1.25)
            self.ax_waveform.set_xlim(0, max(time_axis[-1], 1.0 / self.samplerate))
            self.ax_waveform.set_ylim(-peak, peak)

        self.ax_harmonic.clear()
        self.configure_axes(self.ax_harmonic)
        self.ax_harmonic.set_title("BPF HARMONIC STRUCTURE", loc="left")
        self.ax_harmonic.set_xlabel("Harmonic")
        self.ax_harmonic.set_ylabel("Detected frequency (Hz)")
        if harmonics:
            numbers = [item["harmonic"] for item in harmonics]
            frequencies = [
                item["frequency"] if item["detected"] and item["frequency"] is not None
                else 0.0
                for item in harmonics
            ]
            colors = ["#818CF8" if item["detected"] else self.PANEL_2 for item in harmonics]
            self.ax_harmonic.bar(numbers, frequencies, color=colors, width=0.65)
            self.ax_harmonic.set_xticks(numbers)
            self.ax_harmonic.set_xticklabels([f"{number}x" for number in numbers])
        else:
            self.ax_harmonic.set_xticks(range(1, 7))
            self.ax_harmonic.set_xticklabels(["1x", "2x", "3x", "4x", "5x", "6x"])

        self.canvas.draw_idle()

    def start_noise_calibration(self):
        if self.running:
            self.calibration_status.config(
                text="Stop monitoring before calibrating background noise.",
                fg=self.YELLOW
            )
            return
        if self.calibrating:
            return

        try:
            self.microphone.clear_queue()
            self.microphone.start()
        except Exception as error:
            self.calibration_status.config(text=f"Calibration failed: {error}", fg=self.RED)
            return

        self.calibrating = True
        self.calibration_samples = []
        self.calibration_elapsed = 0
        self.calibration_progress["value"] = 0
        self.calibration_status.config(text="Calibrating ambient noise...", fg=self.CYAN)
        self.set_status("CALIBRATING", self.YELLOW)
        self.collect_calibration_audio()

    def collect_calibration_audio(self):
        if not self.calibrating:
            return
        audio = self.microphone.get_audio()
        if len(audio):
            self.calibration_samples.append(audio)
        self.calibration_elapsed += 1
        self.calibration_progress["value"] = self.calibration_elapsed
        self.calibration_status.config(
            text=f"Calibrating ambient noise... {self.calibration_elapsed} / 5 seconds",
            fg=self.CYAN
        )

        if self.calibration_elapsed < 5:
            self.root.after(1000, self.collect_calibration_audio)
            return

        try:
            self.microphone.stop()
        except Exception:
            pass

        if self.calibration_samples:
            combined = np.concatenate(self.calibration_samples)
            success = self.processor.calibrate_noise(combined)
        else:
            success = False

        self.calibrating = False
        self.calibration_samples = []
        self.calibration_elapsed = 0
        if success:
            self.calibration_status.config(text="Noise profile: CALIBRATED", fg=self.GREEN)
            self.set_status("SYSTEM READY", self.GREEN)
        else:
            self.calibration_status.config(
                text="Calibration failed: insufficient microphone audio.",
                fg=self.RED
            )
            self.set_status("SYSTEM ERROR", self.RED)

    def close(self):
        self.running = False
        self.calibrating = False
        try:
            self.microphone.stop()
        except Exception:
            pass
        self.root.destroy()


def run_dashboard():
    root = tk.Tk()
    DroneRPMDashboard(root, samplerate=44100, device=None, blade_count=2)
    root.mainloop()
