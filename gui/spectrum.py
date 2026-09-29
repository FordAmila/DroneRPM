#spectrum.py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from processing.fft_analysis import compute_spectrum_db


class SpectrumPlot:
    """
    Advanced Acoustic Spectrum Analyzer Plot.
    Featuring:
    - High-contrast tactical dark theme.
    - Linear and dBFS scale modes.
    - Fundamental BPF & Harmonic (2x, 3x, 4x) visual markers.
    - Decaying Peak-Hold trace.
    - Background noise floor threshold curve.
    - Active search window band shading.
    - High-performance non-clearing redraw for low CPU utilization.
    """

    def __init__(self, parent):
        self.figure = Figure(
            figsize=(7, 3.2),
            dpi=95,
            facecolor="#0B0F19"
        )
        self.figure.subplots_adjust(
            left=0.08, right=0.96, top=0.88, bottom=0.18
        )

        self.axis = self.figure.add_subplot(111, facecolor="#0F172A")

        # Styling
        self.axis.tick_params(colors="#94A3B8", labelsize=8)
        for spine in self.axis.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.0)

        self.axis.set_title(
            "ACOUSTIC FREQUENCY SPECTRUM",
            color="#38BDF8",
            fontsize=10,
            fontweight="bold",
            pad=8
        )
        self.axis.set_xlabel("Frequency (Hz)", color="#94A3B8", fontsize=8)
        self.axis.set_ylabel("Amplitude (dBFS)", color="#94A3B8", fontsize=8)
        self.axis.grid(True, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.8)

        # Plot settings
        self.db_mode = True
        self.show_harmonics = True
        self.show_noise_floor = True
        self.show_peak_hold = True
        self.log_frequency = False
        self.max_freq = 3000.0

        # State
        self.peak_hold_data = None
        self.average_data = None
        self.average_smoothing = 0.82
        self.peak_hold_decay = 0.98

        # Persistent plot artists
        self.line_spectrum, = self.axis.plot(
            [], [],
            color="#00F0FF",
            linewidth=1.4,
            label="Live Spectrum",
            zorder=3
        )
        self.line_average, = self.axis.plot(
            [], [],
            color="#F3F4F6",
            linewidth=1.0,
            alpha=0.72,
            label="Smoothed",
            zorder=3
        )
        self.line_peak_hold, = self.axis.plot(
            [], [],
            color="#F59E0B",
            linewidth=1.0,
            linestyle=":",
            alpha=0.75,
            label="Peak Hold",
            zorder=2
        )
        self.line_noise_floor, = self.axis.plot(
            [], [],
            color="#F43F5E",
            linewidth=1.0,
            linestyle="--",
            alpha=0.7,
            label="Noise Floor",
            zorder=2
        )
        legend = self.axis.legend(loc="upper right", fontsize=7, framealpha=0.72)
        legend.get_frame().set_facecolor("#111820")
        legend.get_frame().set_edgecolor("#334155")
        for legend_text in legend.get_texts():
            legend_text.set_color("#CBD5D1")

        # Markers
        self.bpf_line = None
        self.bpf_text = None
        self.harmonic_lines = []
        self.harmonic_texts = []
        self.search_span = None

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=parent
        )
        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    def set_db_mode(self, enabled):
        self.db_mode = bool(enabled)
        if self.db_mode:
            self.axis.set_ylabel("Amplitude (dBFS)", color="#94A3B8", fontsize=8)
            self.axis.set_ylim(-90, 5)
        else:
            self.axis.set_ylabel("Linear Magnitude", color="#94A3B8", fontsize=8)
        self.reset_peak_hold()
        self.canvas.draw_idle()

    def set_show_harmonics(self, show):
        self.show_harmonics = bool(show)
        self.canvas.draw_idle()

    def set_show_noise_floor(self, show):
        self.show_noise_floor = bool(show)
        if not self.show_noise_floor:
            self.line_noise_floor.set_data([], [])
        self.canvas.draw_idle()

    def set_show_peak_hold(self, show):
        self.show_peak_hold = bool(show)
        if not self.show_peak_hold:
            self.line_peak_hold.set_data([], [])
        self.canvas.draw_idle()

    def set_log_frequency(self, enabled):
        self.log_frequency = bool(enabled)
        self.reset_peak_hold()
        self.average_data = None
        self.canvas.draw_idle()

    def reset_peak_hold(self):
        self.peak_hold_data = None
        self.line_peak_hold.set_data([], [])
        self.average_data = None
        self.line_average.set_data([], [])

    def update(
        self,
        frequencies,
        magnitude,
        bpf=None,
        harmonics=None,
        noise_floor=None,
        search_range=None,
        rpm=None
    ):
        if frequencies is None or len(frequencies) == 0:
            return

        # Frequency limit mask
        limit = min(self.max_freq, float(frequencies[-1]))
        mask = frequencies <= limit
        if self.log_frequency:
            mask &= frequencies > 0
        freq_disp = frequencies[mask]
        mag_disp = magnitude[mask]

        if len(freq_disp) == 0:
            return

        # Convert to dB or Linear
        if self.db_mode:
            plot_y = compute_spectrum_db(mag_disp, ref_val=1.0, min_db=-90.0)
            y_min, y_max = -90.0, 3.0
        else:
            plot_y = mag_disp
            max_val = float(np.max(mag_disp)) if len(mag_disp) > 0 else 1.0
            y_min, y_max = 0.0, max(0.1, max_val * 1.25)

        # Update Live Spectrum Line
        self.line_spectrum.set_data(freq_disp, plot_y)

        if self.average_data is None or len(self.average_data) != len(plot_y):
            self.average_data = np.copy(plot_y)
        else:
            self.average_data = (
                self.average_smoothing * self.average_data
                + (1.0 - self.average_smoothing) * plot_y
            )
        self.line_average.set_data(freq_disp, self.average_data)

        # Update Peak Hold
        if self.show_peak_hold:
            if self.peak_hold_data is None or len(self.peak_hold_data) != len(plot_y):
                self.peak_hold_data = np.copy(plot_y)
            else:
                if self.db_mode:
                    self.peak_hold_data = np.maximum(
                        self.peak_hold_data - 0.4,
                        plot_y
                    )
                else:
                    self.peak_hold_data = np.maximum(
                        self.peak_hold_data * self.peak_hold_decay,
                        plot_y
                    )
            self.line_peak_hold.set_data(freq_disp, self.peak_hold_data)
        else:
            self.line_peak_hold.set_data([], [])

        # Update Noise Floor Line
        if self.show_noise_floor and noise_floor is not None and len(noise_floor) >= len(freq_disp):
            nf_slice = noise_floor[mask]
            if self.db_mode:
                nf_y = compute_spectrum_db(nf_slice, ref_val=1.0, min_db=-90.0)
            else:
                nf_y = nf_slice
            self.line_noise_floor.set_data(freq_disp, nf_y)
        elif self.show_noise_floor:
            # Fallback: estimate flat median noise floor
            if self.db_mode:
                med_val = float(np.median(plot_y))
                self.line_noise_floor.set_data([freq_disp[0], freq_disp[-1]], [med_val, med_val])
            else:
                med_val = float(np.median(plot_y))
                self.line_noise_floor.set_data([freq_disp[0], freq_disp[-1]], [med_val, med_val])
        else:
            self.line_noise_floor.set_data([], [])

        # Search Band Span
        if self.search_span is not None:
            try:
                self.search_span.remove()
            except Exception:
                pass
            self.search_span = None

        if search_range is not None:
            min_f, max_f = search_range
            self.search_span = self.axis.axvspan(
                max(0.0, min_f),
                min(limit, max_f),
                color="#0284C7",
                alpha=0.12,
                zorder=1
            )

        # Clear previous markers
        if self.bpf_line is not None:
            try:
                self.bpf_line.remove()
                self.bpf_text.remove()
            except Exception:
                pass
            self.bpf_line = None
            self.bpf_text = None

        for line in self.harmonic_lines:
            try:
                line.remove()
            except Exception:
                pass
        self.harmonic_lines.clear()

        for txt in self.harmonic_texts:
            try:
                txt.remove()
            except Exception:
                pass
        self.harmonic_texts.clear()

        # Render BPF and Harmonics
        if bpf is not None and 0 < bpf <= limit:
            rpm_str = f" ({rpm:.0f} RPM)" if rpm is not None else ""
            label_text = f"BPF 1x: {bpf:.1f} Hz{rpm_str}"

            # Fundamental line
            self.bpf_line = self.axis.axvline(
                bpf,
                color="#10B981",
                linestyle="--",
                linewidth=1.8,
                alpha=0.9,
                zorder=4
            )

            y_text_pos = y_max - (y_max - y_min) * 0.15
            self.bpf_text = self.axis.text(
                bpf + 15,
                y_text_pos,
                label_text,
                color="#10B981",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#064E3B", edgecolor="#10B981", alpha=0.85),
                zorder=5
            )

            # Harmonics (2x, 3x, 4x)
            if self.show_harmonics:
                harm_colors = {2: "#FBBF24", 3: "#FB923C", 4: "#F87171"}
                if harmonics:
                    for h_info in harmonics:
                        h_num = h_info.get("order", 2)
                        h_freq = h_info.get("actual", bpf * h_num)
                        if h_freq <= limit:
                            h_color = harm_colors.get(h_num, "#CBD5E1")
                            hl = self.axis.axvline(
                                h_freq,
                                color=h_color,
                                linestyle=":",
                                linewidth=1.2,
                                alpha=0.75,
                                zorder=3
                            )
                            ht = self.axis.text(
                                h_freq + 10,
                                y_min + (y_max - y_min) * 0.75 - (h_num - 2) * ((y_max - y_min) * 0.1),
                                f"{h_num}x ({h_freq:.1f} Hz)",
                                color=h_color,
                                fontsize=7,
                                zorder=4
                            )
                            self.harmonic_lines.append(hl)
                            self.harmonic_texts.append(ht)
                else:
                    for h_num in [2, 3, 4]:
                        h_freq = bpf * h_num
                        if h_freq <= limit:
                            h_color = harm_colors.get(h_num, "#CBD5E1")
                            hl = self.axis.axvline(
                                h_freq,
                                color=h_color,
                                linestyle=":",
                                linewidth=1.1,
                                alpha=0.7,
                                zorder=3
                            )
                            ht = self.axis.text(
                                h_freq + 10,
                                y_min + (y_max - y_min) * 0.75 - (h_num - 2) * ((y_max - y_min) * 0.1),
                                f"{h_num}x",
                                color=h_color,
                                fontsize=7,
                                zorder=4
                            )
                            self.harmonic_lines.append(hl)
                            self.harmonic_texts.append(ht)

        # Set axes limits
        self.axis.set_xscale("log" if self.log_frequency else "linear")
        self.axis.set_xlim(max(20.0, float(freq_disp[0])) if self.log_frequency else 0, limit)
        self.axis.set_ylim(y_min, y_max)

        self.canvas.draw_idle()