#telemetry.py
import collections
import time
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class TelemetryPlot:
    """
    Real-Time RPM Flight Telemetry & Stability Tracker.
    Renders rolling strip chart of RPM vs Time with statistics:
    Min, Max, Mean, Standard Deviation (Jitter), and Confidence.
    """

    def __init__(self, parent, history_seconds=45):
        self.history_seconds = history_seconds
        self.time_buffer = collections.deque(maxlen=300)
        self.rpm_buffer = collections.deque(maxlen=300)
        self.confidence_buffer = collections.deque(maxlen=300)

        self.figure = Figure(
            figsize=(7, 3.2),
            dpi=95,
            facecolor="#0B0F19"
        )
        self.figure.subplots_adjust(
            left=0.09, right=0.96, top=0.88, bottom=0.18
        )

        self.axis = self.figure.add_subplot(111, facecolor="#0F172A")
        self.axis.tick_params(colors="#94A3B8", labelsize=8)
        for spine in self.axis.spines.values():
            spine.set_color("#334155")

        self.axis.set_title(
            "RPM FLIGHT TELEMETRY & STABILITY",
            color="#38BDF8",
            fontsize=10,
            fontweight="bold",
            pad=8
        )
        self.axis.set_xlabel("Elapsed Time (s)", color="#94A3B8", fontsize=8)
        self.axis.set_ylabel("Rotor RPM", color="#94A3B8", fontsize=8)
        self.axis.grid(True, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.8)

        # Plot artists
        self.line_rpm, = self.axis.plot(
            [], [],
            color="#00F0FF",
            linewidth=1.8,
            label="Live RPM",
            zorder=3
        )
        self.line_mean, = self.axis.plot(
            [], [],
            color="#F59E0B",
            linewidth=1.0,
            linestyle="--",
            label="Mean RPM",
            zorder=2
        )

        self.stats_text = self.axis.text(
            0.02, 0.93,
            "Live: ---- | Avg: ---- | Min/Max: ---- / ---- | Jitter: ±0 RPM",
            transform=self.axis.transAxes,
            color="#38BDF8",
            fontsize=8,
            fontweight="bold",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0F172A", edgecolor="#334155", alpha=0.9)
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=parent
        )
        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        self.start_time = None

    def reset(self):
        self.time_buffer.clear()
        self.rpm_buffer.clear()
        self.confidence_buffer.clear()
        self.start_time = None
        self.line_rpm.set_data([], [])
        self.line_mean.set_data([], [])
        self.stats_text.set_text("Live: ---- | Avg: ---- | Min/Max: ---- / ---- | Jitter: ±0 RPM")
        self.canvas.draw_idle()

    def update(self, rpm, confidence=0):
        now = time.time()
        if self.start_time is None:
            self.start_time = now

        t_elapsed = now - self.start_time

        if rpm is not None and rpm > 0:
            self.time_buffer.append(t_elapsed)
            self.rpm_buffer.append(rpm)
            self.confidence_buffer.append(confidence)

        if len(self.time_buffer) < 2:
            return

        t_arr = np.array(self.time_buffer)
        rpm_arr = np.array(self.rpm_buffer)

        # Filter out points older than history_seconds
        valid_mask = t_arr >= (t_elapsed - self.history_seconds)
        if not np.any(valid_mask):
            return

        t_win = t_arr[valid_mask]
        rpm_win = rpm_arr[valid_mask]

        if len(rpm_win) < 2:
            return

        mean_val = float(np.mean(rpm_win))
        min_val = float(np.min(rpm_win))
        max_val = float(np.max(rpm_win))
        std_val = float(np.std(rpm_win))
        current_rpm = float(rpm_win[-1])

        self.line_rpm.set_data(t_win, rpm_win)
        self.line_mean.set_data([t_win[0], t_win[-1]], [mean_val, mean_val])

        self.stats_text.set_text(
            f"Live: {current_rpm:.0f} RPM  |  Avg: {mean_val:.0f} RPM  |  "
            f"Range: {min_val:.0f} - {max_val:.0f}  |  Jitter: ±{std_val:.1f} RPM"
        )

        # Update axis bounds
        self.axis.set_xlim(max(0.0, t_elapsed - self.history_seconds), max(self.history_seconds, t_elapsed + 2.0))
        y_padding = max(200.0, (max_val - min_val) * 0.25)
        self.axis.set_ylim(max(0, min_val - y_padding), max_val + y_padding)

        self.canvas.draw_idle()
