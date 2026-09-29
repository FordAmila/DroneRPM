import numpy as np


def bpf_to_rpm(
    bpf,
    blade_count=2
):
    """
    Convert Blade Passing Frequency (BPF) to RPM.

    RPM = BPF * 60 / blade_count
    """

    if bpf is None:
        return None

    if blade_count <= 0:
        return None

    bpf = float(bpf)

    if bpf <= 0:
        return None

    return float(
        bpf * 60.0 / blade_count
    )


def rpm_to_bpf(
    rpm,
    blade_count=2
):
    """
    Convert RPM to Blade Passing Frequency.

    BPF = RPM * blade_count / 60
    """

    if rpm is None:
        return None

    if blade_count <= 0:
        return None

    rpm = float(rpm)

    if rpm <= 0:
        return None

    return float(
        rpm * blade_count / 60.0
    )


def calculate_rpm(
    bpf,
    blade_count=2,
    min_rpm=500,
    max_rpm=30000
):
    """
    Convert BPF to RPM and validate the result.
    """

    rpm = bpf_to_rpm(
        bpf,
        blade_count=blade_count
    )

    if rpm is None:
        return None

    if rpm < min_rpm:
        return None

    if rpm > max_rpm:
        return None

    return rpm


def validate_rpm(
    rpm,
    min_rpm=500,
    max_rpm=30000
):
    """
    Check whether an RPM value is physically
    inside the configured operating range.
    """

    if rpm is None:
        return False

    try:
        rpm = float(rpm)
    except (TypeError, ValueError):
        return False

    return (
        min_rpm <= rpm <= max_rpm
    )


def calculate_rpm_error(
    estimated_rpm,
    actual_rpm
):
    """
    Calculate percentage RPM error.

    Error (%) =
        |Actual - Estimated| / Actual * 100
    """

    if estimated_rpm is None:
        return None

    if actual_rpm is None:
        return None

    actual_rpm = float(actual_rpm)

    if abs(actual_rpm) < 1e-12:
        return None

    estimated_rpm = float(
        estimated_rpm
    )

    return float(
        abs(
            actual_rpm -
            estimated_rpm
        ) /
        abs(actual_rpm)
        * 100.0
    )


def calculate_signed_rpm_error(
    estimated_rpm,
    actual_rpm
):
    """
    Calculate signed RPM error.

    Positive  -> estimate is too high
    Negative  -> estimate is too low
    """

    if estimated_rpm is None:
        return None

    if actual_rpm is None:
        return None

    actual_rpm = float(actual_rpm)

    if abs(actual_rpm) < 1e-12:
        return None

    return float(
        (
            float(estimated_rpm) -
            actual_rpm
        ) /
        actual_rpm
        * 100.0
    )


class RPMSmoother:
    """
    Smooth RPM estimates over time.

    Uses an exponential moving average (EMA):

        smoothed =
            alpha * new +
            (1-alpha) * previous

    Larger alpha:
        faster response

    Smaller alpha:
        smoother output
    """

    def __init__(
        self,
        alpha=0.30,
        max_jump_percent=25.0
    ):

        self.alpha = float(
            np.clip(
                alpha,
                0.01,
                1.0
            )
        )

        self.max_jump_percent = float(
            max(
                0.0,
                max_jump_percent
            )
        )

        self.previous_rpm = None

    def reset(self):
        """
        Clear the previous estimate.
        """

        self.previous_rpm = None

    def update(
        self,
        rpm
    ):
        """
        Add a new RPM measurement and
        return the smoothed value.
        """

        if rpm is None:
            return self.previous_rpm

        try:
            rpm = float(rpm)
        except (TypeError, ValueError):
            return self.previous_rpm

        if rpm <= 0:
            return self.previous_rpm

        # First valid measurement
        if self.previous_rpm is None:

            self.previous_rpm = rpm

            return rpm

        # -------------------------------------------------
        # Reject extremely large frame-to-frame jumps.
        # -------------------------------------------------

        if self.max_jump_percent > 0:

            difference = abs(
                rpm -
                self.previous_rpm
            )

            percent_change = (
                difference /
                max(
                    abs(
                        self.previous_rpm
                    ),
                    1e-12
                )
                * 100.0
            )

            if percent_change > self.max_jump_percent:

                # Limit the new measurement to the
                # maximum allowed movement.

                direction = (
                    1.0
                    if rpm >
                    self.previous_rpm
                    else -1.0
                )

                maximum_change = (
                    abs(
                        self.previous_rpm
                    )
                    *
                    self.max_jump_percent
                    /
                    100.0
                )

                rpm = (
                    self.previous_rpm
                    +
                    direction *
                    maximum_change
                )

        # -------------------------------------------------
        # Exponential moving average
        # -------------------------------------------------

        smoothed = (
            self.alpha * rpm
            +
            (1.0 - self.alpha)
            *
            self.previous_rpm
        )

        self.previous_rpm = float(
            smoothed
        )

        return self.previous_rpm


def median_rpm(
    rpm_values
):
    """
    Calculate a robust median RPM estimate
    from several recent measurements.
    """

    if rpm_values is None:
        return None

    values = []

    for value in rpm_values:

        if value is None:
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if value > 0:
            values.append(value)

    if not values:
        return None

    return float(
        np.median(values)
    )


def mean_rpm(
    rpm_values
):
    """
    Calculate the average RPM from
    valid measurements.
    """

    if rpm_values is None:
        return None

    values = []

    for value in rpm_values:

        if value is None:
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if value > 0:
            values.append(value)

    if not values:
        return None

    return float(
        np.mean(values)
    )


def rpm_statistics(
    rpm_values
):
    """
    Return basic statistics for a group
    of RPM measurements.
    """

    if rpm_values is None:
        return None

    values = []

    for value in rpm_values:

        if value is None:
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if value > 0:
            values.append(value)

    if not values:
        return None

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(
            np.mean(values)
        ),
        "median": float(
            np.median(values)
        ),
        "minimum": float(
            np.min(values)
        ),
        "maximum": float(
            np.max(values)
        ),
        "std": float(
            np.std(values)
        ),
        "count": int(
            len(values)
        )
    }