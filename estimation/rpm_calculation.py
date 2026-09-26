def calculate_rpm(bpf, blade_count):
    if bpf is None or blade_count<= 0:
        return None

    return (
        bpf * 60.0 / blade_count
    )

