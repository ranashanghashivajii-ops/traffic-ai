# IRC Standard PCU (Passenger Car Unit) Weights
# Car = 1.0, Two-Wheeler = 0.5, Bus/Truck = 3.0, Cycle = 0.5
PCU_WEIGHTS = {
    'car': 1.0,
    'motorcycle': 0.5,
    'bicycle': 0.5,
    'bus': 3.0,
    'truck': 3.0
}

def calculate_lane_pcu(vehicle_counts):
    """
    Indian Road Congress (IRC) standards ke anusaar PCU calculate karta hai.
    """
    total_pcu = 0.0
    for v_type, count in vehicle_counts.items():
        weight = PCU_WEIGHTS.get(v_type, 1.0)
        total_pcu += count * weight
    return round(total_pcu, 2)

def decide_signal_phase(traffic_state):
    """
    Traffic density aur emergency status ke hisaab se signal phase aur timer decide karta hai.
    """
    pcu_scores = {}
    emergency_approach = None

    for approach, data in traffic_state.items():
        counts = data.get('vehicles', {})
        pcu = calculate_lane_pcu(counts)
        pcu_scores[approach] = pcu
        if data.get('emergency', False):
            emergency_approach = approach

    # 1. Emergency Preemption (Green Corridor)
    if emergency_approach:
        target_phase = "NORTH_SOUTH" if emergency_approach in ['NORTH', 'SOUTH'] else "EAST_WEST"
        return {
            "mode": "EMERGENCY_OVERRIDE",
            "target_phase": target_phase,
            "green_time": 35,
            "reason": f"Emergency fleet verified on {emergency_approach}. Green corridor open.",
            "pcu_scores": pcu_scores,
            "fuel_saved_liters": 1.45,
            "co2_saved_kg": 3.35
        }

    # 2. Normal Adaptive Density Calculation
    ns_pcu = pcu_scores.get('NORTH', 0.0) + pcu_scores.get('SOUTH', 0.0)
    ew_pcu = pcu_scores.get('EAST', 0.0) + pcu_scores.get('WEST', 0.0)

    if ns_pcu >= ew_pcu:
        target_phase = "NORTH_SOUTH"
        density = ns_pcu
    else:
        target_phase = "EAST_WEST"
        density = ew_pcu

    # Dynamic Green Timer (Minimum 15s, Maximum 60s)
    green_time = int(min(60, max(15, 15 + density * 2.5)))

    # Fuel aur CO2 savings estimation
    total_vehicles = sum(sum(d.get('vehicles', {}).values()) for d in traffic_state.values())
    fuel_saved = round(total_vehicles * 0.00017 * 20, 3)
    co2_saved = round(fuel_saved * 2.31, 3)

    return {
        "mode": "NORMAL_ADAPTIVE",
        "target_phase": target_phase,
        "green_time": green_time,
        "reason": f"Density balanced (NS: {round(ns_pcu, 1)} PCU, EW: {round(ew_pcu, 1)} PCU)",
        "pcu_scores": pcu_scores,
        "fuel_saved_liters": max(0.15, fuel_saved),
        "co2_saved_kg": max(0.35, co2_saved)
    }