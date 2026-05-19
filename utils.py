import pandas as pd
import os

CHINESE_TO_ENGLISH = {
    '供油压力PT2_MPa': 'inlet_pressure',
    '控制口压力PT3_MPa': 'control_port_pressure',
    '排油口压力PT4_MPa': 'drain_pressure',
    '出油口压力PT5_MPa': 'output_pressure',
    '振动X_m/s2': 'x_vibration',
    '振动Y_m/s2': 'y_vibration',
    '振动Z_m/s2': 'z_vibration',
    '排油流量FM1_L/h': 'output_flow',
    '回油流量FM2_L/h': 'drain_flow',
    '转速_RPM': 'speed',
    '转矩_N.M': 'torque',
}

ENGLISH_TO_STANDARD = {
    'Inlet pressure': 'inlet_pressure',
    'Control port pressure': 'control_port_pressure',
    'Drain pressure': 'drain_pressure',
    'Output pressure': 'output_pressure',
    'X vibration': 'x_vibration',
    'Y vibration': 'y_vibration',
    'Z vibration': 'z_vibration',
    'Output flow': 'output_flow',
    'Drain flow': 'drain_flow',
    'Speed': 'speed',
    'Torque': 'torque',
}

FILE_FAULT_MAP = {
    'healthy': 'Healthy',
    'bearbush': 'Bear Bush Wear',
    'piston_wear': 'Piston Wear',
    'valve_wear': 'Valve Wear',
}

SENSOR_COLS = list(CHINESE_TO_ENGLISH.values())


def detect_fault(filepath):
    fname = os.path.basename(filepath).lower()
    for prefix, label in FILE_FAULT_MAP.items():
        if fname.startswith(prefix):
            return label
    return 'Unknown'


def clean_chunk(df, filepath):
    # Drop all Time columns (duplicates, not sensor measurements)
    time_cols = [c for c in df.columns if c.startswith('Time')]
    df = df.drop(columns=time_cols, errors='ignore')
    
    # Rename columns: try Chinese first (backward compatibility), then English
    df = df.rename(columns=CHINESE_TO_ENGLISH)
    df = df.rename(columns=ENGLISH_TO_STANDARD)

    # Keep only relevant columns
    keep_cols = [c for c in SENSOR_COLS if c in df.columns]
    df = df[keep_cols]

    # Convert to numeric safely
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop bad rows
    df.dropna(inplace=True)

    # Add fault label
    df['fault'] = detect_fault(filepath)

    return df