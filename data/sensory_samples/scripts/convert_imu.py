"""Convert IMU/joint CSV logs into windowed (N,T) arrays for the repo.

Input CSV format (example):
  timestamp, left_wrist_x, left_wrist_y, left_wrist_z, right_wrist_x, ...

Outputs a .npz with arrays `somatosensory` shaped (N_windows, N_sensors, T).

Usage:
    python data/sensory_samples/scripts/convert_imu.py path/to/log.csv out.npz

This script requires pandas.
"""
from __future__ import annotations

import sys
import os
import numpy as np
import pandas as pd


def resample_to_rate(df: pd.DataFrame, time_col: str, rate: float):
    # time_col in seconds
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], unit='s')
    df = df.set_index(time_col)
    # resample at rate (Hz)
    resampled = df.resample(f"{int(1000/rate)}L").mean().interpolate()
    # convert index back to seconds
    resampled = resampled.reset_index()
    resampled[time_col] = resampled[time_col].astype('int64') / 1e9
    return resampled


def windows_from_df(df: pd.DataFrame, sensor_cols: list[str], time_col: str, window_len: int, step: int):
    arr = df[sensor_cols].values  # (T_total, N_sensors)
    n_steps = (arr.shape[0] - window_len) // step + 1
    windows = np.stack([arr[i*step:i*step+window_len].T for i in range(n_steps)], axis=0)
    # result: (n_windows, N_sensors, window_len)
    return windows


def main():
    if len(sys.argv) < 3:
        print("Usage: convert_imu.py input.csv out.npz [--rate 100] [--window 16] [--step 8]")
        return
    infile = sys.argv[1]
    outfile = sys.argv[2]
    rate = 100.0
    window = 16
    step = 8
    # simple arg parsing
    for i, a in enumerate(sys.argv):
        if a == '--rate' and i+1 < len(sys.argv):
            rate = float(sys.argv[i+1])
        if a == '--window' and i+1 < len(sys.argv):
            window = int(sys.argv[i+1])
        if a == '--step' and i+1 < len(sys.argv):
            step = int(sys.argv[i+1])

    df = pd.read_csv(infile)
    # expect a time column called 'timestamp' in seconds; otherwise use first col
    time_col = 'timestamp' if 'timestamp' in df.columns else df.columns[0]
    # sensor columns are everything except time
    sensor_cols = [c for c in df.columns if c != time_col]

    resampled = resample_to_rate(df, time_col, rate)
    windows = windows_from_df(resampled, sensor_cols, time_col, window, step)

    np.savez_compressed(outfile, somatosensory=windows, sensor_cols=np.array(sensor_cols))
    print(f"Wrote {outfile}: somatosensory shape={windows.shape}")


if __name__ == '__main__':
    main()
