import numpy as np

ORIG_MAP = {
    "Energy_kWh": "Previous_Day_kWh",
    "Reactive_kVARh": "Prev_Reactive_kVARh",
    "Voltage_Mean": "Prev_Voltage_Mean",
    "Intensity_Mean": "Prev_Intensity_Mean",
    "Sub1_kWh": "Prev_Sub1_kWh",
    "Sub2_kWh": "Prev_Sub2_kWh",
    "Sub3_kWh": "Prev_Sub3_kWh",
}
ORIGINAL_FEATURES = list(ORIG_MAP.values())

FINAL_18_FEATURES = [
    "Prev_Sub3_kWh", "Prev_Unmetered_kWh", "Thermal_Base_kWh", "Prev_Sub1_Log",
    "Prev_Sub2_Log", "Lag_2_kWh", "Lag_7_kWh", "Rolling_Mean_7d", "EWMA_7d_kWh",
    "Rolling_Median_7d", "Rolling_Std_7d", "Is_Weekend", "DOW_sin", "DOW_cos",
    "Month_sin", "Month_cos", "DOY_cos", "Weekend_x_MonthCos",
]

def build_causal_features(daily_table, min_coverage=0.90):
    fe = daily_table.copy()
    for raw_c, lag_c in ORIG_MAP.items():
        fe[lag_c] = fe[raw_c].shift(1)
    fe["Previous_Day_Coverage"] = fe["Coverage"].shift(1)

    causal_e = fe["Energy_kWh"].ffill()
    past_1d = causal_e.shift(1)

    fe["Prev_Adjusted_kWh"] = fe["Previous_Day_kWh"] / fe["Previous_Day_Coverage"]
    fe["Prev_Unmetered_kWh"] = (
        fe["Previous_Day_kWh"] - fe["Prev_Sub1_kWh"] - fe["Prev_Sub2_kWh"] - fe["Prev_Sub3_kWh"]
    ).clip(lower=0.0)
    fe["Thermal_Base_kWh"] = fe["Prev_Sub3_kWh"] + fe["Prev_Unmetered_kWh"]
    fe["Prev_Sub1_Log"] = np.log1p(fe["Prev_Sub1_kWh"])
    fe["Prev_Sub2_Log"] = np.log1p(fe["Prev_Sub2_kWh"])

    fe["Lag_2_kWh"] = causal_e.shift(2).fillna(past_1d)
    fe["Lag_3_kWh"] = causal_e.shift(3).fillna(fe["Lag_2_kWh"])
    fe["Lag_7_kWh"] = causal_e.shift(7).fillna(past_1d.expanding().mean())

    fe["Rolling_Mean_3d"] = past_1d.rolling(3, min_periods=1).mean()
    fe["Rolling_Mean_7d"] = past_1d.rolling(7, min_periods=1).mean()
    fe["Rolling_Mean_14d"] = past_1d.rolling(14, min_periods=1).mean()
    fe["Rolling_Std_7d"] = past_1d.rolling(7, min_periods=2).std().fillna(0.0)
    fe["EWMA_7d_kWh"] = past_1d.ewm(span=7, min_periods=1).mean()
    fe["Rolling_Median_7d"] = past_1d.rolling(7, min_periods=1).median()

    dow = fe.index.day_of_week
    month = fe.index.month
    doy = fe.index.day_of_year
    fe["Is_Weekend"] = (dow >= 5).astype(float)
    fe["DOW_sin"] = np.sin(2 * np.pi * dow / 7.0)
    fe["DOW_cos"] = np.cos(2 * np.pi * dow / 7.0)
    fe["Month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    fe["Month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
    fe["DOY_cos"] = np.cos(2 * np.pi * (doy - 15) / 365.25)
    fe["Weekend_x_MonthCos"] = fe["Is_Weekend"] * fe["Month_cos"]

    valid = fe[(fe["Coverage"] >= min_coverage) & (fe["Previous_Day_Coverage"] >= min_coverage)].dropna(
        subset=["Energy_kWh", "Previous_Day_kWh"]
    ).copy()
    return valid
