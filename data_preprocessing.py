import os
import zipfile
import urllib.request
import pandas as pd

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
RAW_NUM_COLS = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]

def download_and_load_raw(data_dir="./data/raw"):
    os.makedirs(data_dir, exist_ok=True)
    txt_path = os.path.join(data_dir, "household_power_consumption.txt")
    if not os.path.exists(txt_path):
        zip_path = os.path.join(data_dir, "household_power_consumption.zip")
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    return pd.read_csv(txt_path, sep=";", na_values=["?"], low_memory=False)

def aggregate_daily(df_raw):
    df = df_raw.copy()
    for col in RAW_NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["Datetime"] + RAW_NUM_COLS).sort_values("Datetime").set_index("Datetime")

    daily = pd.DataFrame({
        "Energy_kWh": df["Global_active_power"].resample("D").sum(min_count=1) / 60.0,
        "Reactive_kVARh": df["Global_reactive_power"].resample("D").sum(min_count=1) / 60.0,
        "Voltage_Mean": df["Voltage"].resample("D").mean(),
        "Intensity_Mean": df["Global_intensity"].resample("D").mean(),
        "Sub1_kWh": df["Sub_metering_1"].resample("D").sum(min_count=1) / 1000.0,
        "Sub2_kWh": df["Sub_metering_2"].resample("D").sum(min_count=1) / 1000.0,
        "Sub3_kWh": df["Sub_metering_3"].resample("D").sum(min_count=1) / 1000.0,
        "Valid_Minutes": df["Global_active_power"].resample("D").count(),
    })
    daily["Coverage"] = daily["Valid_Minutes"] / 1440.0
    return daily
