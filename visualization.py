import matplotlib.pyplot as plt

def plot_forecast_overlay(dates, y_true, y_pred_baseline, y_pred_final, save_path=None):
    plt.figure(figsize=(14, 4.8))
    plt.plot(dates, y_true, color="#111111", lw=1.8, label="Aktual Energy_kWh")
    plt.plot(dates, y_pred_baseline, color="#1f77b4", ls="--", lw=1.2, label="M2 Linear Regression (1f)")
    plt.plot(dates, y_pred_final, color="#d62728", ls="-", lw=1.8, label="Final Tuned GBR (Huber)")
    plt.title("Perbandingan Prediksi Konsumsi Energi Listrik Harian pada Testing Set")
    plt.xlabel("Tanggal")
    plt.ylabel("Energy_kWh")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return plt.gcf()
