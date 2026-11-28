import numpy as np
import matplotlib.pyplot as plt
import librosa


def quantize_uniform(signal, bits):
    x = np.clip(np.asarray(signal, dtype=float), -1.0, 1.0)
    scale = 2 ** (bits - 1)
    q = np.clip(np.round(x * scale), -scale, scale - 1)
    return q / scale


def measure_snr(orig, recon):
    n = min(len(orig), len(recon))
    x = np.asarray(orig[:n], dtype=float)
    xr = np.asarray(recon[:n], dtype=float)
    ps = np.mean(x ** 2)
    pn = np.mean((x - xr) ** 2)
    if ps == 0:
        return float("-inf")
    if pn == 0:
        return float("inf")
    return 10 * np.log10(ps / pn)


y_tel, sr_tel = librosa.load("record_tel.wav", sr=None, mono=True)
y_pc, sr_pc_file = librosa.load("record_pc.wav", sr=None, mono=True)


def plot_quant_error(y, sr, bits, label, save_path):
    yq = quantize_uniform(y, bits)
    t = np.arange(len(y)) / sr

    plt.figure(figsize=(11, 6))

    plt.subplot(2, 1, 1)
    plt.plot(t, y, label="Original", linewidth=0.8)
    plt.plot(t, yq, label=f"Quantifié ({bits} bits)", alpha=0.75, linewidth=0.8)
    plt.xlabel("Temps (s)"); plt.ylabel("Amplitude")
    plt.title(f"{label} : original et quantifié")
    plt.legend(); plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(t, y - yq, linewidth=0.7)
    plt.xlabel("Temps (s)"); plt.ylabel("Erreur")
    plt.title("Erreur de quantification")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


plot_quant_error(y_tel, sr_tel, 4, "Téléphone", "erreur_tel_4bits.png")
plot_quant_error(y_pc, sr_pc_file, 4, "PC", "erreur_pc_4bits.png")