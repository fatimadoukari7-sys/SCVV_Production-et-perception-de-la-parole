import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_audio_analysis(y, sr, label="Enregistrement", save_path=None):
    t = np.arange(len(y)) / sr
    N = len(y)

    # Spectre (FFT avec fenêtre de Hann)
    window = np.hanning(N)
    Y = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(N, d=1/sr)
    amp = 2 * np.abs(Y) / (np.sum(window) + 1e-12)
    amp_db = 20 * np.log10(amp + 1e-12)

    # Spectrogramme
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(t, y, linewidth=0.7)
    axes[0].set_title(f"{label} — onde temporelle")
    axes[0].set_xlabel("Temps (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    axes[1].plot(freqs, amp_db, linewidth=0.7)
    axes[1].set_xlim(0, sr / 2)
    axes[1].set_title("Spectre d'amplitude")
    axes[1].set_xlabel("Fréquence (Hz)")
    axes[1].set_ylabel("Amplitude (dB)")
    axes[1].grid(True)

    img = librosa.display.specshow(
        S_db, sr=sr, hop_length=256,
        x_axis="time", y_axis="hz", ax=axes[2]
    )
    axes[2].set_title("Spectrogramme (dB)")
    fig.colorbar(img, ax=axes[2], format="%+2.0f dB")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)   # حفظ الصورة
    plt.show()
    plt.close(fig)


# --- تحميل الملفات الصوتية (عدّل أسماء الملفات) ---
y_tel, sr_tel = librosa.load("record_tel.wav", sr=None, mono=True)
y_pc, sr_pc_file = librosa.load("record_pc.wav", sr=None, mono=True)

plot_audio_analysis(y_tel, sr_tel, "Téléphone", save_path="analyse_telephone.png")
plot_audio_analysis(y_pc, sr_pc_file, "PC", save_path="analyse_pc.png")