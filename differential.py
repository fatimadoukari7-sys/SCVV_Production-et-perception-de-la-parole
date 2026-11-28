import soundfile as sf
import numpy as np

# 1. دالة تحميل الصوت
def load_audio_mono(filename):
    try:
        audio, sr = sf.read(filename)

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        audio = np.asarray(audio, dtype=np.float32)

        if len(audio) == 0:
            raise ValueError(f"Fichier audio vide : {filename}")

        return audio, sr

    except FileNotFoundError:
        raise FileNotFoundError(f"Fichier introuvable : {filename}")


# تحميل ملف الهاتف
y_tel, sr_tel = load_audio_mono("record_tel.wav")


# 2. حساب SNR
def measure_snr(orig, recon):
    n = min(len(orig), len(recon))

    x = np.asarray(orig[:n], dtype=float)
    xr = np.asarray(recon[:n], dtype=float)

    noise = x - xr

    ps = np.mean(x ** 2)
    pn = np.mean(noise ** 2)

    if ps == 0:
        return float("-inf")

    if pn == 0:
        return float("inf")

    return 10 * np.log10(ps / pn)


# 3. التشفير التفاضلي المبسط
def simple_differential_demo(signal, bits=4):

    if not 2 <= bits <= 16:
        raise ValueError("bits doit être compris entre 2 et 16")

    x = np.clip(np.asarray(signal, dtype=float), -1.0, 1.0)

    step = 1.0 / (2 ** (bits - 1))

    pred = 0.0
    recon = np.zeros_like(x)

    for i, sample in enumerate(x):

        err = sample - pred

        qerr = np.clip(
            np.round(err / step) * step,
            -1.0,
            1.0
        )

        rec = np.clip(pred + qerr, -1.0, 1.0)

        recon[i] = rec
        pred = rec

    return recon


# 4. تنفيذ التجربة
recon_tel = simple_differential_demo(y_tel, bits=4)

print(
    "SNR de la démonstration différentielle :",
    f"{measure_snr(y_tel, recon_tel):.2f} dB"
)