import matplotlib
matplotlib.use('TkAgg')  # تفعيل الواجهة التفاعلية للنوافذ

import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np

filename = "record_voix.wav"

# تحميل الملف
y, sr = librosa.load(filename, sr=None)

# 1. الإشارة الزمنية
t = np.arange(len(y)) / sr
Y = np.fft.fft(y)
freqs = np.fft.fftfreq(len(Y), 1/sr)

# 2. حساب STFT للسنوجرام
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
S_db = librosa.amplitude_to_db(S, ref=np.max)

# الرسم البياني
plt.figure(figsize=(12, 10))

# رسم الموجة الزمنية
plt.subplot(3, 1, 1)
plt.plot(t, y)
plt.title("Onde temporelle")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.grid(True)

# رسم طيف الترددات FFT
plt.subplot(3, 1, 2)
plt.plot(freqs[:len(freqs)//2], np.abs(Y[:len(Y)//2]))
plt.title("Spectre (FFT)")
plt.xlabel("Fréquence (Hz)")
plt.grid(True)

# رسم السبيكتروجرام Spectrogramme
plt.subplot(3, 1, 3)
librosa.display.specshow(S_db, sr=sr, hop_length=256, x_axis='time', y_axis='hz')
plt.title("Spectrogramme (STFT)")
plt.colorbar(format='%+2.0f dB')
plt.tight_layout()
plt.show()