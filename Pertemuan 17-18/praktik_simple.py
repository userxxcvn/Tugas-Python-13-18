"""
Praktik sederhana: mengenali angka tulisan tangan dengan ANN
5x4 = 20 angka output

Instal sekali saja : py -m pip install scikit-learn matplotlib
Jalankan           : py praktik_sederhana.py
"""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

# 1. Data: 1797 gambar angka 0-9, tiap gambar 8 x 8 piksel
digits = load_digits()
X = digits.data / 16.0      # nilai piksel 0-16 diubah menjadi 0-1
y = digits.target           # jawaban yang benar (angka 0-9)
print("Jumlah gambar:", len(X), "| piksel per gambar:", X.shape[1])

# 2. Bagi data: 80% untuk belajar, 20% untuk ujian
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, random_state=42)

print("Ukuran tabel X_latih :", X_latih.shape)
print("Jumlah isi y_latih   :", y_latih.shape)
print("Variasi angka y_latih:", sorted(set(y_latih)))

# 3. Buat dan latih ANN: 64 input -> 32 neuron -> 10 output
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)
model.fit(X_latih, y_latih)

# 4. Ujian: seberapa benar tebakan model?
print("Akurasi data latih:", round(model.score(X_latih, y_latih), 3))
print("Akurasi data uji  :", round(model.score(X_uji, y_uji), 3))

# 5. Lihat 20 tebakan model - UDAH DIGANTI JADI 5x4
tebakan = model.predict(X_uji[:20])
print("tebakan ", tebakan)
print("ujian ", y_uji[:20])
for i in range(20):
    status = "benar" if tebakan[i] == y_uji[i] else "SALAH"
    print(f"Gambar {i + 1}: asli {y_uji[i]} | tebakan {tebakan[i]} -> {status}")

# INI YANG DIRUBAH: dari (2, 5) jadi (5, 4)
fig, axes = plt.subplots(5, 4, figsize=(10, 12))
for ax, gambar, asli, tebak in zip(axes.ravel(), X_uji[:20], y_uji[:20], tebakan):
    ax.imshow(gambar.reshape(8, 8), cmap="gray_r")
    ax.set_title(f"asli {asli} | tebak {tebak}", fontsize=10,
                 color="green" if asli == tebak else "red")
    ax.axis("off")
plt.tight_layout()
plt.savefig("hasil_tebakan_20.png")
print("Gambar disimpan: hasil_tebakan_20.png")
plt.show()
# Output sudah disimpan di file hasil_tebakan_20.png, silakan buka file tersebut untuk melihat hasilnya.