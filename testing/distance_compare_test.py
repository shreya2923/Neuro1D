import numpy as np
import matplotlib.pyplot as plt

def load_s1p(file):
    freq = []
    real = []
    imag = []

    with open(file, 'r') as f:
        for line in f:
            if line.startswith('!') or line.startswith('#') or len(line.strip()) == 0:
                continue

            parts = line.split()

            if len(parts) >= 3:
                freq.append(float(parts[0]))
                real.append(float(parts[1]))
                imag.append(float(parts[2]))

    freq = np.array(freq)
    mag = np.sqrt(np.array(real)**2 + np.array(imag)**2)
    mag_db = 20 * np.log10(mag + 1e-12)

    return freq, mag_db

files = ["4cm.s1p", "6cm.s1p", "8cm.s1p", "10cm.s1p"]

plt.figure(figsize=(10,5))

for f in files:
    freq, sig = load_s1p(f)
    plt.plot(freq, sig, label=f)

plt.legend()
plt.title("Distance Sensitivity Test")
plt.xlabel("Frequency")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.show()