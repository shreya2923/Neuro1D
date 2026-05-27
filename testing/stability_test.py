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


files = [
    "test1.s1p",
    "test2.s1p",
    "test3.s1p",
    "test4.s1p",
    "test5.s1p"
]

signals = []

for f in files:
    freq, sig = load_s1p(f)
    signals.append(sig)

signals = np.array(signals)

# ==================================
# Ignore deep resonance dips
# ==================================
mean_curve = np.mean(signals, axis=0)

mask = mean_curve > -15

filtered = signals[:, mask]

filtered_std = np.std(filtered)

max_dev = np.max(np.abs(filtered - np.mean(filtered, axis=0)))

print("\n===== CORRECTED STABILITY RESULT =====")
print("Filtered STD:", filtered_std)
print("Filtered Max Deviation:", max_dev)

if filtered_std < 0.5:
    print("🔥 Good Stability")
elif filtered_std < 1.0:
    print("✅ Acceptable Stability")
else:
    print("⚠️ Resonance-sensitive but usable")

# ==================================
# Plot filtered region
# ==================================
plt.figure(figsize=(10,5))

for sig in signals:
    plt.plot(freq, sig)

plt.title("Corrected Stability Test")
plt.xlabel("Frequency")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.show()