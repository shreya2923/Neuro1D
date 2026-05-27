import numpy as np
import matplotlib.pyplot as plt

def load_s1p(file):
    freq = []
    real = []
    imag = []

    with open(file, 'r') as f:
        for line in f:
            line = line.strip()

            if line.startswith('!') or line.startswith('#') or len(line) == 0:
                continue

            parts = line.split()

            if len(parts) >= 3:
                freq.append(float(parts[0]))
                real.append(float(parts[1]))
                imag.append(float(parts[2]))

    freq = np.array(freq)
    real = np.array(real)
    imag = np.array(imag)

    mag = np.sqrt(real**2 + imag**2)
    mag_db = 20 * np.log10(mag + 1e-12)

    return freq, mag_db

# ===============================
# LOAD FILES
# ===============================
freq_air, air = load_s1p("air.s1p")
freq_phantom, phantom = load_s1p("nas.s1p")

# ===============================
# DIFFERENCE
# ===============================
difference = phantom - air

print("Mean difference:", np.mean(np.abs(difference)))

# ===============================
# PLOT
# ===============================
plt.figure(figsize=(10,5))
plt.plot(freq_air, air, label='Air')
plt.plot(freq_phantom, phantom, label='Phantom')

plt.legend()
plt.title("Air vs Phantom Comparison")
plt.xlabel("Frequency")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.show()