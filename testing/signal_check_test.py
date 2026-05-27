import numpy as np
import matplotlib.pyplot as plt

# ===============================
# LOAD S1P FILE (RI FORMAT)
# ===============================
file_path = "live_sweeps/nas.s1p"

freq = []
real = []
imag = []

with open(file_path, 'r') as f:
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

# ===============================
# CALCULATE MAGNITUDE
# ===============================
magnitude = np.sqrt(real**2 + imag**2)

# ===============================
# CONVERT TO dB
# ===============================
magnitude_db = 20 * np.log10(magnitude + 1e-12)

# ===============================
# SIGNAL STATISTICS
# ===============================
print("\nSignal Statistics:")
print("Minimum dB:", np.min(magnitude_db))
print("Maximum dB:", np.max(magnitude_db))
print("Mean dB:", np.mean(magnitude_db))
print("Std Dev:", np.std(magnitude_db))

# ===============================
# VALIDITY CHECK
# ===============================
if np.std(magnitude_db) < 0.01:
    print("\n⚠️ Signal almost constant")
else:
    print("\n✅ Valid RF signal detected")

# ===============================
# PLOT
# ===============================
plt.figure(figsize=(10,5))
plt.plot(freq, magnitude_db)

plt.title("NanoVNA Correct Signal Magnitude (dB)")
plt.xlabel("Frequency")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.show()