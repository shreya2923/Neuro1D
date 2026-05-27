import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# FUNCTION TO LOAD S1P (RI FORMAT)
# ==========================================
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

    magnitude = np.sqrt(real**2 + imag**2)
    magnitude_db = 20 * np.log10(magnitude + 1e-12)

    return freq, magnitude_db


# ==========================================
# LOAD FILES
# ==========================================
freq_air, air = load_s1p("air.s1p")
freq_test, test = load_s1p("hand.s1p")   # change to hand.s1p if needed

# ==========================================
# DIFFERENCE
# ==========================================
difference = test - air

# ==========================================
# MAXIMUM SENSITIVITY
# ==========================================
max_idx = np.argmax(np.abs(difference))

max_freq = freq_air[max_idx]
max_diff = difference[max_idx]

# ==========================================
# PRINT RESULTS
# ==========================================
print("\n===== FREQUENCY SENSITIVITY TEST =====")
print("Maximum Sensitivity Frequency:", max_freq)
print("Maximum Difference:", max_diff)

# ==========================================
# INTERPRETATION
# ==========================================
if abs(max_diff) < 1:
    print("⚠️ Low sensitivity")
elif abs(max_diff) < 3:
    print("✅ Moderate sensitivity")
else:
    print("🔥 Strong sensitivity")

# ==========================================
# PLOT DIFFERENCE
# ==========================================
plt.figure(figsize=(10,5))
plt.plot(freq_air, difference)

plt.title("Frequency Sensitivity Test")
plt.xlabel("Frequency")
plt.ylabel("Difference (dB)")
plt.grid(True)
plt.show()

# ==========================================
# MARK MAX POINT
# ==========================================
plt.figure(figsize=(10,5))
plt.plot(freq_air, difference)
plt.scatter(max_freq, max_diff)

plt.title("Maximum Sensitivity Frequency")
plt.xlabel("Frequency")
plt.ylabel("Difference (dB)")
plt.grid(True)
plt.show()