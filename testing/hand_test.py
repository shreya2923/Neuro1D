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

            # Skip header/comments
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

    # Convert RI → magnitude
    magnitude = np.sqrt(real**2 + imag**2)

    # Convert to dB
    magnitude_db = 20 * np.log10(magnitude + 1e-12)

    return freq, magnitude_db


# ==========================================
# LOAD AIR AND HAND FILES
# ==========================================
freq_air, air = load_s1p("air.s1p")
freq_hand, hand = load_s1p("hand.s1p")

# ==========================================
# CALCULATE DIFFERENCE
# ==========================================
difference = hand - air
mean_diff = np.mean(np.abs(difference))

# ==========================================
# MAXIMUM SENSITIVITY FREQUENCY
# ==========================================
max_idx = np.argmax(np.abs(difference))
max_freq = freq_air[max_idx]
max_value = difference[max_idx]

# ==========================================
# PRINT RESULTS
# ==========================================
print("\n===== HAND TEST RESULTS =====")
print("Mean Difference:", mean_diff)
print("Maximum Sensitivity Frequency:", max_freq)
print("Maximum Difference:", max_value)

# ==========================================
# SIGNAL INTERPRETATION
# ==========================================
if mean_diff < 0.3:
    print("⚠️ Weak hand detection")
elif mean_diff < 1.0:
    print("✅ Moderate hand detection")
else:
    print("🔥 Strong hand detection")

# ==========================================
# PLOT COMPARISON
# ==========================================
plt.figure(figsize=(10,5))
plt.plot(freq_air, air, label='Air')
plt.plot(freq_hand, hand, label='Hand')

plt.legend()
plt.title("Hand Detection Test")
plt.xlabel("Frequency")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.show()

# ==========================================
# PLOT DIFFERENCE
# ==========================================
plt.figure(figsize=(10,5))
plt.plot(freq_air, difference)

plt.title("Hand Effect Difference")
plt.xlabel("Frequency")
plt.ylabel("Difference (dB)")
plt.grid(True)
plt.show()