# This script recreates a characteristic-diagram figure similar to the provided image.
# It saves the output to /mnt/data/characteristics_diagram.png

import numpy as np
import matplotlib.pyplot as plt

# --- Figure & axis ---
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

# Coordinate system
x0, x1, x_max = 0.0, 5.0, 9.5
t0, t1, t_max = 0.0, 3.0, 5.6

ax.set_xlim(x0, x_max)
ax.set_ylim(t0, t_max)

# Hide ticks and spines to mimic the textbook-style axes box
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.set_xticks([])
ax.set_yticks([])

# Draw the outer rectangle border
ax.spines["left"].set_linewidth(1.5)
ax.spines["bottom"].set_linewidth(1.5)

# Draw the vertical and horizontal reference lines at x1 and t1
ax.vlines(x1, t0, t1, linewidth=1.2, color="black")
ax.hlines(t1, x0+0.2, x1, linewidth=1.2, color="black")

# Annotate axes labels x and t
ax.text(x_max-0.2, -0.18, r"$x$", va="top", ha="right", fontsize=14)
ax.text(-0.15, t_max-0.1, r"$t$", va="top", ha="right", rotation=0, fontsize=14)

# Annotate x1 and t1
ax.text(x1, -0.18, r"$x_1$", ha="center", va="top", fontsize=12)
ax.text(-0.1, t1, r"$t_1$", ha="right", va="center", fontsize=12)

# Intersection point (x1, t1)
ax.plot([x1], [t1], marker="o", markersize=8, color="black")

# --- Dashed characteristics with a shared time range ---
# Choose a single common start/end time for BOTH curves
t_start = max(t0 + 0.25, t1 - 1.9)   # keep inside the frame
t_end   = min(t_max - 0.75, t1 + 1.8)
t_common = np.linspace(t_start, t_end, 400)

# Two gently curved shapes that cross at (x1, t1):
#   C- : locally decreasing x with t near the intersection
#   C+ : locally increasing x with t near the intersection
# Adjust slopes/curvatures to taste; both use the SAME t_common,
# so they begin and end at the SAME vertical positions.
s = t_common - t1
x_Cminus = x1 - 1.05*s + -0.18*s**2   # C- (orange)
x_Cplus  = x1 + 1.05*s - -0.18*s**2   # C+ (blue)

# Draw (no masking, so shared t-bounds are preserved visually)
ax.plot(x_Cminus, t_common, linestyle=(0, (6, 6)), linewidth=2.5)
ax.plot(x_Cplus,  t_common, linestyle=(0, (6, 6)), linewidth=2.5)



# Labels and arrows
# C- label, its dx/dt, and compatibility equation
ax.annotate(r"$C_-$ characteristic line, with $\dfrac{dx}{dt}=u-a$",
            xy=(x1-1.4, t1+1.2), xycoords="data",
            xytext=(1.4, t_max-0.2), textcoords="data",
            arrowprops=dict(arrowstyle="->", lw=1.0),
            fontsize=12)

ax.text(1.4, t_max+0.4, r"Compatibility equation: $du-\dfrac{dp}{\rho a}=0$",
        fontsize=12)

# C+ label, its dx/dt, and compatibility equation
ax.annotate(r"$C_+$ characteristic line, with $\dfrac{dx}{dt}=u+a$",
            xy=(x1+0.7, t1+0.4), xycoords="data",
            xytext=(x1+1.6, t_max-2), textcoords="data",
            arrowprops=dict(arrowstyle="->", lw=1.0),
            fontsize=12)

ax.text(x1+1.6, t_max-2.6, r"Compatibility equation: $du+\dfrac{dp}{\rho a}=0$",
        fontsize=12)

# Save & show
out_path = "characteristics_diagram.png"
plt.savefig(out_path, bbox_inches="tight", dpi=800)
out_path
plt.show()
