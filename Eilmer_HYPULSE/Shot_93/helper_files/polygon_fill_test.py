import numpy as np
import matplotlib.pyplot as plt

# --- your curved side (profile) from A to B ---
x_prof = np.linspace(0.0, 3.0, 200)
y_prof = 0.2*np.sin(x_prof) + 0.3      # example profile

# Ensure profile runs from A to B (first point = A, last point = B).
# If yours is reversed, uncomment:
# x_prof, y_prof = x_prof[::-1], y_prof[::-1]

A = (x_prof[0],  y_prof[0])            # start point of profile
B = (x_prof[-1], y_prof[-1])           # end point of profile

# --- apex of the triangle (join straight sides here) ---
apex = (1.2, 1.1)

# --- build polygon vertices in order: A -> (profile) -> B -> apex -> (auto-closes to A) ---
poly_x = np.concatenate([x_prof, [apex[0]]])
poly_y = np.concatenate([y_prof, [apex[1]]])

plt.figure()
# Draw guides so you can see the edges
plt.plot(x_prof, y_prof, 'k--', lw=1)                 # curved side
plt.plot([B[0], apex[0]], [B[1], apex[1]], 'k--', lw=1)  # straight side
plt.plot([apex[0], A[0]], [apex[1], A[1]], 'k--', lw=1)  # straight side

# Fill the triangle
plt.fill(poly_x, poly_y, facecolor='C2', edgecolor='k', alpha=0.35, linewidth=1.5)

plt.axis('equal'); plt.tight_layout(); plt.show()
