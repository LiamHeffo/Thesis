import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---- CONFIGURATION ----
num_slugs = 2
slug_indices = [f"{i:04d}" for i in range(num_slugs)]
gif_name = "pressure_evolution.gif"
max_time = 30e-03
max_steps = 50000
# ------------------------

slug_files = {}
pressure_profiles = {}
positions = {}
times = []

print("Loading data from slugs (with moving grid)...")

for slug_id in slug_indices:
    pattern = f"timeslices/slug-{slug_id}-tindx-*-cells.data"
    files = sorted(glob.glob(pattern), key=lambda f: int(f.split("tindx-")[1].split("-")[0]))
    print(f"Slug {slug_id} matched {len(files)} files")

    slug_files[slug_id] = files
    pressure_profiles[slug_id] = []
    positions[slug_id] = []

    for idx, f in enumerate(files):
        data = np.loadtxt(f)
        if data.ndim != 2 or data.shape[1] < 6:
            raise ValueError(f"File {f} doesn't have expected format or 6+ columns.")
        
        x = data[:, 0]
        p = data[:, 5] * 1e-3  # Convert to kPa

        positions[slug_id].append(x)  # Store x for this frame
        pressure_profiles[slug_id].append(p)

        if slug_id == "0000":
            tindx = int(f.split("tindx-")[1].split("-")[0])
            time = tindx / max_steps * max_time
            times.append(time)

# Confirm frames loaded
num_frames = len(times)
print(f"Total time frames: {num_frames}")

# ---- PLOTTING ----
fig, ax = plt.subplots()
points = []
for i in range(num_slugs):
    (point,) = ax.plot([], [], '+', label=f"Slug {i}", linestyle='None', markersize=3)
    points.append(point)

# Get combined range across all frames for limits
all_positions = np.concatenate([np.concatenate(positions[slug]) for slug in positions])
all_pressures = np.concatenate([np.concatenate(pressure_profiles[slug]) for slug in pressure_profiles])
ax.set_xlim(all_positions.min(), all_positions.max())
ax.set_ylim(all_pressures.min(), all_pressures.max())
ax.set_xlabel("x (m)")
ax.set_ylabel("Pressure (kPa)")
ax.legend()
time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

def init():
    for point in points:
        point.set_data([], [])
    time_text.set_text('')
    return points + [time_text]

def update(frame):
    for i, slug_id in enumerate(slug_indices):
        x = positions[slug_id][frame]
        p = pressure_profiles[slug_id][frame]
        if len(x) != len(p):
            print(f"⚠️ Frame {frame}, slug {slug_id}: x and p length mismatch: {len(x)} vs {len(p)}")
        points[i].set_data(x, p)
    time_text.set_text(f"Experimental Clock: {times[frame] * 1e3:.2f} ms")
    return points + [time_text]

ani = FuncAnimation(fig, update, frames=num_frames, init_func=init, blit=True)
ani.save(gif_name, writer='pillow', fps=5)



# import glob
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.animation import FuncAnimation

# # ---- CONFIGURATION ----
# num_slugs = 2  # Set this to however many GasSlugs you have
# slug_indices = [f"{i:04d}" for i in range(num_slugs)]  # ['0000', '0001', ...]
# gif_name = "pressure_evolution.gif"
# # ------------------------

# slug_files = {}
# pressure_profiles = {}
# positions = {}
# times = []

# # Load data for each slug
# for slug_id in slug_indices:
#     pattern = f"timeslices/slug-{slug_id}-tindx-*-cells.data"
#     files = sorted(glob.glob(pattern))
#     slug_files[slug_id] = files
#     pressure_profiles[slug_id] = []
#     positions[slug_id] = []

#     for f in files:
#         data = np.loadtxt(f)
#         x = data[:, 0]
#         p = data[:, 5] * 1e-3  # Assuming pressure is column 6
#         pressure_profiles[slug_id].append(p)
#         positions[slug_id] = x  # Assumes x stays consistent
#         if not times:
#             # Extract time index for labeling (optional, if encoded in filename)
#             tindx = int(f.split("tindx-")[1].split("-")[0])
#             times.append(tindx)

# # Use the first slug's data to get animation frame count
# num_frames = len(next(iter(pressure_profiles.values())))

# # ---- PLOTTING ----
# fig, ax = plt.subplots()
# points = []
# for i in range(num_slugs):
#     (point,) = ax.plot([], [], '+', label=f"Slug {i}", linestyle='None', markersize=3)
#     points.append(point)

# # Set axes limits based on all slugs
# all_positions = np.concatenate([positions[k] for k in positions])
# all_pressures = np.concatenate([p for lst in pressure_profiles.values() for p in lst])
# ax.set_xlim(all_positions.min(), all_positions.max())
# ax.set_ylim(all_pressures.min(), all_pressures.max())
# ax.set_xlabel("x (m)")
# ax.set_ylabel("Pressure (kPa)")
# ax.legend()
# time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

# def init():
#     for point in points:
#         point.set_data([], [])
#     time_text.set_text('')
#     return points + [time_text]

# def update(frame):
#     for i, slug_id in enumerate(slug_indices):
#         x = positions[slug_id]
#         p = pressure_profiles[slug_id][frame]
#         points[i].set_data(x, p)
#     time_text.set_text(f"Frame: {frame}")
#     return points + [time_text]

# ani = FuncAnimation(fig, update, frames=num_frames, init_func=init, blit=True)
# ani.save(gif_name, writer='pillow', fps=10)
