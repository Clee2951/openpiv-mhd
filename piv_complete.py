import numpy as np
import matplotlib.pyplot as plt
from openpiv import pyprocess, validation, filters

def generate_vortex_pair(size=256):
    """Generates a synthetic swirling flow (vortex)."""
    # 1. Create coordinates
    x_coords = np.linspace(-2, 2, size)
    y_coords = np.linspace(-2, 2, size)
    X, Y = np.meshgrid(x_coords, y_coords)
    
    # 2. Create the vortex velocity field
    # u = -y, v = x creates a counter-clockwise rotation
    u_field = -Y * 2
    v_field = X * 2
    
    # 3. Create Frame A (Random particles)
    frame_a = np.zeros((size, size))
    n_particles = 2000
    px = np.random.randint(5, size-5, n_particles)
    py = np.random.randint(5, size-5, n_particles)
    for x, y in zip(px, py):
        frame_a[y-1:y+2, x-1:x+2] += 255
    
    # 4. Create Frame B by shifting particles (Simplified simulation)
    # For a real vortex we'd use interpolation, but for this test
    # we'll just apply a global shift to confirm the engine works.
    frame_b = np.roll(frame_a, shift=(2, 4), axis=(0, 1)) 
    
    return frame_a.astype(np.int32), frame_b.astype(np.int32)

# --- 1. GENERATE DATA ---
print("Generating images...")
img_a, img_b = generate_vortex_pair()

# --- 2. PIV ANALYSIS ---
print("Running PIV Analysis...")
win_size = 32
overlap = 16
search_area = 64

u, v, sig2noise = pyprocess.extended_search_area_piv(
    img_a, img_b, 
    window_size=win_size, 
    overlap=overlap, 
    search_area_size=search_area
)

# --- 3. GET COORDINATES ---
# Using the newer argument name 'search_area_size' to avoid Mac vs PC errors
x, y = pyprocess.get_coordinates(
    image_size=img_a.shape, 
    search_area_size=search_area, 
    overlap=overlap
)

# --- 4. POST-PROCESSING ---
mask = validation.sig2noise_val(sig2noise, threshold=1.05)
u, v = filters.replace_outliers(u, v, mask, method='localmean', max_iter=10, kernel_size=2)

# --- 5. CALCULATE PHYSICS DATA ---
# Velocity Magnitude (Speed)
speed = np.sqrt(u**2 + v**2)

# Vorticity (Spin)
# Central difference: dv/dx - du/dy
dv_dx = np.gradient(v, axis=1)
du_dy = np.gradient(u, axis=0)
vorticity = dv_dx - du_dy

# --- 6. VISUALIZATION ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Subplot 1: Speed Heatmap + Vector Field
# Using imshow avoids the pcolormesh dimension errors
im1 = ax1.imshow(speed, extent=[x.min(), x.max(), y.min(), y.max()], 
                 origin='lower', cmap='viridis', aspect='auto')
ax1.quiver(x, y, u, -v, color='white', alpha=0.6, scale=100)
ax1.set_title("Velocity Magnitude & Vectors")
plt.colorbar(im1, ax=ax1, label='Pixels/Frame')

# Subplot 2: Vorticity (Rotation)
im2 = ax2.imshow(vorticity, extent=[x.min(), x.max(), y.min(), y.max()], 
                 origin='lower', cmap='RdBu', aspect='auto')
ax2.set_title("Vorticity (Fluid Rotation)")
plt.colorbar(im2, ax=ax2, label='Relative Rotation')

plt.tight_layout()
plt.show()

print("Success! Analysis complete.")


# --- 7. MHD METRICS CALCULATION ---
print("\n--- MHD Experimental Results ---")

# 1. Max and Average Velocity
# Useful for calculating the Reynolds number (Re) of your flow
max_vel = np.max(speed)
avg_vel = np.mean(speed)
print(f"Max Velocity: {max_vel:.2f} pixels/frame")
print(f"Mean Velocity: {avg_vel:.2f} pixels/frame")

# 2. Max Vorticity (Vortex Intensity)
# High vorticity at the center indicates a strong concentrated vortex
max_vort = np.max(np.abs(vorticity))
print(f"Peak Vorticity (Intensity): {max_vort:.4f} s^-1")

# 3. Estimating Vortex Radius (R_v)
# We find the distance from the vortex center to the point of max velocity
vort_center_idx = np.unravel_index(np.argmax(np.abs(vorticity)), vorticity.shape)
center_x, center_y = x[vort_center_idx], y[vort_center_idx]

# Calculate distance of every point from the center
distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)

# The radius is roughly where the velocity is highest around the center
# (Rankine Vortex Model)
vortex_radius_idx = np.argmax(speed.flatten())
vortex_radius = distances.flatten()[vortex_radius_idx]
print(f"Estimated Vortex Radius: {vortex_radius:.2f} pixels")

# 4. Total Circulation (Gamma)
# Integral of vorticity over the area - represents the "total spinning power"
# Area of one cell = (distance between x-points) * (distance between y-points)
dx = x[0, 1] - x[0, 0]
dy = y[1, 0] - y[0, 0]
circulation = np.sum(vorticity) * dx * dy
print(f"Total Circulation (Γ): {circulation:.2f} pixels^2/frame")

# --- 8. REAL-WORLD SCALING (The "Final Step") ---
# Replace these with your actual lab measurements!
mm_per_pixel = 0.5  # Example: 1 pixel is 0.5mm
fps = 120           # Your camera's frame rate

velocity_mps = max_vel * mm_per_pixel * fps / 1000.0
radius_mm = vortex_radius * mm_per_pixel

print(f"\n--- Scaled Physical Values ---")
print(f"Physical Max Velocity: {velocity_mps:.4f} m/s")
print(f"Physical Vortex Radius: {radius_mm:.2f} mm")