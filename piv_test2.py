import numpy as np
import matplotlib.pyplot as plt
from openpiv import pyprocess, validation, filters

def generate_mhd_simulation(size=512):
    """Generates a high-res synthetic MHD vortex for testing."""
    x_coords = np.linspace(-3, 3, size)
    y_coords = np.linspace(-3, 3, size)
    X, Y = np.meshgrid(x_coords, y_coords)
    
    # Simulate a vortex field
    u_field = -Y * np.exp(-(X**2 + Y**2))
    v_field =  X * np.exp(-(X**2 + Y**2))
    
    # Create Frame A with many small particles
    frame_a = np.random.normal(0, 15, (size, size))
    for _ in range(4000):
        px, py = np.random.randint(5, size-5, 2)
        frame_a[py-1:py+2, px-1:px+2] += 180
        
    # Create Frame B by shifting particles (simulating 5 pixel max movement)
    frame_b = np.roll(frame_a, shift=(2, 4), axis=(0, 1))
    
    return frame_a.astype(np.int32), frame_b.astype(np.int32)

# --- 1. GENERATE & ANALYZE ---
img_a, img_b = generate_mhd_simulation()

# SETTINGS FOR HIGH DETAIL:
# Smaller window + Higher overlap = Much denser vector grid
win_s = 24 
over  = 20 # 83% overlap for high-density vectors
search = 48

u, v, s2n = pyprocess.extended_search_area_piv(
    img_a, img_b, window_size=win_s, overlap=over, search_area_size=search
)

# Coordinates for the detailed grid
x, y = pyprocess.get_coordinates(image_size=img_a.shape, search_area_size=search, overlap=over)

# Clean the data
mask = validation.sig2noise_val(s2n, threshold=1.05)
u, v = filters.replace_outliers(u, v, mask, method='localmean', max_iter=10, kernel_size=2)

# Calculate Vorticity for the heatmap
vorticity = np.gradient(v, axis=1) - np.gradient(u, axis=0)

# --- 2. LAYERED VISUALIZATION (THE OVERLAY) ---
plt.figure(figsize=(12, 10))

# LAYER 1: The actual raw image (Frame A) as the background
# This allows you to see the "tank features" behind the data
plt.imshow(img_a, cmap='gray', alpha=0.8, origin='lower',
           extent=[x.min(), x.max(), y.min(), y.max()])

# LAYER 2: The Vorticity Heatmap (semi-transparent)
# We use 'RdBu' (Red-Blue) to show clockwise vs counter-clockwise spin
plt.imshow(vorticity, cmap='RdBu', alpha=0.4, origin='lower',
           extent=[x.min(), x.max(), y.min(), y.max()])

# LAYER 3: The Vector Field (Quiver)
# Use a bright color (cyan) so it stands out against the grey/red background
plt.quiver(x, y, u, -v, color='cyan', alpha=0.9, scale=80, width=0.002)

plt.title(f"MHD Vortex Overlay\nDetail Level: {u.shape[0]}x{u.shape[1]} Vectors")
plt.xlabel("X Position (Pixels)")
plt.ylabel("Y Position (Pixels)")
plt.colorbar(label="Vorticity Intensity")
plt.tight_layout()
plt.show()

print(f"Detailed grid size: {u.shape}")