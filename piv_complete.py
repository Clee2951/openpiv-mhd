import numpy as np
import matplotlib.pyplot as plt
from openpiv import pyprocess, validation, filters

# --- 1. SETUP DATA (A VORTEX) ---
def generate_vortex_pair(size=256):
    x_coords = np.linspace(-5, 5, size)
    y_coords = np.linspace(-5, 5, size)
    X, Y = np.meshgrid(x_coords, y_coords)
    
    # Create a rotation field (vortex)
    u_field = -Y
    v_field = X
    
    frame_a = np.random.normal(0, 10, (size, size))
    # Simplified particle addition for demonstration
    for _ in range(1000):
        px, py = np.random.randint(5, size-5, 2)
        frame_a[py-1:py+2, px-1:px+2] += 200
        
    # Create Frame B by shifting Frame A based on the vortex field
    # (Simplified for this example)
    frame_b = np.roll(frame_a, shift=(2, 2), axis=(0, 1)) 
    return frame_a.astype(np.int32), frame_b.astype(np.int32)

img_a, img_b = generate_vortex_pair()

# --- 2. PIV ANALYSIS ---
u, v, sig2noise = pyprocess.extended_search_area_piv(
    img_a, img_b, window_size=32, overlap=16, search_area_size=64
)
x, y = pyprocess.get_coordinates(image_size=img_a.shape, window_size=32, overlap=16)

# --- 3. CALCULATE VELOCITY & VORTICITY ---
# Velocity Magnitude
velocity_mag = np.sqrt(u**2 + v**2)

# Vorticity Calculation (using central differences)
# np.gradient returns [df/dy, df/dx] for a 2D array
dv_dx = np.gradient(v, axis=1)
du_dy = np.gradient(u, axis=0)
vorticity = dv_dx - du_dy

# --- 4. VISUALIZATION ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left: Vector Field + Velocity Magnitude Heatmap
im1 = ax1.pcolormesh(x, y, velocity_mag, cmap='viridis', shading='auto')
ax1.quiver(x, y, u, -v, color='white', alpha=0.6)
ax1.set_title("Velocity Field & Magnitude (Speed)")
fig.colorbar(im1, ax=ax1, label='Pixels/Frame')

# Right: Vorticity Heatmap
im2 = ax2.pcolormesh(x, y, vorticity, cmap='RdBu', shading='auto')
ax2.set_title("Vorticity (Spin)")
fig.colorbar(im2, ax=ax2, label='s^-1')

plt.tight_layout()
plt.show()

# --- 5. EXPORTING DATA ---
# Saving as a CSV for use in Excel or MATLAB
data_stack = np.column_stack((x.flatten(), y.flatten(), u.flatten(), v.flatten(), velocity_mag.flatten(), vorticity.flatten()))
np.savetxt("piv_data_export.csv", data_stack, delimiter=",", header="x,y,u,v,velocity,vorticity")
print("Data exported to piv_data_export.csv")