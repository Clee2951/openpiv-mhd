import openpiv.pyprocess
import openpiv.tools
import numpy as np
import matplotlib.pyplot as plt

print("--- OpenPIV Test Run ---")

# 1. Create two dummy frames (simulating particles moving 5 pixels right)
# We use float32 as it's the most compatible format for OpenPIV
frame_a = np.zeros((64, 64), dtype=np.float32)
frame_b = np.zeros((64, 64), dtype=np.float32)

# Add a "particle" (a few bright pixels)
frame_a[30:34, 30:34] = 255
frame_b[30:34, 35:39] = 255 # Shifted by 5 pixels

try:
    # 2. Run the PIV analysis
    # window_size: size of the interrogation window
    # overlap: pixels shared between windows
    # search_area_size: area to look for the shifted window
    u, v, sig2noise = openpiv.pyprocess.extended_search_area_piv(
        frame_a, 
        frame_b, 
        window_size=24, 
        overlap=12, 
        search_area_size=32
    )

    print("Success: Vector field calculated!")
    print(f"Max horizontal displacement (u) found: {np.max(u):.2f} pixels")
    
    # 3. Quick visualization
    plt.quiver(u, -v) # Negative v because plot origin is top-left
    plt.title("Test PIV Vector Field")
    plt.show()

except Exception as e:
    print(f"Processing failed: {e}")