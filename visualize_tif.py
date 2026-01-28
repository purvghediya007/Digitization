import rasterio
import matplotlib.pyplot as plt
import numpy as np
from rasterio.windows import Window

tif_path = "data/expi/ortho_clip.tif"

with rasterio.open(tif_path) as src:
    # Read a SMALL window (top-left corner)
    window = Window(col_off=0, row_off=0, width=2000, height=2000)

    r = src.read(1, window=window)
    g = src.read(2, window=window)
    b = src.read(3, window=window)

    rgb = np.dstack((r, g, b))

# Normalize safely
rgb = rgb.astype("float32")
rgb /= np.percentile(rgb, 99)  # better than max
rgb = np.clip(rgb, 0, 1)

plt.figure(figsize=(6, 6))
plt.imshow(rgb)
plt.title("Orthophoto preview (2000x2000 window)")
plt.axis("off")
plt.show()
