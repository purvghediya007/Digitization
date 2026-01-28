import rasterio
import numpy as np
import os
from rasterio.windows import Window
import cv2

# ------------------
# PARAMETERS
# ------------------
tif_path = "data/expi/ortho_clip.tif"
out_dir = "tiles/images"
tile_size = 512

os.makedirs(out_dir, exist_ok=True)

# ------------------
# TILING
# ------------------
with rasterio.open(tif_path) as src:
    width = src.width
    height = src.height

    tile_id = 0

    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):

            window = Window(
                col_off=col,
                row_off=row,
                width=tile_size,
                height=tile_size
            )

            # Skip partial tiles (optional, cleaner)
            if (col + tile_size > width) or (row + tile_size > height):
                continue

            # Read RGB bands only
            r = src.read(1, window=window)
            g = src.read(2, window=window)
            b = src.read(3, window=window)

            tile = np.dstack((r, g, b))

            
            # Count non-zero pixels
            valid_pixels = np.count_nonzero(tile)

            # Skip tiles with less than 10% valid data
            if valid_pixels < (tile_size * tile_size * 3 * 0.1):
                continue


            # Normalize to 0–255
            tile = tile.astype(np.float32)
            tile = 255 * (tile - tile.min()) / (tile.max() - tile.min() + 1e-6)
            tile = tile.astype(np.uint8)

            # Save tile
            out_path = os.path.join(out_dir, f"tile_{tile_id}.png")
            cv2.imwrite(out_path, cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))

            tile_id += 1

if tile_id % 200 == 0:
    print(f"Saved tile {tile_id}")

print(f"Total tiles saved: {tile_id}")
