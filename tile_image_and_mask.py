import rasterio
from rasterio.windows import Window
import numpy as np
import cv2
import os

# --------------------------------------------------
# PATHS
# --------------------------------------------------
image_path = "data/expi/ortho_clip.tif"
mask_path = "data/expi/building_mask.tif"

out_img_dir = "tiles/images"
out_mask_dir = "tiles/masks"

os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_mask_dir, exist_ok=True)

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------
tile_size = 512
min_building_ratio = 0.01   # 1% building pixels

# --------------------------------------------------
# OPEN RASTERS
# --------------------------------------------------
with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as mask_src:

    assert img_src.width == mask_src.width
    assert img_src.height == mask_src.height

    width = img_src.width
    height = img_src.height

    tile_id = 0
    kept_tiles = 0
    skipped_tiles = 0

    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):

            # Skip partial tiles
            if row + tile_size > height or col + tile_size > width:
                continue

            window = Window(col, row, tile_size, tile_size)

            # Read image (RGB only)
            img = img_src.read([1, 2, 3], window=window)
            img = np.transpose(img, (1, 2, 0))  # CHW → HWC

            # Read mask
            mask = mask_src.read(1, window=window)

            # Calculate building coverage
            building_pixels = np.count_nonzero(mask)
            total_pixels = tile_size * tile_size
            ratio = building_pixels / total_pixels

            # Skip mostly empty tiles
            if ratio < min_building_ratio:
                skipped_tiles += 1
                continue

            # Normalize image to 0–255
            img = img.astype(np.float32)
            img = 255 * (img - img.min()) / (img.max() - img.min() + 1e-6)
            img = img.astype(np.uint8)

            # Save image tile
            img_path = os.path.join(out_img_dir, f"tile_{tile_id:05d}.png")
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

            # Save mask tile (0/255 for visibility)
            mask_vis = (mask > 0).astype(np.uint8) * 255
            mask_path_out = os.path.join(out_mask_dir, f"tile_{tile_id:05d}.png")
            cv2.imwrite(mask_path_out, mask_vis)

            tile_id += 1
            kept_tiles += 1

print("Tiling completed")
print(f"Tiles kept   : {kept_tiles}")
print(f"Tiles skipped: {skipped_tiles}")
