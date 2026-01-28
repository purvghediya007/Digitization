import os
import re

IMAGE_DIR = "tiles/images"
MASK_DIR = "tiles/masks"

valid_pattern = re.compile(r"tile_\d{5}\.png")

def clean_folder(folder):
    removed = 0
    for f in os.listdir(folder):
        if f.lower().endswith(".png") and not valid_pattern.match(f):
            os.remove(os.path.join(folder, f))
            removed += 1
    print(f"Removed {removed} files from {folder}")

if __name__ == "__main__":
    clean_folder(IMAGE_DIR)
    clean_folder(MASK_DIR)
    print("✅ Dataset cleaned safely")
