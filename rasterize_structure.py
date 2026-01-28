import rasterio
from rasterio.features import rasterize
import geopandas as gpd
import os

# --------------------------------------------------
# PATHS (CONFIRMED & FINAL)
# --------------------------------------------------
raster_path = "data/expi/ortho_clip.tif"
vector_path = "data/shp/9. SHP File/Structure.shp"
out_mask_path = "data/expi/building_mask.tif"

# --------------------------------------------------
# SAFETY CHECKS
# --------------------------------------------------
if not os.path.exists(raster_path):
    raise FileNotFoundError(f"Raster not found: {raster_path}")

if not os.path.exists(vector_path):
    raise FileNotFoundError(f"Vector not found: {vector_path}")

print("Paths verified ✔")

# --------------------------------------------------
# READ RASTER METADATA
# --------------------------------------------------
with rasterio.open(raster_path) as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)

# --------------------------------------------------
# READ BUILDING FOOTPRINTS
# --------------------------------------------------
gdf = gpd.read_file(vector_path)

if gdf.empty:
    raise ValueError("Shapefile is empty (no building geometries found)")

print(f"Loaded {len(gdf)} building polygons")

# --------------------------------------------------
# REMOVE SOURCE NODATA (CRITICAL FIX)
# --------------------------------------------------
meta.pop("nodata", None)

# --------------------------------------------------
# RASTERIZE BUILDINGS
# --------------------------------------------------
mask = rasterize(
    [(geom, 1) for geom in gdf.geometry],
    out_shape=out_shape,
    transform=transform,
    fill=0,
    dtype="uint8"
)

# --------------------------------------------------
# UPDATE METADATA FOR MASK
# --------------------------------------------------
meta.update(
    count=1,
    dtype="uint8",
    nodata=0
)

# --------------------------------------------------
# WRITE MASK TO DISK
# --------------------------------------------------
with rasterio.open(out_mask_path, "w", **meta) as dst:
    dst.write(mask, 1)

print("✅ building_mask.tif created successfully")
print(f"Saved at: {out_mask_path}")
