import rasterio

tif_path = "data/expi/ortho_clip.tif"

with rasterio.open(tif_path) as src:
    print("Driver:", src.driver)
    print("CRS:", src.crs)
    print("Width (px):", src.width)
    print("Height (px):", src.height)
    print("Number of bands:", src.count)
    print("Pixel resolution (x, y):", src.res)
    print("Bounds:", src.bounds)
