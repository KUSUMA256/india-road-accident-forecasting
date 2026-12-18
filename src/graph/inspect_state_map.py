import geopandas as gpd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

SHAPEFILE = (
    BASE_DIR / "dataset" / "external" /
    "india_states" / "Admin2.shp"
)

gdf = gpd.read_file(SHAPEFILE)

print("INDIA STATE BOUNDARY INSPECTION")
print("=" * 50)

print("Total boundary records:", len(gdf))
print("\nColumns:")
print(gdf.columns.tolist())

print("\nFirst five records:")
print(gdf.head().to_string())

print("\nCoordinate Reference System:")
print(gdf.crs)

print("\nGeometry types:")
print(gdf.geometry.geom_type.value_counts())

print("\nMissing values:")
print(gdf.isnull().sum())