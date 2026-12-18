
import geopandas as gpd
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

SHAPEFILE = (
    BASE_DIR
    / "dataset"
    / "external"
    / "india_states"
    / "Admin2.shp"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD GEOGRAPHICAL DATA
# ==========================================

print("Loading India state boundaries...")

gdf = gpd.read_file(SHAPEFILE)

gdf = gdf[["ST_NM", "geometry"]].copy()
gdf = gdf.rename(columns={"ST_NM": "State"})

gdf["State"] = gdf["State"].astype(str).str.strip()


# ==========================================
# 3. STANDARDIZE STATE NAMES
# ==========================================

state_aliases = {
    "Andaman & Nicobar":
        "Andaman & Nicobar Islands",

    "Dadra and Nagar Haveli and Daman and Diu":
        "Dadra & Nagar Haveli and Daman & Diu",

    "Jammu and Kashmir":
        "J & K #"
}

gdf["State"] = gdf["State"].replace(state_aliases)


# ==========================================
# 4. VALIDATE AND MERGE GEOMETRIES
# ==========================================

# Repair invalid geometries
gdf["geometry"] = gdf.geometry.make_valid()

# Merge duplicate state geometries
gdf = gdf.dissolve(by="State").reset_index()

# Project to metric coordinate system
gdf = gdf.to_crs("EPSG:6933")

states = sorted(gdf["State"].unique())

nodes = pd.DataFrame({
    "State": states,
    "Node_ID": range(len(states))
})


# ==========================================
# 5. BUILD GEOGRAPHICAL EDGES
# ==========================================

print("Building geographical adjacency edges...")

edges = []

for i in range(len(gdf)):

    for j in range(i + 1, len(gdf)):

        state_a = gdf.iloc[i]["State"]
        state_b = gdf.iloc[j]["State"]

        boundary_a = gdf.iloc[i].geometry.boundary
        boundary_b = gdf.iloc[j].geometry.boundary

        shared_boundary = boundary_a.intersection(boundary_b)

        shared_length = shared_boundary.length

        # Ignore corner-only and tiny boundary contacts
        if shared_length > 100:

            edges.append({
                "Source": state_a,
                "Target": state_b,
                "Shared_Boundary_Meters": shared_length
            })


edges_df = pd.DataFrame(
    edges,
    columns=[
        "Source",
        "Target",
        "Shared_Boundary_Meters"
    ]
)


# ==========================================
# 6. CREATE NODE DEGREE FEATURES
# ==========================================

degree = pd.concat(
    [
        edges_df["Source"],
        edges_df["Target"]
    ]
).value_counts()

nodes["Degree"] = (
    nodes["State"]
    .map(degree)
    .fillna(0)
    .astype(int)
)


# ==========================================
# 7. CREATE ADJACENCY MATRIX
# ==========================================

print("Creating adjacency matrix...")

adjacency = pd.DataFrame(
    0,
    index=states,
    columns=states,
    dtype=int
)

for _, row in edges_df.iterrows():

    source = row["Source"]
    target = row["Target"]

    # Undirected graph
    adjacency.loc[source, target] = 1
    adjacency.loc[target, source] = 1


# ==========================================
# 8. SAVE GRAPH FILES
# ==========================================

nodes_file = OUTPUT_DIR / "state_graph_nodes.csv"

edges_file = OUTPUT_DIR / "state_graph_edges.csv"

adjacency_file = OUTPUT_DIR / "state_adjacency_matrix.csv"

nodes.to_csv(nodes_file, index=False)

edges_df.to_csv(edges_file, index=False)

adjacency.to_csv(adjacency_file, index_label="State")


# ==========================================
# 9. DISPLAY GRAPH RESULTS
# ==========================================

print("\nSTATE GEOGRAPHICAL GRAPH CREATED")
print("=" * 55)

print("Total states/UTs:", len(nodes))

print("Total geographical edges:", len(edges_df))

print("Adjacency matrix shape:", adjacency.shape)

print("\nNode preview:")

print(nodes.head(10).to_string(index=False))

print("\nEdge preview:")

print(edges_df.head(15).to_string(index=False))

print("\nStates with highest connections:")

print(
    nodes.sort_values(
        "Degree",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nStates with no land-boundary connections:")

print(
    nodes[nodes["Degree"] == 0]["State"].tolist()
)


# ==========================================
# 10. GRAPH VALIDATION
# ==========================================

print("\nGRAPH VALIDATION")
print("-" * 55)

print("Number of nodes:", len(nodes))

print("Number of edges:", len(edges_df))

print("Adjacency matrix symmetric:",
      adjacency.equals(adjacency.T))

print("Self-loops:",
      int(adjacency.values.diagonal().sum()))

print("Missing state names:",
      int(nodes["State"].isnull().sum()))

print("Duplicate node names:",
      int(nodes["State"].duplicated().sum()))


# ==========================================
# 11. OUTPUT FILES
# ==========================================

print("\nSAVED FILES")
print("-" * 55)

print(nodes_file)
print(edges_file)
print(adjacency_file)

print("\nGraph construction completed successfully!")
