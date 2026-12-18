
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "processed"

nodes = pd.read_csv(DATA_DIR / "state_graph_nodes.csv")
accidents = pd.read_csv(DATA_DIR / "reliability_aware_dataset.csv")

# Standardize Jammu & Kashmir name
nodes["State"] = nodes["State"].replace({
    "J & K #": "Jammu & Kashmir"
})

accidents["State"] = accidents["State"].replace({
    "J & K #": "Jammu & Kashmir"
})

graph_states = set(nodes["State"])
data_states = set(accidents["State"])

print("GRAPH-DATA ALIGNMENT")
print("=" * 50)

print("Graph states:", len(graph_states))
print("Accident dataset states:", len(data_states))

print("\nStates missing from accident dataset:")
print(sorted(graph_states - data_states))

print("\nStates missing from graph:")
print(sorted(data_states - graph_states))

if graph_states != data_states:
    raise ValueError("State names do not match!")

accidents = accidents.merge(
    nodes[["State", "Node_ID"]],
    on="State",
    how="left",
    validate="many_to_one"
)

accidents = accidents.sort_values(
    ["Year", "Node_ID"]
).reset_index(drop=True)

output_file = DATA_DIR / "graph_aligned_accidents.csv"
accidents.to_csv(output_file, index=False)

print("\nAligned dataset shape:", accidents.shape)

print("\nPreview:")
print(
    accidents[
        ["State", "Year", "Node_ID", "Accidents"]
    ].head(15).to_string(index=False)
)

print("\nSaved to:", output_file)
print("\nGraph-data alignment completed successfully!")
