"""Visualization 5: border network of African countries, colored by birth rate."""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# GeoNames name -> name in the course dataset
NAMES = {
    "Democratic Republic of the Congo": "Democratic Republic of Congo",
    "Republic of the Congo": "Congo",
    "Ivory Coast": "Cote d'Ivoire",
}
SHORT_NAMES = {
    "Democratic Republic of Congo": "DR Congo",
    "Central African Republic": "Central Afr. Rep.",
    "Equatorial Guinea": "Eq. Guinea",
}
GREY = "#555555"

birth_rate = pd.read_csv(ROOT / "data" / "vis4_indicators.csv").set_index("Country")["Birth rate"]

# keep_default_na=False: "NA" is the code of Namibia, not a missing value
places = pd.read_csv(ROOT / "ressources" / "borders" / "geonames_countries.csv", keep_default_na=False)
places = places[places["continent"] == "AF"].set_index("iso2")
places["name"] = places["name"].replace(NAMES)
places = places[places["name"].isin(birth_rate.index)]

graph = nx.Graph()
for code, row in places.iterrows():
    for neighbour in row["neighbours"].split(","):
        if neighbour in places.index:
            graph.add_edge(row["name"], places.loc[neighbour, "name"])
graph.add_edge("Botswana", "Zambia")  # short border at Kazungula, missing in GeoNames

borders = pd.DataFrame(sorted(sorted(edge) for edge in graph.edges), columns=["Country 1", "Country 2"])
borders.to_csv(ROOT / "data" / "vis5_africa_borders.csv", index=False)


def mean_difference(pairs):
    differences = [abs(birth_rate[a] - birth_rate[b]) for a, b in pairs]
    return sum(differences) / len(differences)


print("Islands left out:", sorted(set(places["name"]) - set(graph)))
print("Countries:", graph.number_of_nodes(), "| Borders:", graph.number_of_edges())
print("Connected:", nx.is_connected(graph))
print(f"Mean difference, neighbors: {mean_difference(graph.edges):.1f}")
print(f"Mean difference, all pairs: {mean_difference(combinations(graph, 2)):.1f}")
rates = birth_rate[list(graph)].sort_values()
print("Lowest:", rates.head(4).round(1).to_dict())
print("Highest:", rates.tail(4).round(1).to_dict())

# Figure
position = nx.kamada_kawai_layout(graph, scale=-1)  # -1 turns the layout: north at the top
fig, ax = plt.subplots(figsize=(9, 8.6))
nx.draw_networkx_edges(graph, position, ax=ax, edge_color="#AAAAAA", width=1.2)
nodes = nx.draw_networkx_nodes(
    graph, position, ax=ax, node_size=260, node_color=[birth_rate[c] for c in graph],
    cmap="viridis_r", edgecolors=GREY)
labels = {c: SHORT_NAMES.get(c, c) for c in graph}
nx.draw_networkx_labels(
    graph, {c: (x, y - 0.066) for c, (x, y) in position.items()}, labels, ax=ax, font_size=8,
    bbox={"fc": "white", "ec": "none", "alpha": 0.6, "pad": 0.1})
fig.colorbar(nodes, ax=ax, orientation="horizontal", shrink=0.5, pad=0.01,
             label="Births per 1,000 people, 2019")
ax.margins(0.05)
ax.axis("off")
ax.set_title("African neighbors have slightly more similar birth rates than the average pair",
             loc="left", fontsize=12.5, fontweight="bold", pad=22)
ax.text(0, 1.01, "Each circle is a country and each line is a shared land border. "
        "Positions do not show the real map.", transform=ax.transAxes, fontsize=9.5, color=GREY)
fig.text(0.02, 0.01, "48 countries with at least 1 million people. Island countries are not included.\n"
         "Sources: Population and Demography dataset; GeoNames (borders).", fontsize=8.5, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "figures" / "vis5_africa_border_network.png", dpi=200)
