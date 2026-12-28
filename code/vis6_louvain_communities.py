"""Visualization 6: Louvain communities of neighboring African countries (map made in Tableau)."""
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 0

birth_rate = pd.read_csv(ROOT / "data" / "vis4_indicators.csv").set_index("Country")["Birth rate"]
borders = pd.read_csv(ROOT / "data" / "vis5_africa_borders.csv")

graph = nx.Graph()
for a, b in borders.itertuples(index=False):
    # The weight is higher when the birth rates are closer
    graph.add_edge(a, b, weight=1 / (1 + abs(birth_rate[a] - birth_rate[b])))


def louvain(seed):
    return nx.community.louvain_communities(graph, weight="weight", seed=seed)


# Community 1 has the lowest average birth rate
communities = sorted(louvain(SEED), key=lambda c: birth_rate[list(c)].mean())
print(f"Modularity: {nx.community.modularity(graph, communities, weight='weight'):.2f}")
rows = []
for number, community in enumerate(communities, start=1):
    rates = birth_rate[sorted(community)]
    print(f"Community {number}: {len(rates)} countries, mean birth rate {rates.mean():.1f} "
          f"({rates.min():.1f}-{rates.max():.1f}): {', '.join(rates.index)}")
    rows += [[country, rate, f"Community {number}"] for country, rate in rates.items()]

# Louvain depends on the order of the nodes, so other seeds are compared
same, scores = 0, []
for seed in range(50):
    other = louvain(seed)
    same += {frozenset(c) for c in other} == {frozenset(c) for c in communities}
    scores.append(nx.community.modularity(graph, other, weight="weight"))
print(f"Same communities for {same} of 50 seeds, best modularity {max(scores):.2f}")

# Tableau finds the countries on the map with their ISO codes
places = pd.read_csv(ROOT / "ressources" / "borders" / "geonames_countries.csv", keep_default_na=False)
iso = places.set_index("name")["iso3"].rename({
    "Democratic Republic of the Congo": "Democratic Republic of Congo",
    "Republic of the Congo": "Congo",
    "Ivory Coast": "Cote d'Ivoire",
})
result = pd.DataFrame(rows, columns=["Country", "Birth rate", "Community"])
result.insert(1, "ISO code", result["Country"].map(iso))
result.to_csv(ROOT / "data" / "vis6_louvain_communities.csv", index=False)
