"""Visualization 5, versions 3 and 4: African border network and the link between neighbors since 1950."""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ressources" / "ResourcesProject"
SHUFFLES = 1000
SHORT_NAMES = {"Democratic Republic of Congo": "DR Congo", "Central African Republic": "C. Afr. Rep.",
               "Equatorial Guinea": "Eq. Guinea"}
GREY, ORANGE, BLUE = "#555555", "#D55E00", "#0072B2"

births = pd.read_csv(SOURCE / "population-and-demography_births.csv").pivot(
    index="Country name", columns="Year", values="Births")
people = pd.read_csv(SOURCE / "population-and-demography_population_both.csv").pivot(
    index="Country name", columns="Year", values="Population")
graph = nx.from_pandas_edgelist(pd.read_csv(ROOT / "data" / "vis5_africa_borders.csv"), "Country 1", "Country 2")
rates = (births / people * 1000).loc[list(graph)]

# Assortativity for each year, compared with random shuffles of the values
nodes = list(graph)
edges = np.array([(nodes.index(a), nodes.index(b)) for a, b in graph.edges])
start, end = np.vstack([edges, edges[:, ::-1]]).T  # each border in both directions
rng = np.random.default_rng(0)
rows = []
for year in rates.columns:
    values = rates[year].to_numpy()
    random = [np.corrcoef(v[start], v[end])[0, 1] for v in (rng.permutation(values) for _ in range(SHUFFLES))]
    rows.append([year, np.corrcoef(values[start], values[end])[0, 1], *np.quantile(random, [0.025, 0.975])])
history = pd.DataFrame(rows, columns=["Year", "real", "low", "high"]).set_index("Year")
print(history.loc[[1950, 1960, 1970, 1980, 1990, 2000, 2010, 2019, 2021]].round(2).to_string())
print("Highest:", history["real"].idxmax(), round(history["real"].max(), 2))
print("Years inside the random range:", list(history.index[history["real"] <= history["high"]]))
north = ["Algeria", "Egypt", "Libya", "Morocco", "Tunisia"]
gap = pd.Series({y: np.abs(rates[y].to_numpy()[edges[:, 0]] - rates[y].to_numpy()[edges[:, 1]]).mean() for y in rates})
print("Standard deviation of the birth rates:", rates.std(ddof=0).loc[[1970, 2003, 2019]].round(1).to_dict())
print("Lowest link after 1960:", history.loc[1960:, "real"].idxmin(), round(history.loc[1960:, "real"].min(), 2))
print("Average difference between neighbors:", gap.loc[[1950, 1970, 1990, 2003, 2019]].round(1).to_dict())
south = graph.subgraph(set(graph) - set(north))
first = [country for edge in south.edges for country in edge]
second = [country for edge in south.edges for country in edge[::-1]]
link = pd.Series({y: np.corrcoef(rates.loc[first, y], rates.loc[second, y])[0, 1] for y in rates})
print("Assortativity without North Africa:", link.loc[[1950, 1970, 1990, 2003, 2019]].round(2).to_dict(),
      "highest:", link.idxmax(), round(link.max(), 2))
print("Average birth rate, North Africa and others:")
print(pd.DataFrame({"North": rates.loc[north].mean(), "Others": rates.drop(north).mean()})
      .loc[[1950, 1960, 1980, 2000, 2019, 2021]].round(1).T.to_string())

# Is a change between two years larger than by chance? Each country keeps its history, but gets a random place
rng = np.random.default_rng(1)
places = [rng.permutation(len(nodes)) for _ in range(5000)]
for first_year, last_year in [(1950, 2021), (1976, 2003), (2003, 2021)]:
    a, b = rates[first_year].to_numpy(), rates[last_year].to_numpy()
    change = [np.corrcoef(b[p][start], b[p][end])[0, 1] - np.corrcoef(a[p][start], a[p][end])[0, 1] for p in places]
    real = history.loc[last_year, "real"] - history.loc[first_year, "real"]
    print(f"Change {first_year}-{last_year}: {real:.2f}, as large by chance: {np.mean(np.abs(change) >= abs(real)):.1%}")

now = rates[2019]
gaps = {edge: abs(now[edge[0]] - now[edge[1]]) for edge in graph.edges}
largest = sorted(gaps, key=gaps.get)[-6:]
print("Largest gaps in 2019:", [(*edge, round(float(gaps[edge]), 1)) for edge in largest[::-1]])

fig, (left, right) = plt.subplots(2, 1, figsize=(10, 8.8), height_ratios=[2.3, 1])
position = nx.kamada_kawai_layout(graph, scale=-1)  # -1 turns the layout: north at the top
nx.draw_networkx_edges(graph, position, ax=left, edge_color="#BBBBBB", width=1.1)
nx.draw_networkx_edges(graph, position, ax=left, edgelist=largest, edge_color=ORANGE, width=3)
circles = nx.draw_networkx_nodes(graph, position, ax=left, node_size=170, node_color=[now[c] for c in graph],
                                 cmap="viridis_r", edgecolors=GREY)
# Place of each label: (x shift, y shift, alignment). The default is below the circle.
above, on_left, on_right = (0, 0.075, "center"), (-0.032, 0, "right"), (0.032, 0, "left")
PLACES = {**dict.fromkeys(["Guinea-Bissau", "Mauritania", "Sierra Leone", "Burkina Faso", "Egypt", "Sudan", "Morocco", "Eswatini",
                           "Central African Republic"], above),
          **dict.fromkeys(["Liberia", "South Sudan", "Democratic Republic of Congo", "Zambia", "Namibia"], on_left),
          **dict.fromkeys(["Kenya", "Burundi", "Malawi", "Zimbabwe", "South Africa", "Gabon"], on_right),
          "Rwanda": (-0.035, -0.075, "center"), "Tanzania": (0.045, -0.075, "center")}
for country, (x, y) in position.items():
    dx, dy, align = PLACES.get(country, (0, -0.075, "center"))
    left.text(x + dx, y + dy, SHORT_NAMES.get(country, country), fontsize=10, va="center", ha=align,
              bbox={"fc": "white", "ec": "none", "alpha": 0.6, "pad": 0.1})
left.margins(x=0.04, y=0.06)
fig.colorbar(circles, ax=left, shrink=0.7, pad=0.01, label="Births per 1,000 people, 2019")
left.axis("off")
left.set_title("A. Borders in 2019 (orange: the 6 largest differences)", loc="left", fontsize=11)

right.fill_between(history.index, history["low"], history["high"], color="#DDDDDD")
right.plot(history.index, history["real"], color=BLUE, lw=2.2)
right.text(1984, -0.04, "95% of random shuffles", ha="center", fontsize=10.5, color=GREY)
top = history["real"].idxmax()
right.annotate(f"Highest: {top}", (top, history["real"].max()), (top - 22, history["real"].max() + 0.01),
               fontsize=10.5, color=BLUE, arrowprops={"arrowstyle": "-", "color": BLUE})
right.set_ylim(-0.25, 0.45)
right.set_xlim(1950, 2021)
right.set_xlabel("Year")
right.set_ylabel("Assortativity\n(0 = no link, 1 = perfect)")
right.spines[["top", "right"]].set_visible(False)
right.set_title("B. Strength of the link, 1950-2021", loc="left", fontsize=11)
fig.suptitle("The birth rates of African neighbors are linked, but the change since 1950 is uncertain", x=0.02,
             ha="left", fontsize=13.5, fontweight="bold")
fig.text(0.02, 0.01, "48 countries with at least 1 million people in 2019 and 105 land borders. Positions do not show the real map.\n"
         "Sources: Population and Demography dataset; GeoNames (borders).", fontsize=8.5, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 0.98))
fig.savefig(ROOT / "figures" / "vis5c_network_over_time.png", dpi=200)
