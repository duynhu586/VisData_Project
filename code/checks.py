"""Extra checks for the report. They support the text and do not make figures."""
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, silhouette_samples, silhouette_score,
)
from sklearn.preprocessing import minmax_scale, scale

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ressources" / "ResourcesProject"
SHUFFLES = 5000


def load(name):
    data = pd.read_csv(SOURCE / f"population-and-demography_{name}.csv")
    return data.set_index(["Country name", "Year"])


births = load("births")["Births"]
both = load("population_both")
total = both["Population"]
indicators = pd.read_csv(ROOT / "data" / "vis4_indicators.csv").set_index("Country")
indicators.columns = ["birth", "death", "infant", "aged"]
clusters = pd.read_csv(ROOT / "data" / "vis4_clusters.csv").set_index("Country")["Cluster"]
clusters = clusters[indicators.index]
birth_rate = indicators["birth"]
rng = np.random.default_rng(0)

print("== Task 1: size and speed of change ==")
regions = pd.read_csv(ROOT / "data" / "vis1_birth_rate_by_region.csv")
regions = regions.pivot(index="Year", columns="Region", values="Birth rate")
change = regions.loc[[1950, 1985, 2021]].T
change["fall"] = change[1950] - change[2021]
change["fall %"] = change["fall"] / change[1950] * 100
change["per 10 years, 1950-1985"] = (change[1950] - change[1985]) / 3.5
change["per 10 years, 1985-2021"] = (change[1985] - change[2021]) / 3.6
print(change.round(1).to_string())
for year in [1950, 1985, 2021]:
    row = regions.loc[year]
    others = row.drop("Africa")
    print(year, f"gap highest-lowest {row.max() - row.min():.1f}, ratio {row.max() / row.min():.1f},",
          f"gap without Africa {others.max() - others.min():.1f}")
print("Years when Europe is not the lowest:", list(regions.index[regions.idxmin(axis=1) != "Europe"]))
for year in [1957, 1961, 1963]:
    asia, china = ("Asia (UN)", year), ("China", year)
    print(year, f"Asia {births[asia] / total[asia] * 1000:.1f}, China {births[china] / total[china] * 1000:.1f},",
          f"Asia without China {(births[asia] - births[china]) / (total[asia] - total[china]) * 1000:.1f}")

print("\n== Task 2: Vietnam ==")
vietnam = both.loc["Vietnam"]
young = vietnam["Population of children under the age of 15"]
working = vietnam["Population aged 15 to 64 years"]
old = vietnam["Population older than 15 years"] - working
dependency = pd.DataFrame({"young": young / working * 100, "old": old / working * 100})
dependency["total"] = dependency["young"] + dependency["old"]
print(dependency.loc[[1950, 2021]].round(1).to_string())
print("Highest total:", dependency["total"].idxmax(), round(dependency["total"].max(), 1),
      "| lowest total:", dependency["total"].idxmin(), round(dependency["total"].min(), 1))
AGES = [("of children under the age of 5", 0, 5), ("aged 5 to 9 years", 5, 5),
        ("aged 10 to 14 years", 10, 5), ("aged 15 to 19 years", 15, 5),
        *[(f"aged {a} to {a + 9} years", a, 10) for a in range(20, 100, 10)]]
for year in [1950, 2021]:
    below = 0
    for name, start, width in AGES:  # the median person is inside this age group
        people = vietnam.loc[year, f"Population {name}"]
        if below + people >= total["Vietnam", year] / 2:
            median = start + (total["Vietnam", year] / 2 - below) / people * width
            break
        below += people
    print(year, f"median age {median:.1f}")
pyramid = pd.read_csv(ROOT / "data" / "vis2_vietnam_pyramid.csv")
people = pyramid.pivot_table(index="Age group", columns=["Year", "Sex"], values="Population")
for year in [1950, 2021]:
    print(year, f"aged 0-9: {people[year].sum(axis=1)['0-9'] / 1e6:.1f} million;",
          "men per 100 women:", (people[year]["Male"] / people[year]["Female"] * 100).round(1).to_dict())

print("\n== Task 3: PCA ==")
print(pd.read_csv(ROOT / "data" / "vis3_pca_loadings.csv").round(2).to_string(index=False))
scores = pd.read_csv(ROOT / "data" / "vis3_pca_scores.csv").set_index("Country")
people = both.xs(2019, level="Year").loc[scores.index]
share_0_4 = people["Population of children under the age of 5"] / people["Population"] * 100
share_20_49 = sum(people[f"Population aged {a} to {a + 9} years"] for a in [20, 30, 40]) / people["Population"] * 100
print("Correlation with birth rate:", scores.corr()["Birth rate"].round(2).to_dict(),
      "share 0-4:", round(share_0_4.corr(scores["Birth rate"]), 3))
gulf = ["Qatar", "United Arab Emirates", "Oman", "Bahrain"]
print("Share 20-49:", share_20_49[gulf].round(1).to_dict(), "median", round(share_20_49.median(), 1))
print(scores.loc[["Japan", "Uganda", "Vietnam", *gulf]].round(1).to_string())

print("\n== Task 4: K-means ==")
scaled = minmax_scale(indicators)  # Tableau also scales each variable
for k in range(1, 8):
    model = KMeans(k, n_init=20, random_state=0).fit(scaled)
    text = f"k={k}: within sum of squares {model.inertia_:.2f}"
    if k > 1:
        single = [KMeans(k, n_init=1, random_state=seed).fit_predict(scaled) for seed in range(50)]
        same = sum(adjusted_rand_score(model.labels_, labels) > 0.999 for labels in single)
        text += (f", silhouette {silhouette_score(scaled, model.labels_):.2f},"
                 f" Calinski-Harabasz {calinski_harabasz_score(scaled, model.labels_):.0f},"
                 f" same clusters for {same} of 50 seeds")
    if k == 3:
        agreement = adjusted_rand_score(clusters, model.labels_)
        lowest = min(adjusted_rand_score(model.labels_, labels) for labels in single)
    print(text)
print(f"k=3 against Tableau: adjusted Rand index {agreement:.2f}; lowest between seeds {lowest:.2f}")
other = KMeans(3, n_init=20, random_state=0).fit_predict(scale(indicators))
print(f"k=3 with z-scores: same as Tableau at {adjusted_rand_score(clusters, other):.2f} (adjusted Rand index)")
print("Correlations:", indicators.corr().round(2)["birth"].to_dict())
print(indicators.groupby(clusters).agg(["mean", "min", "max"]).round(1).T.to_string())
silhouette = pd.Series(silhouette_samples(scaled, clusters), indicators.index)
print("Silhouette by cluster:", silhouette.groupby(clusters).mean().round(2).to_dict())
print("Countries below 0.1:", silhouette[silhouette < 0.1].sort_values().round(2).to_dict())
print(indicators.loc[["China", "Singapore", "Laos", "Qatar", "Vietnam"]].round(1).to_string())

print("\n== Task 5: neighbors against random shuffles ==")
borders = pd.read_csv(ROOT / "data" / "vis5_africa_borders.csv")
NORTH = ["Algeria", "Egypt", "Libya", "Morocco", "Tunisia"]
network = nx.from_pandas_edgelist(borders, "Country 1", "Country 2")


def neighbor_test(graph):
    nodes = list(graph)
    edges = np.array([(nodes.index(a), nodes.index(b)) for a, b in graph.edges])
    ends = np.vstack([edges, edges[:, ::-1]])  # each border counted in both directions

    def measure(values):
        return (np.corrcoef(values[ends[:, 0]], values[ends[:, 1]])[0, 1],
                np.abs(values[edges[:, 0]] - values[edges[:, 1]]).mean())

    values = birth_rate[nodes].to_numpy()
    real = measure(values)
    random = np.array([measure(rng.permutation(values)) for _ in range(SHUFFLES)])
    pairs = np.mean([abs(a - b) for a, b in combinations(values, 2)])
    print(f"{len(nodes)} countries, {len(edges)} borders: assortativity {real[0]:.2f}"
          f" (random mean {random[:, 0].mean():.2f}, as high in {(random[:, 0] >= real[0]).mean():.1%});"
          f" mean difference {real[1]:.1f}, all pairs {pairs:.1f}"
          f" (as low in {(random[:, 1] <= real[1]).mean():.1%})")


nx.set_node_attributes(network, birth_rate.to_dict(), "birth")
print(f"NetworkX assortativity: {nx.numeric_assortativity_coefficient(network, 'birth'):.2f}")
neighbor_test(network)
print("Without North Africa:")
neighbor_test(network.subgraph([c for c in network if c not in NORTH]))
gaps = {edge: abs(birth_rate[edge[0]] - birth_rate[edge[1]]) for edge in network.edges}
print("Largest gaps:", [(edge, round(gaps[edge], 1)) for edge in sorted(gaps, key=gaps.get)[-4:]])

print("\n== Task 6: weighted and unweighted Louvain ==")
for a, b in network.edges:
    network[a][b]["weight"] = 1 / (1 + abs(birth_rate[a] - birth_rate[b]))


def explained(groups):
    """Share of the birth rate variance that is between the groups (0 to 1)."""
    values = birth_rate[groups.index]
    within = ((values - values.groupby(groups).transform("mean")) ** 2).sum()
    return 1 - within / ((values - values.mean()) ** 2).sum()


results = {}
for weight in ["weight", None]:
    runs = []
    for seed in range(50):
        found = nx.community.louvain_communities(network, weight=weight, seed=seed)
        groups = pd.Series({c: i for i, group in enumerate(found) for c in group}).sort_index()
        runs.append((nx.community.modularity(network, found, weight=weight), groups))
    # The most frequent partition is kept
    counts = [sum(adjusted_rand_score(g, h) > 0.999 for _, h in runs) for _, g in runs]
    modularity, groups = runs[int(np.argmax(counts))]
    results[weight] = groups
    shares = [explained(g) for _, g in runs]
    print(f"{'weighted' if weight else 'borders only'}: {groups.nunique()} groups, modularity {modularity:.2f},"
          f" same for {max(counts)} of 50 seeds, variance explained {explained(groups):.0%}"
          f" (all seeds {min(shares):.0%}-{max(shares):.0%})")
print(f"Agreement of the two results: adjusted Rand index"
      f" {adjusted_rand_score(results['weight'], results[None]):.2f}")
print(f"Weighted, without North Africa: variance explained {explained(results['weight'].drop(NORTH)):.0%}")

print("\n== Task 7: gaps between the ordered values ==")
ASIA = ["Cambodia", "East Timor", "Indonesia", "Laos", "Malaysia",
        "Myanmar", "Philippines", "Singapore", "Thailand", "Vietnam"]
for name in ["birth", "infant", "aged"]:
    values = indicators.loc[ASIA, name].round(1).sort_values()
    steps = values.diff()
    print(name, values.to_dict())
    print(f"  gap at the median {steps.iloc[5]:.1f}, largest gap {steps.max():.1f} before {steps.idxmax()}")

print("\n== Task 8: do the ranges separate the full clusters? ==")
rates = indicators[["birth", "infant", "aged"]]
limits = rates.groupby(clusters).agg(["min", "max"])
print(limits.round(1).to_string())
for name in rates:
    for a, b in combinations(limits.index, 2):
        low = max(limits.loc[a, (name, "min")], limits.loc[b, (name, "min")])
        high = min(limits.loc[a, (name, "max")], limits.loc[b, (name, "max")])
        inside = rates[name].between(low, high) & clusters.isin([a, b])
        print(f"{name}, {a} and {b}:",
              f"overlap {low:.1f}-{high:.1f}, {inside.sum()} countries" if low <= high else "no overlap")


def separate(table):
    groups = clusters[table.index]
    for name in table:
        ends = table[name].groupby(groups).agg(["min", "max"]).sort_values("min").to_numpy()
        if (ends[1:, 0] <= ends[:-1, 1]).any():
            return False
    return True


members = [np.array(clusters.index[clusters == c]) for c in limits.index]
tries = [separate(rates.loc[np.concatenate([rng.choice(m, 4, replace=False) for m in members])])
         for _ in range(2000)]
print(f"4 random countries per cluster: no overlap in {np.mean(tries):.0%} of 2000 tries")
