"""Changes over time for visualizations 1 to 6 (report versions 3 and 4).

Writes the CSV files for Tableau and prints the numbers used in the report.
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCE = ROOT / "ressources" / "ResourcesProject"


def load(name):
    data = pd.read_csv(SOURCE / f"population-and-demography_{name}.csv")
    return data.set_index(["Country name", "Year"])


births, deaths = load("births"), load("deaths")
both, female, male = load("population_both"), load("population_female"), load("population_male")
total = both["Population"]
indicators = pd.DataFrame({
    "birth": births["Births"] / total * 1000,
    "death": deaths["Deaths"] / total * 1000,
    "infant": deaths["Deaths of children under the age of 1"] / births["Births"] * 1000,
    "aged": (both["Population older than 15 years"] - both["Population aged 15 to 64 years"]) / total * 100,
})
clusters = pd.read_csv(DATA / "vis4_clusters.csv").set_index("Country")["Cluster"]
countries = list(clusters.index)
places = pd.read_csv(ROOT / "ressources" / "borders" / "geonames_countries.csv", keep_default_na=False)

print("== Task 1: births per 1,000 women aged 15-49 ==")
women = sum(female[f"Female population aged {ages} years"]
            for ages in ["15 to 19", "20 to 29", "30 to 39", "40 to 49"])
regions = ["Africa (UN)", "Asia (UN)", "Europe (UN)", "Latin America and the Caribbean (UN)",
           "Northern America (UN)", "Oceania (UN)"]
per_woman = (births["Births"] / women * 1000).unstack().loc[regions, [1950, 1985, 2021]]
print(per_woman.round(1).to_string())
print("Africa / Europe:", (per_woman.loc["Africa (UN)"] / per_woman.loc["Europe (UN)"]).round(1).to_dict())
others = per_woman.drop("Africa (UN)")
print("Gap:", (per_woman.max() - per_woman.min()).round(1).to_dict(),
      "without Africa:", (others.max() - others.min()).round(1).to_dict())

print("\n== Task 2: Vietnam in three years ==")
groups = {
    "0-9": ["of children under the age of 5", "aged 5 to 9 years"],
    "10-19": ["aged 10 to 14 years", "aged 15 to 19 years"],
    **{f"{a}-{a + 9}": [f"aged {a} to {a + 9} years"] for a in range(20, 90, 10)},
    "90+": ["aged 90 to 99 years", "older than 100 years"],
}
rows = []
for year in [1950, 1967, 2021]:
    for sex, table in [("Female", female), ("Male", male)]:
        for group, parts in groups.items():
            people = sum(table.loc[("Vietnam", year), f"{sex} population {p}"] for p in parts)
            rows.append([year, sex, group, people / total["Vietnam", year] * 100])
pyramid = pd.DataFrame(rows, columns=["Year", "Sex", "Age group", "Share of total population (%)"])
pyramid.to_csv(DATA / "vis2_three_years.csv", index=False)
print(pyramid.groupby(["Age group", "Year"])["Share of total population (%)"].sum().unstack().round(1).to_string())



def median_age(year):
    """Median age, if ages are spread evenly inside each group."""
    share = pyramid_all[year].cumsum()
    place = int((share < 50).sum())
    before = share.iloc[place - 1] if place else 0
    return (place + (50 - before) / (share.iloc[place] - before)) * 10


pyramid_all = pd.DataFrame({
    year: [sum(both.loc[("Vietnam", year), f"Population {p}"] for p in parts) for parts in groups.values()]
    for year in range(1950, 2022)}, index=list(groups))
pyramid_all = pyramid_all / pyramid_all.sum() * 100
ages = pd.Series({year: median_age(year) for year in pyramid_all})
print("Median age:", ages.loc[[1950, 1967, 2021]].round(1).to_dict(), "lowest:", ages.idxmin(), round(ages.min(), 1))
vietnam = both.loc["Vietnam"]
adults = vietnam["Population aged 15 to 64 years"]
older = vietnam["Population older than 15 years"] - adults
ratio = (vietnam["Population of children under the age of 15"] + older) / adults * 100
print("Dependency ratio:", ratio.loc[[1950, 1967, 2013, 2021]].round(1).to_dict(), "highest:", ratio.idxmax(), "lowest:", ratio.idxmin())

children = ["of children under the age of 5", "aged 5 to 9 years"]
for year in [1950, 1967, 2021]:
    boys = sum(male.loc[("Vietnam", year), f"Male population {p}"] for p in children)
    girls = sum(female.loc[("Vietnam", year), f"Female population {p}"] for p in children)
    old = (male.loc[("Vietnam", year), "Male population aged 80 to 89 years"]
           / female.loc[("Vietnam", year), "Female population aged 80 to 89 years"])
    row = vietnam.loc[year]
    print(f"{year}: young {row['Population of children under the age of 15'] / adults[year] * 100:.1f},",
          f"older {older[year] / adults[year] * 100:.1f} for 100 adults; men for 100 women: aged 0-9 {boys / girls * 100:.0f},",
          f"aged 80-89 {old * 100:.0f}")

print("\n== Task 3: paths on the PCA axes of 2019 ==")
age_groups = {
    "0-4": ["of children under the age of 5"], "5-9": ["aged 5 to 9 years"],
    "10-14": ["aged 10 to 14 years"], "15-19": ["aged 15 to 19 years"],
    **{f"{a}-{a + 9}": [f"aged {a} to {a + 9} years"] for a in range(20, 80, 10)},
    "80+": ["aged 80 to 89 years", "aged 90 to 99 years", "older than 100 years"],
}
shares = pd.DataFrame({g: both[[f"Population {p}" for p in parts]].sum(axis=1) / total * 100
                       for g, parts in age_groups.items()})
reference = shares.xs(2019, level="Year").loc[countries]
scaler = StandardScaler().fit(reference)
pca = PCA().fit(scaler.transform(reference))
paths = shares.loc[["France", "Japan", "Niger", "Qatar", "South Korea", "Vietnam"]]
paths = pd.DataFrame(pca.transform(scaler.transform(paths))[:, :2], paths.index, ["PC1", "PC2"])
paths = paths.reset_index().rename(columns={"Country name": "Country"})
others = pd.DataFrame(pca.transform(scaler.transform(reference))[:, :2], reference.index, ["PC1", "PC2"])
others = others.drop(paths["Country"].unique()).rename_axis("Country").reset_index().assign(Year=2019)
chart = pd.concat([paths[paths["Year"].isin([*range(1950, 2020, 10), 2021])], others])
chart["Group"] = chart["Country"].where(chart["Country"].isin(paths["Country"]), "Other countries, 2019")
chart["Label"] = (chart["Country"] + " 2021").where(chart["Year"] == 2021)
chart.to_csv(DATA / "vis3_paths.csv", index=False)
table = paths.set_index(["Country", "Year"]).round(1)
print(table.loc[(slice(None), [1950, 1970, 1990, 2005, 2021]), :].unstack().to_string())
print("Youngest year (highest PC1):", paths.loc[paths.groupby("Country")["PC1"].idxmax(), ["Country", "Year"]].values.tolist())
everyone = pd.DataFrame(pca.transform(scaler.transform(shares.loc[countries]))[:, :2], shares.loc[countries].index)
start, end = everyone[0].xs(1950, level=1), everyone[0].xs(2021, level=1)
print(f"PC1 lower (older) in 2021 than in 1950: {(end < start).sum()} of {len(countries)};",
      "largest moves:", (end - start).nsmallest(3).round(1).to_dict())

print("\n== Task 4: cluster changes ==")
# Each earlier year uses the scale and the cluster centers of 2019
now = indicators.xs(2019, level="Year").loc[countries]
low, high = now.min(), now.max()
centers = ((now - low) / (high - low)).groupby(clusters).mean()


def nearest(year):
    scaled = (indicators.xs(year, level="Year").loc[countries] - low) / (high - low)
    distance = pd.DataFrame({c: ((scaled - centers.loc[c]) ** 2).sum(axis=1) for c in centers.index})
    return distance.idxmin(axis=1)


print("Same as Tableau in 2019:", (nearest(2019) == clusters).sum(), "of", len(countries))
print(pd.DataFrame({y: nearest(y).value_counts() for y in [1950, 1970, 1990, 2005, 2019]}).to_string())
iso = places.set_index("name")["iso3"].rename({
    "Democratic Republic of the Congo": "Democratic Republic of Congo", "Republic of the Congo": "Congo",
    "Ivory Coast": "Cote d'Ivoire", "Timor Leste": "East Timor", "Palestinian Territory": "Palestine", "The Netherlands": "Netherlands",
})
before = nearest(1990)
print(pd.crosstab(before, clusters, rownames=["1990"], colnames=["2019"]).to_string())
print("From 2 to 3:", [c for c in countries if (before[c], clusters[c]) == ("Cluster 2", "Cluster 3")])
print("Changed since 1990:", (before != clusters).sum(), "countries")
rank = {"Cluster 2": 0, "Cluster 1": 1, "Cluster 3": 2}
every_year = pd.DataFrame({y: nearest(y).map(rank) for y in range(1950, 2020)})
back = every_year.diff(axis=1) < 0
print("Countries with a step back in at least one year:", back.any(axis=1).sum(), list(back.index[back.any(axis=1)]))
print("Steps back between 1950 and 2019:", (every_year[2019] < every_year[1950]).sum())
# Same clusters, but distances to the centers with z-scores
z_scores = {y: (indicators.xs(y, level="Year").loc[countries] - now.mean()) / now.std() for y in [1990, 2019]}
z_centers = z_scores[2019].groupby(clusters).mean()
z_rank = {y: pd.DataFrame({c: ((z - z_centers.loc[c]) ** 2).sum(axis=1) for c in z_centers.index}).idxmin(axis=1).map(rank)
          for y, z in z_scores.items()}
moves = z_rank[2019] - z_rank[1990]
print("With z-scores, forward:", (moves > 0).sum(), "back:", list(moves.index[moves < 0]))
trend = now - indicators.xs(1990, level="Year").loc[countries]
print("1990 to 2019, countries where births fell:", (trend["birth"] < 0).sum(), "infant deaths fell:",
      (trend["infant"] < 0).sum(), "share 65+ rose:", (trend["aged"] > 0).sum())
continent = places.set_index("iso3")["continent"]
is_african = pd.Series(countries, countries).map(iso).map(continent) == "AF"
print("Africa:", is_african.sum(), "countries, moved:", list(is_african.index[is_african & (before != clusters)]),
      "still in cluster 2:", (is_african & (clusters == "Cluster 2")).sum())
print("Vietnam in 1990 and 2019:", before["Vietnam"], clusters["Vietnam"])
CHANGES = {
    ("Cluster 2", "Cluster 2"): "Stayed young (2)", ("Cluster 2", "Cluster 1"): "Moved: young to in between (2 to 1)",
    ("Cluster 2", "Cluster 3"): "Moved: young to older (2 to 3)", ("Cluster 1", "Cluster 1"): "Stayed in between (1)",
    ("Cluster 1", "Cluster 3"): "Moved: in between to older (1 to 3)", ("Cluster 3", "Cluster 3"): "Stayed older (3)",
}
changes = pd.DataFrame({"Country": countries, "ISO code": [iso.get(c) for c in countries],
                        "Change": [CHANGES[before[c], clusters[c]] for c in countries]})
print("No ISO code:", list(changes.loc[changes["ISO code"].isna(), "Country"]))
changes.to_csv(DATA / "vis4_changes.csv", index=False)

print("\n== Task 6: communities in three years ==")
borders = pd.read_csv(DATA / "vis5_africa_borders.csv").to_numpy()
final = pd.read_csv(DATA / "vis6_louvain_communities.csv").set_index("Country")["Community"].sort_index()
rows, found = [], {}
north = {"Algeria", "Egypt", "Libya", "Morocco", "Tunisia"}
for year in [1960, 1990, 2019]:
    rate = indicators["birth"].xs(year, level="Year")
    graph = nx.Graph()
    for a, b in borders:
        graph.add_edge(a, b, weight=1 / (1 + abs(rate[a] - rate[b])))
    runs = [nx.community.louvain_communities(graph, weight="weight", seed=s) for s in range(50)]
    print(f"{year}: North Africa is a separate group for {sum(north in r for r in runs)} of 50 seeds,",
          f"highest modularity of all seeds {max(nx.community.modularity(graph, r) for r in runs):.3f}")
    runs = [pd.Series({c: i for i, group in enumerate(r) for c in group}).sort_index() for r in runs]
    same = [sum(adjusted_rand_score(a, b) > 0.999 for b in runs) for a in runs]
    groups = runs[int(np.argmax(same))]  # the most frequent result
    # Give each group the number of the 2019 community with which it shares most countries
    common = pd.crosstab(groups, final)
    names = {common.index[i]: common.columns[j] for i, j in zip(*linear_sum_assignment(-common))}
    groups = groups.map(lambda g: names.get(g, "Community 7"))
    found[year] = groups
    values = rate[groups.index]
    inside = ((values - values.groupby(groups).transform("mean")) ** 2).sum()
    print(f"{year}: {groups.nunique()} groups, same for {max(same)} of 50 seeds,"
          f" modularity {nx.community.modularity(graph, [set(m.index) for _, m in groups.groupby(groups)]):.3f},"
          f" variance explained {1 - inside / ((values - values.mean()) ** 2).sum():.0%}")
    for name, members in values.groupby(groups):
        print(f"  {name}: mean {members.mean():.1f} ({members.min():.1f}-{members.max():.1f}): {', '.join(members.index)}")
    rows += [[c, iso[c], year, groups[c], rate[c]] for c in groups.index]
print("Agreement with 2019 (adjusted Rand index):",
      {y: round(adjusted_rand_score(found[y], found[2019]), 2) for y in found})
pd.DataFrame(rows, columns=["Country", "ISO code", "Year", "Community", "Birth rate"]).to_csv(
    DATA / "vis6_three_years.csv", index=False)

print("\n== Task 8: the two rules of GALACTIC in other years ==")


def rules(year):
    data = indicators.xs(year, level="Year").loc[countries].round(1)
    return pd.Series(np.where(data["aged"] >= 13.2, "Cluster 3",
                              np.where(data["infant"] >= 26.1, "Cluster 2", "Cluster 1")), countries)


for year in [1970, 1990, 2005, 2019]:
    result, expected = rules(year), nearest(year)
    print(f"{year}: {(result == expected).sum()} of {len(countries)} countries;",
          pd.crosstab(result, expected).to_dict("index"))

# Best possible pair of cuts in 2019, among all values of the countries
data = now.round(1)
for second in ["infant", "birth"]:
    best = max((int((np.where(data["aged"] >= a, "Cluster 3", np.where(data[second] >= b, "Cluster 2", "Cluster 1"))
                     == clusters).sum()), float(a), float(b)) for a in data["aged"].unique() for b in data[second].unique())
    print(f"Best cuts on aged and {second}:", best)
