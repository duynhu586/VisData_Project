"""Visualization 7, versions 3 and 4: Southeast Asian countries in four years, grouped with GALACTIC."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from galactic.algebras.concept.core import ItemUniverse
from galactic.algebras.convex.characteristics.core import Component, Number, String
from galactic.algebras.convex.descriptions.core import Concept, Context, GaloisConnection, PredicateUniverse
from galactic.algebras.convex.descriptions.numerical.hull.core import NumericalDescription
from galactic.algebras.convex.measures.entropy.core import Entropy
from galactic.algebras.convex.strategies.core import RecursiveStrategy, SelectiveStrategy
from galactic.algebras.convex.strategies.numerical.quantile.core import QuantileStrategy

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ressources" / "ResourcesProject"
COUNTRIES = ["Cambodia", "East Timor", "Indonesia", "Laos", "Malaysia",
             "Myanmar", "Philippines", "Singapore", "Thailand", "Vietnam"]
YEARS = [1960, 1980, 2000, 2019]
SUPPORT = 5  # smallest group
PARTS = "*"  # test all possible cuts (10 = only the 9 deciles)
GREY = "#555555"
COLORS = ["#D55E00", "#E69F00", "#0072B2", "#009E73"]  # stages 1 to 4, color-blind safe


def load(name):
    data = pd.read_csv(SOURCE / f"population-and-demography_{name}.csv")
    return data.set_index(["Country name", "Year"])


births, deaths, both = load("births"), load("deaths"), load("population_both")
total = both["Population"]
every_year = pd.DataFrame({
    "birth": births["Births"] / total * 1000,
    "infant": deaths["Deaths of children under the age of 1"] / births["Births"] * 1000,
    "aged": (both["Population older than 15 years"] - both["Population aged 15 to 64 years"]) / total * 100,
}).loc[COUNTRIES].round(1)
table = every_year.loc[(COUNTRIES, YEARS), :]
year_of = {f"{c} {y}": str(y) for c, y in table.index}
table.index = list(year_of)

# GALACTIC: the year is not in the descriptions, it only measures the quality of a cut
descriptions = tuple(
    NumericalDescription(space=(Number(components=(Component(expr=name),), name=name),)) for name in table)
items = {key: {**row, "year": year_of[key]} for key, row in table.to_dict("index").items()}
top = Concept(GaloisConnection(Context(ItemUniverse(items), PredicateUniverse(descriptions=descriptions))))
cuts = tuple(QuantileStrategy(description=d, quantile=PARTS, cutoff="*") for d in descriptions)
entropy = Entropy(category=String(components=(Component(expr="year"),), name="year"))
strategy = RecursiveStrategy(
    strategies=(SelectiveStrategy(strategies=cuts, measure=entropy, ratio=1),), support=SUPPORT)
concepts = [top, *strategy(top)]


def members(concept):
    return [item.key for item in concept.extent]


def by_year(concept):
    groups = {}
    for key in members(concept):
        groups.setdefault(year_of[key], []).append(key.rsplit(" ", 1)[0])
    return dict(sorted(groups.items()))


def ranges(concept):
    low, high = table.loc[members(concept)].min(), table.loc[members(concept)].max()
    return [f"{text} {low[c]}–{high[c]}{unit}" for text, c, unit in
            [("Births", "birth", ""), ("Infant deaths", "infant", ""), ("Aged 65+", "aged", "%")]]


concepts.sort(key=lambda c: (-len(c.extent), -table.loc[members(c), "birth"].mean()))
for concept in concepts:
    print(len(concept.extent), "; ".join(ranges(concept)).replace("–", "-"))
    for year, names in by_year(concept).items():
        print(f"    {year}: {', '.join(names)}")


def parents(child):
    above = [p for p in concepts if child < p]
    return [p for p in above if not any(q < p for q in above)]


def split(group):
    """Cut a concept into two concepts without common country-years, as many times as possible."""
    inside = set(members(group))
    for first in concepts:
        rest = inside - set(members(first))
        second = [c for c in concepts if set(members(c)) == rest]
        if first < group and second:
            return split(first) + split(second[0])
    return [group]


# The stages contain each country-year exactly once
stages = split(top)
stages.sort(key=lambda c: -table.loc[members(c), "birth"].mean())
stage_of = {key: n for n, c in enumerate(stages) for key in members(c)}
print("Stages:", [len(c.extent) for c in stages], "country-years not in a stage:", len(table) - len(stage_of))

# All years: from which year is a country always at the birth rate of stage 3 or lower?
limit = table.loc[members(stages[2]), "birth"].max()
low_births = every_year["birth"].unstack() <= limit
arrival = {c: int(low_births.columns[~low_births.loc[c]].max()) + 1 for c in COUNTRIES}
print(f"Always at or below {limit} births from:", dict(sorted(arrival.items(), key=lambda x: x[1])))
print("First year at or below:", low_births.idxmax(axis=1).to_dict())
next_limit = table.loc[members(stages[1]), "birth"].min()
print(f"Same with the lowest value of stage 2 ({next_limit}):",
      {c: int(row.index[row >= next_limit].max()) + 1 for c, row in every_year["birth"].unstack().iterrows()})
print("Cambodia:", every_year.loc["Cambodia", "birth"].loc[1970:1985].to_dict())

fig, (tree, grid) = plt.subplots(2, 1, figsize=(10, 8.6), height_ratios=[2.5, 1])

# A. Concepts: row = longest way from the top
row = {}
for concept in concepts:
    row[concept] = max((row[p] + 1 for p in parents(concept)), default=0)
position = {}
for r in range(max(row.values()) + 1):
    level = sorted((c for c in concepts if row[c] == r), key=lambda c: -table.loc[members(c), "birth"].mean())
    for i, concept in enumerate(level):
        position[concept] = ((i + 0.5) / len(level), -r)
for concept, (x, y) in position.items():
    for parent in parents(concept):
        tree.plot([position[parent][0], x], [position[parent][1], y], color="#AAAAAA", lw=1.2, zorder=1)
    number = stages.index(concept) + 1 if concept in stages else None
    title = f"Stage {number}: {len(concept.extent)} country-years" if number else f"{len(concept.extent)} country-years"
    births_text, infant_text, aged_text = ranges(concept)
    tree.text(x, y, "\n".join([title, f"{births_text}; {aged_text}", infant_text]), ha="center", va="center", fontsize=10, zorder=2,
              bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": COLORS[number - 1] if number else GREY,
                    "lw": 3 if number else 1})
tree.set_xlim(0, 1)
tree.set_ylim(-max(row.values()) - 0.4, 0.4)
tree.axis("off")
tree.set_title("A. Groups found by GALACTIC", x=-0.11, loc="left", fontsize=11.5)

# B. Stage of each country in each year, with its birth rate
order = sorted(COUNTRIES, key=arrival.get)
for r, country in enumerate(order):
    for x, year in enumerate(YEARS):
        key = f"{country} {year}"
        grid.add_patch(plt.Rectangle((r, x), 0.96, 0.92, color=COLORS[stage_of[key]]))
        grid.text(r + 0.48, x + 0.46, f"{table.loc[key, 'birth']:.1f}", ha="center", va="center", fontsize=10.5,
                  color="black" if stage_of[key] == 1 else "white")
    grid.text(r + 0.48, len(YEARS) + 0.46, arrival[country], ha="center", va="center", fontsize=10.5, fontweight="bold")
grid.set_xlim(0, len(order))
grid.set_ylim(len(YEARS) + 1, 0)
grid.set_xticks([r + 0.48 for r in range(len(order))], order)
grid.set_yticks([x + 0.46 for x in range(len(YEARS) + 1)], [*YEARS, "Year of arrival\nin stage 3"])
grid.xaxis.tick_top()
grid.tick_params(length=0, labelsize=10.5)
grid.spines[:].set_visible(False)
grid.set_title("B. Stage and births per 1,000 people (last row: calculated with all years)", loc="left", fontsize=11.5)
grid.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS[:len(stages)]],
            [f"Stage {n + 1}" for n in range(len(stages))], ncols=4, loc="upper center",
            bbox_to_anchor=(0.45, 0.02), frameon=False, fontsize=10, handlelength=1, columnspacing=1)
fig.suptitle("Southeast Asian countries pass through similar stages, but at different times",
             x=0.02, ha="left", fontsize=14.5, fontweight="bold")
fig.text(0.02, 0.012, "Births per 1,000 people. Infant deaths per 1,000 births. Lines go from a group to a smaller group inside it.\n"
         "Source: Population and Demography dataset.", fontsize=9, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 0.98))
fig.savefig(ROOT / "figures" / "vis7c_stages.png", dpi=200)
