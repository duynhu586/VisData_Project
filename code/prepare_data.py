"""Prepare the CSV files used in Tableau for visualizations 1 to 4."""
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ressources" / "ResourcesProject"
OUTPUT = ROOT / "data"

YEAR = 2019  # last year before COVID-19
MIN_POPULATION = 1_000_000  # rates are unstable in very small countries

REGIONS = [
    "Africa (UN)", "Asia (UN)", "Europe (UN)",
    "Latin America and the Caribbean (UN)", "Northern America (UN)", "Oceania (UN)",
]
OTHER_GROUPS = [
    "World", "High-income countries", "Upper-middle-income countries",
    "Lower-middle-income countries", "Low-income countries",
    "More developed regions", "Less developed regions",
    "Less developed regions, excluding China",
    "Less developed regions, excluding least developed countries",
    "Least developed countries", "Land-locked developing countries (LLDC)",
    "Small island developing states (SIDS)",
]


def load(name):
    data = pd.read_csv(SOURCE / f"population-and-demography_{name}.csv")
    return data.set_index(["Country name", "Year"])


def save(data, name):
    data.to_csv(OUTPUT / name, index=False)
    print(f"{name}: {len(data)} rows")


OUTPUT.mkdir(exist_ok=True)
births = load("births")
deaths = load("deaths")
population = load("population_both")
birth_rate = (births["Births"] / population["Population"] * 1000).rename("Birth rate")

# Visualization 1: births per 1,000 people in each region
regions = birth_rate.reset_index()
regions = regions[regions["Country name"].isin(REGIONS)]
regions = regions.rename(columns={"Country name": "Region"})
regions["Region"] = regions["Region"].str.replace(" (UN)", "", regex=False)
save(regions, "vis1_birth_rate_by_region.csv")

# Visualization 2: age pyramid of Vietnam, with equal 10-year age groups
PYRAMID_GROUPS = {
    "0-9": ["of children under the age of 5", "aged 5 to 9 years"],
    "10-19": ["aged 10 to 14 years", "aged 15 to 19 years"],
    **{f"{a}-{a + 9}": [f"aged {a} to {a + 9} years"] for a in range(20, 90, 10)},
    "90+": ["aged 90 to 99 years", "older than 100 years"],
}
rows = []
for sex in ["Female", "Male"]:
    table = load(f"population_{sex.lower()}")
    for year in [1950, 2021]:
        total = population.loc[("Vietnam", year), "Population"]
        for group, parts in PYRAMID_GROUPS.items():
            people = sum(table.loc[("Vietnam", year), f"{sex} population {p}"] for p in parts)
            rows.append([year, sex, group, people, people / total * 100])
columns = ["Year", "Sex", "Age group", "Population", "Share of total population (%)"]
save(pd.DataFrame(rows, columns=columns), "vis2_vietnam_pyramid.csv")

# Countries used in visualizations 3 and 4
countries = population.xs(YEAR, level="Year").drop(REGIONS + OTHER_GROUPS)
countries = countries[countries["Population"] >= MIN_POPULATION]
total = countries["Population"]
country_birth_rate = birth_rate.xs(YEAR, level="Year")[countries.index]

# Visualization 3: PCA on the share of each age group
AGE_GROUPS = {
    "0-4": ["of children under the age of 5"],
    "5-9": ["aged 5 to 9 years"],
    "10-14": ["aged 10 to 14 years"],
    "15-19": ["aged 15 to 19 years"],
    **{f"{a}-{a + 9}": [f"aged {a} to {a + 9} years"] for a in range(20, 80, 10)},
    "80+": ["aged 80 to 89 years", "aged 90 to 99 years", "older than 100 years"],
}
shares = pd.DataFrame({
    group: countries[[f"Population {p}" for p in parts]].sum(axis=1) / total * 100
    for group, parts in AGE_GROUPS.items()
})
pca = PCA()
scores = pca.fit_transform(StandardScaler().fit_transform(shares))
save(pd.DataFrame({
    "Country": countries.index,
    "PC1": scores[:, 0],
    "PC2": scores[:, 1],
    "Birth rate": country_birth_rate.values,
}), "vis3_pca_scores.csv")
save(pd.DataFrame({
    "Age group": shares.columns,
    "PC1": pca.components_[0],
    "PC2": pca.components_[1],
}), "vis3_pca_loadings.csv")
save(pd.DataFrame({
    "Component": range(1, len(shares.columns) + 1),
    "Explained variance (%)": pca.explained_variance_ratio_ * 100,
    "Cumulative variance (%)": pca.explained_variance_ratio_.cumsum() * 100,
}), "vis3_pca_variance.csv")

# Visualization 4: indicators for K-means (the clustering is done in Tableau)
country_births = births.xs(YEAR, level="Year").loc[countries.index]
country_deaths = deaths.xs(YEAR, level="Year").loc[countries.index]
aged_65 = countries["Population older than 15 years"] - countries["Population aged 15 to 64 years"]
save(pd.DataFrame({
    "Country": countries.index,
    "Birth rate": country_birth_rate.values,
    "Death rate": country_deaths["Deaths"] / total * 1000,
    "Infant deaths per 1000 births":
        country_deaths["Deaths of children under the age of 1"] / country_births["Births"] * 1000,
    "Share aged 65+ (%)": aged_65 / total * 100,
}), "vis4_indicators.csv")
