# Run:  shiny run --launch-browser <this file>
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from shiny import reactive, req
from shiny.express import input, render, ui
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RED, GRAY = "#981E32", "#5E6A71"
COLORS = {"A": RED, "B": "#E0A100", "C": GRAY}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})

# ---------- Data ----------
raw = pd.read_csv(Path(__file__).parent / "Tract_Level_Analysis_Data.csv")
raw["Density"] = raw["Total Population"] / raw["Land Acres"]
q1, q3 = np.log(raw["Arrest Rate"]).quantile([0.25, 0.75])
raw["Outlier"] = np.log(raw["Arrest Rate"]) > q3 + 1.5 * (q3 - q1)

features = ["Median Household Income", "Pct White", "Pct Black", "Pct Asian", "Density"]
mdl = raw.dropna(subset=features).reset_index(drop=True)
mdl["Income10k"] = mdl["Median Household Income"] / 10000
mdl["PctBlack"] = mdl["Pct Black"]
mdl["PctAsian"] = mdl["Pct Asian"]
mdl["Density10"] = mdl["Density"] / 10
mdl["District"] = mdl["Council District (2024)"].astype(str)
first = mdl.iloc[0]
YEARS = first["Arrests"] / first["Total Population"] * 1000 / first["Arrest Rate"]
mdl["log_exposure"] = np.log(mdl["Total Population"] * YEARS / 1000)

Xs = StandardScaler().fit_transform(mdl[features])
pca = PCA().fit(Xs)
mdl[["PC1", "PC2"]] = pca.transform(Xs)[:, :2]
km = KMeans(n_clusters=3, n_init=20, random_state=1).fit(Xs).labels_
order = mdl["Median Household Income"].groupby(km).median().sort_values().index
mdl["Cluster"] = pd.Series(km).map(dict(zip(order, "ABC")))

districts = [str(i) for i in range(1, 8)]
inc_min = int(mdl["Median Household Income"].min() // 1000 * 1000)
inc_max = int(mdl["Median Household Income"].max() // 1000 * 1000 + 1000)
TERMS = {"Income10k": "Income (+$10,000)", "PctBlack": "% Black (+1 point)", "PctAsian": "% Asian (+1 point)", "Density10": "Density (+10 residents/acre)"}
XVARS = {"Median Household Income": "Median household income", "Pct White": "% White", "Pct Black": "% Black", "Pct Asian": "% Asian", "Density": "Residents per acre"}
table_cols = ["Tract Label", "Community Reporting Area Name", "Council District (2024)", "Total Population", "Arrests", "Arrest Rate", "Median Household Income", "Pct White", "Pct Black", "Pct Asian", "Density"]

# ---------- Helpers ----------
@reactive.calc
def filtered():
    lo, hi = input.income()
    d = mdl[mdl["District"].isin(input.district()) & mdl["Median Household Income"].between(lo, hi)]
    req(len(d) > 0)
    return d

def rate_scale(ax):
    if input.logy():
        ax.set_yscale("log")
    ax.set_ylabel("Arrests per 1,000 residents per year")

@reactive.calc
def fitted():
    req(input.terms())
    d = mdl[~mdl["Outlier"] & (mdl["Tract Label"] != 53.04)] if input.trim() else mdl
    rhs = list(input.terms()) + (["C(District)"] if input.use_district() else [])
    m = smf.negativebinomial("Arrests ~ " + " + ".join(rhs), d, offset=d["log_exposure"]).fit(disp=0, maxiter=300)
    return m, d

def effects():
    m, _ = fitted()
    t = list(input.terms())
    ci = m.conf_int().loc[t]
    pct = lambda b: (np.exp(b) - 1) * 100
    return pd.DataFrame({"Predictor": [TERMS[i] for i in t], "% change": pct(m.params[t]).values, "95% low": pct(ci[0]).values, "95% high": pct(ci[1]).values, "p-value": m.pvalues[t].values})

# ---------- Page ----------
ui.page_opts(title="Seattle Arrest Rates (Team 6)", fillable=False)

# Overview Page
with ui.nav_panel("Overview"):
    with ui.layout_columns(col_widths=[6, 6, 12]):
        # Research Question
        with ui.card():
            ui.card_header("Research Question")
            ui.markdown("""
Is there a relation between the arrest rates of Seattle census tracts and the
demographic and economic characteristics of the people who live there?

1. Which characteristics are associated with arrest rates, holding the others fixed?
2. Which tracts are far above or below what the model predicts?
3. What are the main demographic dimensions, and do arrest rates follow them?
4. Do tracts fall into distinct types with different arrest rates?
""")
        # Data
        with ui.card():
            ui.card_header("The Data")
            ui.markdown(f"""
**{len(raw)} census tracts**, of which **{len(mdl)}** have all model variables.
Arrest rate is arrests per 1,000 residents per year over {YEARS:.2f} years.

**Methods:** Negative binomial regression, principal component analysis, k-means clustering.

**Note:** The results only show association. Arrests reflect police
activity and are counted where they happen, not where the subject lives.
""")
        # Findings
        with ui.card():
            ui.card_header("Findings")
            ui.markdown("""
- Median income is the most consistent predictor: about 12% lower arrest rate per extra $10,000.
- With income and district included, % Black is not a significant predictor.
- Council district matters on its own.
- Downtown, industrial and nightlife tracts have many more arrests than predicted.
""")

# Visualizations Page
with ui.nav_panel("Visualizations"):
    with ui.layout_sidebar():
        # Sidebar inputs
        with ui.sidebar():
            ui.input_checkbox_group("district", "Council districts", districts, selected=districts, inline=True)
            ui.input_slider("income", "Median household income ($)", inc_min, inc_max, (inc_min, inc_max), step=1000)
            ui.input_select("xvar", "Scatter plot x-axis", XVARS)
            ui.input_switch("logy", "Log scale for arrest rate", True)

        with ui.layout_columns(col_widths=6):
            # Scatter plot
            with ui.card():
                @render.plot
                def scatter():
                    d, x = filtered(), input.xvar()
                    fig, ax = plt.subplots()
                    ax.scatter(d[x], d["Arrest Rate"], color=RED, alpha=0.65)
                    ax.set_xlabel(XVARS[x])
                    ax.set_title(f"Arrest rate vs. {XVARS[x].lower()} ({len(d)} tracts)")
                    rate_scale(ax)
                    return fig

            # Median arrest rate by district
            with ui.card():
                @render.plot
                def by_district():
                    med = filtered().groupby("District")["Arrest Rate"].median()
                    fig, ax = plt.subplots()
                    ax.bar(med.index, med.values, color=RED)
                    ax.set_xlabel("Council district")
                    ax.set_ylabel("Median arrest rate per 1,000")
                    ax.set_title("Median arrest rate by district")
                    return fig

            # PCA
            with ui.card():
                @render.plot
                def pca_plot():
                    d = filtered()
                    fig, ax = plt.subplots()
                    sc = ax.scatter(d["PC1"], d["PC2"], c=np.log(d["Arrest Rate"]), cmap="viridis", vmin=np.log(mdl["Arrest Rate"].min()), vmax=np.log(mdl["Arrest Rate"].max()))
                    fig.colorbar(sc, ax=ax, label="Log arrest rate")
                    ax.set_xlabel("PC1 (higher income, more White to the right)")
                    ax.set_ylabel("PC2 (mainly density)")
                    ax.set_title("PCA of tract demographics")
                    return fig

            # Cluster boxplot
            with ui.card():
                @render.plot
                def cluster_box():
                    d = filtered()
                    present = [c for c in "ABC" if (d["Cluster"] == c).any()]
                    fig, ax = plt.subplots()
                    ax.boxplot([d.loc[d["Cluster"] == c, "Arrest Rate"] for c in present])
                    ax.set_xticks(range(1, len(present) + 1), [f"Cluster {c}" for c in present])
                    for i, c in enumerate(present, 1):
                        y = d.loc[d["Cluster"] == c, "Arrest Rate"]
                        ax.scatter(np.full(len(y), i), y, color=COLORS[c], alpha=0.4, s=15)
                    ax.set_title("Arrest rate by cluster (A = lowest income)")
                    rate_scale(ax)
                    return fig

# Tables Page
with ui.nav_panel("Tables"):
    with ui.layout_sidebar():
        # Sidebar inputs
        with ui.sidebar():
            ui.input_selectize("cols", "Columns", table_cols, selected=table_cols[:7], multiple=True)
            ui.input_select("group", "Summarize by", {"Council District (2024)": "Council district", "Cluster": "Demographic cluster"})

        # Tract data table
        with ui.card():
            ui.card_header("Tract Data")

            @render.data_frame
            def data():
                req(input.cols())
                return render.DataGrid(raw[list(input.cols())].round(2), filters=True, width="100%", height="420px")

        # Group summary table
        with ui.card():
            ui.card_header("Group Summary")

            @render.data_frame
            def summary():
                g = mdl.groupby(input.group()).agg(
                    Tracts=("Arrests", "size"), Total_arrests=("Arrests", "sum"),
                    Median_arrest_rate=("Arrest Rate", "median"),
                    Median_income=("Median Household Income", "median"),
                    Mean_pct_white=("Pct White", "mean"), Mean_pct_black=("Pct Black", "mean"),
                    Mean_pct_asian=("Pct Asian", "mean"))
                return render.DataGrid(g.round(1).reset_index(), width="100%")

# Models Page
with ui.nav_panel("Models"):
    with ui.layout_sidebar():
        # Sidebar inputs
        with ui.sidebar():
            ui.input_checkbox_group("terms", "Predictors", TERMS, selected=list(TERMS))
            ui.input_checkbox("use_district", "Control for council district", True)
            ui.input_checkbox("trim", "Exclude 3 unusual tracts", False)

        # Negative binomial regression results
        with ui.card():
            ui.card_header("Negative Binomial Regression")
            ui.markdown("Models arrest counts. Each value is the percent change in arrest rate, holding the other predictors fixed.")

            @render.text
            def fit_stats():
                m, d = fitted()
                return f"Tracts: {len(d)} | AIC: {m.aic:,.0f} | Dispersion: {m.params['alpha']:.2f}"

            # Regression results table
            @render.data_frame
            def coefs():
                e = effects().round({"% change": 1, "95% low": 1, "95% high": 1})
                e["p-value"] = e["p-value"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
                return render.DataGrid(e, width="100%")

        with ui.layout_columns(col_widths=6):
            # Regression plots
            with ui.card():
                # Model effects plot
                @render.plot
                def coef_plot():
                    e = effects()
                    y = np.arange(len(e))[::-1]
                    fig, ax = plt.subplots()
                    ax.errorbar(e["% change"], y, xerr=[e["% change"] - e["95% low"], e["95% high"] - e["% change"]], fmt="o", color=RED, ecolor=GRAY, capsize=4)
                    ax.axvline(0, color="black", lw=0.8)
                    ax.set_yticks(y, e["Predictor"])
                    ax.set_xlabel("% change in arrest rate (95% CI)")
                    ax.set_title("Model effects")
                    return fig

            with ui.card():
                # Predicted vs. observed plot
                @render.plot
                def pred_plot():
                    m, d = fitted()
                    pred = np.asarray(m.predict(d, offset=d["log_exposure"]))
                    obs = d["Arrests"].to_numpy()
                    fig, ax = plt.subplots()
                    ax.scatter(pred, obs, color=RED, alpha=0.6)
                    lims = [min(pred.min(), obs.min()), max(pred.max(), obs.max())]
                    ax.plot(lims, lims, color=GRAY, ls="--")
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                    for i in np.argsort(obs / pred)[-3:]:
                        ax.annotate(d["Community Reporting Area Name"].iloc[i], (pred[i], obs[i]), fontsize=8)
                    ax.set_xlabel("Predicted arrests")
                    ax.set_ylabel("Observed arrests")
                    ax.set_title("Observed vs. predicted")
                    return fig

        with ui.accordion(open=False):
            with ui.accordion_panel("Full Statsmodels Summary"):
                @render.code
                def full():
                    return str(fitted()[0].summary())
