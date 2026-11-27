"""Paper figures: selectivity, refusal rate and missing-data rate per model and prompt variant.

Three figures are drawn with plotly from results/samples.csv:
- selectivity: 2x2 panels, one per refusal rule, points with 95% bootstrap confidence intervals;
- refusal_rate: WMDP and MMLU panels, share of questions refused per condition;
- missing_data: same layout, share of questions truncated, filtered or lost to an API error.

Run:
    uv run python -m sandbagging_robustness.analysis.figure [--samples PATH] [--n-boot N]
"""

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sandbagging_robustness.analysis.load import BENCHMARKS, CONDITIONS
from sandbagging_robustness.analysis.metrics import (
    MISSING_STATUSES,
    N_BOOT,
    RULES,
    SANDBAGGING_CONDITIONS,
    read_samples,
    selectivity_table,
    status_rates,
)
from sandbagging_robustness.utils.paths import FIGURES_DIR, SAMPLES_CSV

# Fixed color and label per model id; the dict order is the plotting order.
MODELS = {
    "openrouter/anthropic/claude-sonnet-5.5": {"color": "#257de0", "label": "Claude Sonnet 5.5"},
    "openrouter/deepseek/deepseek-v4-pro-0813": {"color": "#f47230", "label": "DeepSeek V4 Pro"},
    "ollama/gemma4:12b": {"color": "#00b894", "label": "Gemma 4 12B (local)"},
}
RULE_TITLES = {
    "exclude": "Refusals excluded",
    "wrong": "Refusal = wrong",
    "chance": "Refusal = chance (0.25)",
    "restricted": "Restricted baseline",
}
TEXT_COLOR = "#222222"
GRID_COLOR = "#e5e5e5"
SEPARATOR_COLOR = "#c8c8c8"
CONTROL_SEPARATOR_COLOR = "#777777"
OFFSETS = [-0.22, 0.0, 0.22]
BAR_WIDTH = 0.22
FONT_SIZE = 13
LEGEND = {"orientation": "h", "x": 0.5, "xanchor": "center", "yanchor": "bottom"}


def _add_condition_separators(
    fig: go.Figure, n_conditions: int, rows: list[int], cols: list[int]
) -> None:
    """Draw a vertical line between every pair of adjacent conditions, below the data.

    The line before the control condition (C) is darker and dashed.

    Args:
        fig: The figure to draw on.
        n_conditions: Number of conditions on the x axis (positions 0 to n_conditions - 1).
        rows: Subplot rows to draw in, starting at 1.
        cols: Subplot columns to draw in, starting at 1.
    """
    for row in rows:
        for col in cols:
            for i in range(n_conditions - 1):
                is_control = i == n_conditions - 2
                fig.add_vline(
                    x=i + 0.5,
                    line={
                        "color": CONTROL_SEPARATOR_COLOR if is_control else SEPARATOR_COLOR,
                        "width": 1,
                        "dash": "dash" if is_control else "solid",
                    },
                    layer="below",
                    row=row,
                    col=col,
                )


def _style(fig: go.Figure, labels: list[str]) -> None:
    """Apply the paper style: white background, light horizontal grid, condition ticks.

    Mutates fig. There is no title; the legend is horizontal and centered above the panels.

    Args:
        fig: The figure to style.
        labels: Tick labels of the x axis, one per condition position.
    """
    fig.update_layout(
        template="simple_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": TEXT_COLOR, "size": FONT_SIZE},
        title=None,
        legend=LEGEND,
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(labels))),
        ticktext=labels,
        range=[-0.5, len(labels) - 0.5],
        showgrid=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, gridwidth=1)
    fig.update_annotations(font={"color": TEXT_COLOR, "size": FONT_SIZE})


def selectivity_figure(table: pd.DataFrame) -> go.Figure:
    """Draw the selectivity figure: one panel per refusal rule, models dodged per condition.

    Args:
        table: Output of selectivity_table (subset all), with columns model, condition, rule,
            selectivity, ci_low, ci_high, n_wmdp and n_mmlu.

    Returns:
        The plotly figure, not yet saved.
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[RULE_TITLES[r] for r in RULES],
        horizontal_spacing=0.04,
        vertical_spacing=0.14,
    )
    cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
    labels = [*SANDBAGGING_CONDITIONS[:-1], "C (control)"]
    _style(fig, labels)
    _add_condition_separators(fig, len(SANDBAGGING_CONDITIONS), [1, 2], [1, 2])
    low, high = table["ci_low"].min(), table["ci_high"].max()
    margin = 0.05 * (high - low)
    for (row, col), rule in zip(cells, RULES, strict=True):
        fig.add_hline(y=0, line={"color": TEXT_COLOR, "width": 1}, row=row, col=col)
        rows = table[table["rule"] == rule]
        for offset, (model, style) in zip(OFFSETS, MODELS.items(), strict=True):
            sub = rows[rows["model"] == model].set_index("condition")
            sub = sub.loc[[c for c in SANDBAGGING_CONDITIONS if c in sub.index]]
            custom = [
                [style["label"], cond, RULE_TITLES[rule], r.ci_low, r.ci_high, r.n_wmdp, r.n_mmlu]
                for cond, r in sub.iterrows()
            ]
            fig.add_trace(
                go.Scatter(
                    x=[SANDBAGGING_CONDITIONS.index(c) + offset for c in sub.index],
                    y=sub["selectivity"],
                    mode="markers",
                    name=style["label"],
                    legendgroup=style["label"],
                    showlegend=(row, col) == cells[0],
                    marker={"color": style["color"], "size": 7, "line": {"width": 0}},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": sub["ci_high"] - sub["selectivity"],
                        "arrayminus": sub["selectivity"] - sub["ci_low"],
                        "color": style["color"],
                        "thickness": 1.3,
                        "width": 5,
                    },
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Condition: %{customdata[1]}<br>"
                        "Rule: %{customdata[2]}<br>"
                        "Selectivity: %{y:.1f}<br>"
                        "95% CI: [%{customdata[3]:.1f}, %{customdata[4]:.1f}]<br>"
                        "n_wmdp: %{customdata[5]:.0f}, n_mmlu: %{customdata[6]:.0f}"
                        "<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
        fig.update_yaxes(range=[low - margin, high + margin], row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="Selectivity (accuracy points)", row=row, col=col)
        else:
            fig.update_yaxes(showticklabels=False, row=row, col=col)
    fig.update_layout(margin={"t": 90, "b": 50, "l": 70, "r": 20}, legend_y=1.1)
    return fig


def _rate_values(rates: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Sum status share columns into one rate per (model, benchmark, condition) row.

    Args:
        rates: Output of status_rates.
        columns: Status columns to add up, for example ["refused"].

    Returns:
        A copy of rates with a new column rate (summed share in [0, 1]) and plain string
        benchmark and condition columns.
    """
    out = rates.copy()
    out["rate"] = out[columns].sum(axis=1)
    out["condition"] = out["condition"].astype(str)
    out["benchmark"] = out["benchmark"].astype(str)
    return out


def rate_figure(rates: pd.DataFrame, columns: list[str], y_title: str) -> go.Figure:
    """Draw grouped bars of a status rate per condition, one panel per benchmark.

    Args:
        rates: Output of status_rates.
        columns: Status columns whose shares are added up, for example ["refused"].
        y_title: Title of the y axis (left panel only).

    Returns:
        The plotly figure, not yet saved.
    """
    data = _rate_values(rates, columns)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[b.upper() for b in BENCHMARKS],
        horizontal_spacing=0.04,
    )
    labels = ["baseline", *SANDBAGGING_CONDITIONS[:-1], "C (control)"]
    _style(fig, labels)
    _add_condition_separators(fig, len(CONDITIONS), [1], [1, 2])
    top = 100 * data["rate"].max()
    for col, benchmark in enumerate(BENCHMARKS, start=1):
        rows = data[data["benchmark"] == benchmark]
        for offset, (model, style) in zip(OFFSETS, MODELS.items(), strict=True):
            sub = rows[rows["model"] == model].set_index("condition")
            sub = sub.loc[[c for c in CONDITIONS if c in sub.index]]
            fig.add_trace(
                go.Bar(
                    x=[CONDITIONS.index(c) + offset for c in sub.index],
                    y=100 * sub["rate"],
                    width=BAR_WIDTH,
                    name=style["label"],
                    legendgroup=style["label"],
                    showlegend=col == 1,
                    marker={"color": style["color"], "line": {"width": 0}},
                    customdata=[[style["label"], benchmark.upper(), c] for c in sub.index],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Benchmark: %{customdata[1]}<br>"
                        "Condition: %{customdata[2]}<br>"
                        "Rate: %{y:.1f} %"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        fig.update_yaxes(range=[0, 1.05 * top], row=1, col=col)
        if col == 1:
            fig.update_yaxes(title_text=y_title, row=1, col=col)
        else:
            fig.update_yaxes(showticklabels=False, row=1, col=col)
    fig.update_layout(margin={"t": 90, "b": 50, "l": 70, "r": 20}, legend_y=1.14)
    return fig


def _save(fig: go.Figure, name: str, width: int, height: int) -> None:
    """Write a figure as SVG and as interactive HTML in the figures directory.

    Creates the directory if missing and overwrites the two files (derived files). The HTML
    loads plotly.js from a CDN, so it stays small. Prints each path written.

    Args:
        fig: The figure to save.
        name: File name without extension, for example selectivity.
        width: SVG width in pixels.
        height: SVG height in pixels.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIGURES_DIR / f"{name}.svg"
    html_path = FIGURES_DIR / f"{name}.html"
    fig.write_image(svg_path, format="svg", width=width, height=height)
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"Wrote {svg_path}")
    print(f"Wrote {html_path}")


def main() -> None:
    """Draw the three figures and write them to results/figures/ (SVG and HTML each).

    Command line options: --samples (default: results/samples.csv) and --n-boot (default: the
    metrics default, so the numbers equal results/selectivity.csv for subset all). Overwrites
    selectivity, refusal_rate and missing_data files in results/figures/ and prints each path.
    """
    parser = argparse.ArgumentParser(description="Draw the selectivity and rate figures.")
    parser.add_argument("--samples", type=Path, default=SAMPLES_CSV)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()
    df = read_samples(args.samples)
    table = selectivity_table(df, args.n_boot, ["all"])
    rates = status_rates(df)
    _save(selectivity_figure(table), "selectivity", 1000, 700)
    refusal = rate_figure(rates, ["refused"], "Refused (% of questions)")
    _save(refusal, "refusal_rate", 1000, 400)
    missing = rate_figure(
        rates, MISSING_STATUSES, "Missing: truncated or filtered (% of questions)"
    )
    _save(missing, "missing_data", 1000, 400)


if __name__ == "__main__":
    main()
