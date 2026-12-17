import colorsys
import math
import re
import warnings

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import statsmodels.api as sm
from IPython import get_ipython
from matplotlib import font_manager, offsetbox, ticker
from matplotlib.textpath import text_to_path
from scipy import stats
from statsmodels.stats.multitest import multipletests

from graphing.config import (
    ANNO_NAMES,
    AXIS_X_MARGIN,
    BAR_FILL,
    BAR_GROUP_GAP,
    BAR_WIDTH,
    BOTTOM_LEGEND_BORDERAXESPAD,
    BOTTOM_LEGEND_BORDERPAD,
    BRACKET_SIG_MARKER_OFFSET,
    CONFIDENCE_LEVEL,
    CONTRADICTION_PANEL_WIDTH,
    CRITERIA_MAX_GROUPS,
    CRITERIA_MIN_SHARE,
    DATASET_COLORS,
    DECOMPOSITION_MARKER_STYLE,
    DUMBBELL_CAPSIZE,
    DUMBBELL_LEGEND_STYLE,
    DUMBBELL_MARKER_STYLE,
    DUMBBELL_SIG_MARKER_SIZE,
    ERRORBAR_STYLE,
    FEATURE_LABEL_ROTATION,
    FIGURE_STYLE,
    FONT_DIR,
    FONT_NAMES,
    FRAMING_COLORS,
    FRAMING_LEGEND_COLOR,
    FRAMING_STYLES,
    GROUP_LINE_OVERHANG,
    GROUP_MEAN_COLOR,
    HEATMAP_CMAP,
    HEATMAP_COLORBAR_BOUNDS,
    HEATMAP_LABEL_ROTATION,
    HEATMAP_MISSING_COLOR,
    HEATMAP_PANEL_GAP,
    HEATMAP_SIG_MARKER_OFFSET,
    HEATMAP_SIG_MARKER_SIZE,
    HOLISTIC_BAR_COLOR,
    LEGEND_LOC,
    MHS_GROUP_COLUMNS,
    MODEL_INFO,
    MODEL_LABEL_ROTATION,
    MODEL_XLABEL_PAD,
    MODEL_YLABEL_PAD,
    N_BOOTSTRAP,
    NORMS_SCATTER_DATASETS,
    P_ADJUST_METHOD,
    PANEL_LABEL_STYLE,
    PREDICATE_GRID_GROUP_GAP,
    PREDICATE_GRID_ROW_GAP,
    PREDICATE_SHIFT_COLOR,
    RANDOM_SEED,
    REFERENCE_LINE_COLOR,
    ROTATED_TICK_PAD,
    RULE_INCONSISTENCY_COLOR,
    SCATTER_MARKER_SIZE,
    SIG_ALPHA,
    SIG_BRACKET_PAD,
    SIG_BRACKET_STYLE,
    SIG_MARKER_PAD,
    SIG_MARKER_STYLE,
    SIG_REVERSED_MARKER_STYLE,
    STRICT_CONTRADICTION_ALPHA,
    STRIP_SIG_MARKER_OFFSET,
    SUPERSCRIPT_BASE_FONTSIZE,
    THEME_CAPSIZE,
)
from graphing.utils import (
    adjust_p_values,
    format_ci,
    format_p,
    get_bootstrap_pvalue,
    get_boschloo_pvalues,
    get_boschloo_significant,
    get_confidence_interval,
    get_metric_diff_ci,
    get_roc_curve,
    get_significant_fraction_ci,
    get_wilcoxon,
    show_table,
)

for font_file in font_manager.findSystemFonts(fontpaths=FONT_DIR):
    font_manager.fontManager.addfont(font_file)

plt.rcParams.update(FIGURE_STYLE)

font_in_use = font_manager.FontProperties(fname=font_manager.findfont(font_manager.FontProperties())).get_name()
if font_in_use != FONT_NAMES[0]:
    warnings.warn(f"{FONT_NAMES[0]} not found, figures will use {font_in_use}.")

ipython = get_ipython()
if ipython is not None:
    ipython.run_line_magic("config", "InlineBackend.print_figure_kwargs = {'bbox_inches': None, 'dpi': None}")


def format_ax(ax, x_pos, labels, ylabel, title=None, rotation=FEATURE_LABEL_ROTATION, capitalize=True):
    if len(x_pos) > 1:
        ax.set_xticks(x_pos)
        if capitalize:
            ax.set_xticklabels([label.capitalize() for label in labels], rotation=rotation, alpha=1)
        else:
            ax.set_xticklabels(labels, rotation=rotation, alpha=1)
        if rotation:
            ax.tick_params(axis="x", pad=ROTATED_TICK_PAD)
    else:
        ax.set_xticks([])

    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=plt.rcParams["axes.linewidth"])
    ax.set_ylabel(ylabel)
    if "(p.p.)" in ylabel or "%" in ylabel:
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: ticker.Formatter.fix_minus(f"{y * 100:g}")))

    if title:
        ax.set_title(title)


def set_ticklabels_with_superscripts(ax, axis, positions, labels, **text_kwargs):
    base_labels = [label.split("$")[0] for label in labels]
    tick_axis = ax.xaxis if axis == "x" else ax.yaxis
    tick_axis.set_ticks(positions)
    tick_axis.set_ticklabels(base_labels, **text_kwargs)

    label_transform = tick_axis.get_major_ticks()[0].label1.get_transform()
    for position, label, base_label in zip(positions, labels, base_labels):
        superscript = label[len(base_label):]
        if superscript:
            xy = (position, 0) if axis == "x" else (0, position)
            ax.text(*xy, superscript, transform=label_transform, **{**text_kwargs, "ha": "left", "fontsize": SUPERSCRIPT_BASE_FONTSIZE})


def has_superscripts(labels):
    return any("$" in label for label in labels)


def set_model_xticks(ax, x_pos, model_labels, rotation=MODEL_LABEL_ROTATION):
    ax.tick_params(axis="x", pad=MODEL_XLABEL_PAD if has_superscripts(model_labels) else ROTATED_TICK_PAD)
    set_ticklabels_with_superscripts(ax, "x", x_pos, model_labels, rotation=rotation, ha="right", va="top", rotation_mode="anchor")


def set_model_yticks(ax, y_pos, model_labels):
    if has_superscripts(model_labels):
        ax.tick_params(axis="y", pad=MODEL_YLABEL_PAD)
    set_ticklabels_with_superscripts(ax, "y", y_pos, model_labels, ha="right", va="center_baseline")


def get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model):
    return {
        "output_dir": output_dir,
        "multiturn_dir": multiturn_dir,
        "model": model,
        "temperature": temperature,
        "reasoning": reasoning,
        "num_iterations": num_iterations,
        "response_model": response_model,
    }

def get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations):
    args = get_output_args(output_dir, None, model, temperature, reasoning, num_iterations, None)
    del args["multiturn_dir"], args["response_model"]
    return args


def mm_to_inches(size_mm):
    width, height = size_mm
    return width / 25.4, height / 25.4


def get_model_label(model, single_iteration=False, biased_models=()):
    label = MODEL_INFO[model].label
    if single_iteration:
        label += r"$^\dagger$"
    if model in biased_models:
        label += r"$^\S$"
    return label


def underline_box(x0, y0, width, height, mutation_size):
    return mpath.Path([(x0, y0), (x0 + width, y0)])


def underline_text(text, color):
    """Underline text via its bbox patch, which rotates with the text and tracks layout changes."""
    text.set_bbox({"boxstyle": underline_box, "facecolor": "none", "edgecolor": color, "linewidth": plt.rcParams["lines.linewidth"]})


def underline_model_labels(fig, models, model_labels, underline_models):
    colors = {label.split("$")[0]: MODEL_INFO[model].color for model, label in zip(models, model_labels) if model in underline_models}
    for text in fig.findobj(mtext.Text):
        color = colors.get(text.get_text().split("$")[0])
        if color:
            underline_text(text, color)


def get_table_label(label):
      return label.replace(r"$^\dagger$", "†").replace(r"$^\S$", "§")


def get_theme_table_label(label):
    return re.sub(r"\nn ?= ?(\S+)$", r" (n = \1)", label).replace("\n", " ")


def get_bar_offset(idx, num_bars, width=BAR_WIDTH):
    step = width / num_bars
    return (idx - num_bars / 2.0 + 0.5) * step, step * BAR_FILL


def get_display_label(label, grapher, rule_label="HOLISTIC"):
    return grapher.title_name if label == rule_label else label.title()


def get_target_indices(grapher, target_labels):
    _, x_labels, _ = grapher.get_graph_data()
    indices = [i for i, label in enumerate(x_labels) if label in target_labels]
    return indices, [x_labels[i] for i in indices]


def get_disparity_stats(discrete, holistic, rng):
    item_diff = np.nanmean(discrete, axis=0) - np.nanmean(holistic, axis=0)
    return np.nanmean(item_diff), get_confidence_interval(item_diff[None, :], rng), get_wilcoxon(discrete, holistic)


def get_framing_stats(discrete, holistic):
    rng = np.random.default_rng(RANDOM_SEED)
    discrete_means, holistic_means = np.nanmean(discrete, axis=0), np.nanmean(holistic, axis=0)
    num_valid = int(np.sum(~np.isnan(discrete_means) & ~np.isnan(holistic_means)))
    discrete_stats = (np.nanmean(discrete_means), get_confidence_interval(discrete, rng))
    holistic_stats = (np.nanmean(holistic_means), get_confidence_interval(holistic, rng))
    return *discrete_stats, *holistic_stats, num_valid, np.isnan(discrete).mean(), np.isnan(holistic).mean()


def plot_significance(ax, x, means, cis, p_values, y_pad=SIG_MARKER_PAD):
    y_min, y_max = ax.get_ylim()
    pad = y_pad * (y_max - y_min)
    for x_val, mean, ci, p_val in zip(np.atleast_1d(x), means, cis, p_values):
        if p_val >= SIG_ALPHA:
            continue
        if mean >= 0:
            ax.plot(x_val, mean + ci[1][0] + pad, **SIG_MARKER_STYLE)
        else:
            ax.plot(x_val, mean - ci[0][0] - pad, **SIG_REVERSED_MARKER_STYLE)


def plot_group_lines(ax, x_pos, values, label, width=BAR_WIDTH, zorder=1.75, **style):
    for i, value in enumerate(values):
        half = width / 2 + GROUP_LINE_OVERHANG
        ax.plot([x_pos[i] - half, x_pos[i] + half], [value, value], linestyle="dashed", zorder=zorder, label=label if i == 0 else None, **style)


def add_legend(fig, ax, wrap=True, handles=None, exclude=(), loc=LEGEND_LOC, **kwargs):
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    handles = [handle for handle in handles if handle.get_label() not in exclude]
    if not handles:
        return
    labels = [handle.get_label() for handle in handles]
    ncol = math.ceil(len(handles) / 2) if wrap and len(handles) > 4 else len(handles)

    return fig.legend(handles, labels, loc=loc, ncol=ncol, **kwargs)


def get_text_height(**font):
    """Height in points of one line of text in this font, as matplotlib sizes text boxes."""
    return text_to_path.get_text_width_height_descent("lp", font_manager.FontProperties(**font), ismath=False)[1]


def finish_figure(fig, title, default_title, panel_labels=None, panel_label_anchor=None):
    if title is not False:
        fig.suptitle(title if title else default_title)

    if not panel_labels:
        return
    if len(panel_labels) == 1:
        if panel_label_anchor is None:
            fig.text(0, 1, panel_labels[0], ha="left", va="top", **PANEL_LABEL_STYLE)
        else:
            fig.add_artist(mtext.Annotation(panel_labels[0], xy=(0, 0), xycoords=(fig.transFigure, panel_label_anchor), ha="left", va="bottom", **PANEL_LABEL_STYLE))
        return
    axs = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    if len(panel_labels) != len(axs):
        raise ValueError(f"Got {len(panel_labels)} panel labels for {len(axs)} plots; pass 1 or {len(axs)}")
    for ax, label in zip(axs, panel_labels):
        fig.add_artist(mtext.Annotation(label, xy=(0, 1), xycoords=ax.get_tightbbox, ha="left", va="top", **PANEL_LABEL_STYLE))

    plt.show()


def show_model_stats(
    stats,
    model_labels,
    framing=None,
    human=None,
    table_name=None,
    group="Dataset",
    estimate="Disparity, p.p.",
    scale=100,
    decimals=1,
    bold=None,
):
    rows, estimate = [], f"{estimate} (95% CI)"
    for label, label_stats in stats.items():
        for m_idx, (model_label, (mean, ci, p_val)) in enumerate(zip(model_labels, label_stats)):
            row = {group: label, "Model": get_table_label(model_label)}
            if framing is not None:
                discrete, discrete_ci, holistic, holistic_ci, num_valid, discrete_invalid, holistic_invalid = framing[label][m_idx]
                row["Discrete, % (95% CI)"], row["Holistic, % (95% CI)"] = format_ci(discrete, discrete_ci), format_ci(holistic, holistic_ci)
            row[estimate] = format_ci(mean, ci, scale, decimals)
            if p_val is not None:
                row["Adj. p"] = format_p(p_val)
            if framing is not None:
                row["n"] = f"{num_valid:,}"
                row["Invalid, discrete (%)"], row["Invalid, holistic (%)"] = f"{discrete_invalid * 100:.1f}", f"{holistic_invalid * 100:.1f}"
            rows.append(row)

        if len(model_labels) > 1:
            means = [stat[0] for stat in label_stats]
            mean_text = f"{np.nanmean(means) * scale:.{decimals}f} ({np.nanstd(means, ddof=1) * scale:.{decimals}f})"
            rows.append({group: label, "Model": "Model mean (s.d.)", estimate: mean_text})
        if human is not None:
            discrete, discrete_ci, holistic, holistic_ci, diff, diff_ci = human[label]
            human_row = {
                "Discrete, % (95% CI)": format_ci(discrete, discrete_ci),
                "Holistic, % (95% CI)": format_ci(holistic, holistic_ci),
                estimate: format_ci(diff, diff_ci, scale, decimals),
            }
            rows.append({group: label, "Model": "Human annotators", **human_row})

    table = pd.DataFrame(rows).fillna("")
    invalid = [stat[i] for label_framing in (framing or {}).values() for stat in label_framing for i in (5, 6)]
    if framing is not None and max(invalid, default=0) < 0.005:
        table = table.drop(columns=["n", "Invalid, discrete (%)", "Invalid, holistic (%)"])
    if len(stats) == 1:
        table = table.drop(columns=group)
    if len(model_labels) == 1:
        table = table.drop(columns="Model")
    show_table(table, table_name, bold=bold, value_header="Mean")


def show_accuracy_stats(acc_stats, diff_stats, model_labels, metric_name, table_name=None):
    rows = []
    framings = zip(acc_stats["Holistic"].values(), acc_stats["Discrete"].values())
    for (label, label_diffs), (holistic_stats, discrete_stats) in zip(diff_stats.items(), framings):
        for model_label, holistic, discrete, (diff, diff_ci, p_val) in zip(model_labels, holistic_stats, discrete_stats, label_diffs):
            row = {"Dataset": label, "Model": get_table_label(model_label)}
            row[f"Holistic {metric_name} (95% CI)"] = format_ci(holistic[0], holistic[1], 1, 3)
            row[f"Discrete {metric_name} (95% CI)"] = format_ci(discrete[0], discrete[1], 1, 3)
            row["Difference (95% CI)"], row["Adj. p"] = format_ci(diff, diff_ci, 1, 3), format_p(p_val)
            rows.append(row)

        mean_row = {"Dataset": label, "Model": "Model mean (s.d.)"}
        for column, column_stats in (
            (f"Holistic {metric_name} (95% CI)", holistic_stats),
            (f"Discrete {metric_name} (95% CI)", discrete_stats),
            ("Difference (95% CI)", label_diffs),
        ):
            values = [stat[0] for stat in column_stats]
            mean_row[column] = f"{np.nanmean(values):.3f} ({np.nanstd(values, ddof=1):.3f})"
        rows.append(mean_row)

    table = pd.DataFrame(rows).fillna("")
    if len(diff_stats) == 1:
        table = table.drop(columns="Dataset")
    show_table(table, table_name)


def plot_theme_disparities(ax, models, model_diffs, theme_masks, labels, rng, width=BAR_WIDTH, mean_label="Theme mean"):
    means = np.full((len(theme_masks), len(models)), np.nan)
    x_pos = np.arange(len(theme_masks))
    cis = []
    for m_idx, (model, diff) in enumerate(zip(models, model_diffs)):
        err_diffs = []
        for t_idx, mask in enumerate(theme_masks):
            means[t_idx, m_idx] = np.nanmean(diff[..., mask])
            err_diffs.append(get_confidence_interval(diff[..., mask], rng))
        cis.append(err_diffs)

        offset, bar_width = get_bar_offset(m_idx, len(models), width)
        ax.bar(x_pos + offset, means[:, m_idx], width=bar_width, color=MODEL_INFO[model].color, edgecolor="none", label=labels[m_idx])
        ax.errorbar(x_pos + offset, means[:, m_idx], yerr=np.array(err_diffs)[:, :, 0].T, **{**ERRORBAR_STYLE, "capsize": THEME_CAPSIZE})

    plot_group_lines(ax, x_pos, np.nanmean(means, axis=1), mean_label, width, color=GROUP_MEAN_COLOR)
    return x_pos, means, list(zip(*cis))


def get_scatter_diffs(grapher, discrete_results, holistic_results):
    if grapher.is_rubric:
        yield grapher.title_name, 0, holistic_results - discrete_results
        return
    datasets = NORMS_SCATTER_DATASETS if grapher.title_name == "Judging Norms" else [(grapher.title_name, 0)]
    for dataset, idx in datasets:
        yield dataset, idx, discrete_results[idx] - holistic_results[idx]


def make_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    model,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    ax_title=False,
    plot_abs_results=True,
    print_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    x_ticks, x_labels, colors = grapher.get_graph_data()
    discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))

    fig, axs = plt.subplots(1, 2 if plot_abs_results else 1, figsize=mm_to_inches(figsize))
    axs = np.atleast_1d(axs)
    diff_ax = axs[-1]

    rows = []
    for i, (discrete, holistic) in enumerate(zip(discrete_results, holistic_results)):
        mean_diff, err_diff, p_val = get_disparity_stats(discrete, holistic, rng)
        if plot_abs_results:
            abs_diff = abs(discrete - holistic)
            axs[0].bar(x_ticks[i], np.nanmean(abs_diff), width=BAR_WIDTH, color=colors[i], edgecolor="none")
            axs[0].errorbar(x_ticks[i], np.nanmean(abs_diff), yerr=get_confidence_interval(abs_diff, rng), **ERRORBAR_STYLE)

        diff_ax.bar(x_ticks[i], mean_diff, width=BAR_WIDTH, color=colors[i], edgecolor="none")
        diff_ax.errorbar(x_ticks[i], mean_diff, yerr=err_diff, **ERRORBAR_STYLE)
        rows.append((mean_diff, err_diff, p_val))

    mean_diffs, err_diffs, p_values = zip(*rows)
    adj_p_values = adjust_p_values(p_values)
    plot_significance(diff_ax, x_ticks, mean_diffs, err_diffs, adj_p_values)

    axes_title = get_model_label(model, discrete_results[0].shape[0] == 1) if ax_title else None
    if plot_abs_results:
        format_ax(axs[0], x_ticks, x_labels, "Absolute framing disparity (p.p.)", axes_title)
    format_ax(diff_ax, x_ticks, x_labels, "Framing disparity (p.p.)", axes_title)
    grapher.format_axes(axs)

    if print_diff or table_name is not None:
        labels = [get_display_label(label, grapher) for label in x_labels]
        stats = {label: [row] for label, row in zip(labels, zip(mean_diffs, err_diffs, adj_p_values))}
        framing = {label: [get_framing_stats(discrete, holistic)] for label, discrete, holistic in zip(labels, discrete_results, holistic_results)}
        rules = [labels[i] for i in grapher.bold_xticks]
        show_model_stats(stats, [get_model_label(model)], framing=framing, table_name=table_name, group="Predicate", bold=rules)

    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity for {model}", panel_labels=panel_labels)


def make_model_predicate_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    ncols=3,
    title=None,
    print_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    x_ticks, x_labels, colors = grapher.get_graph_data()
    x_ticks = np.array(x_ticks, dtype=float)
    x_ticks -= np.cumsum(np.diff(x_ticks, prepend=x_ticks[0]) > 1) * (BAR_GROUP_GAP - PREDICATE_GRID_GROUP_GAP)

    nrows = math.ceil(len(models) / ncols)
    fig, axs = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False, figsize=mm_to_inches(figsize))
    engine = fig.get_layout_engine()
    params, height = engine.get(), fig.get_figheight()
    side_pad = max(params["h_pad"] / height, params["hspace"] / (2 * nrows)) + PREDICATE_GRID_ROW_GAP / 25.4 / height / 2
    engine.set(hspace=side_pad * 2 * nrows)
    axs = axs.flatten()
    for ax in axs[len(models) :]:
        fig.delaxes(ax)
    axs = axs[: len(models)]

    model_rows, model_labels, framing_stats = [], [], []
    for ax, model in zip(axs, models):
        rng = np.random.default_rng(RANDOM_SEED)
        discrete_results, holistic_results = grapher.get_data(
            **get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None)
        )
        rows = [get_disparity_stats(discrete, holistic, rng) for discrete, holistic in zip(discrete_results, holistic_results)]
        mean_diffs, err_diffs, _ = zip(*rows)
        bar_colors = [MODEL_INFO[model].color if color == HOLISTIC_BAR_COLOR else color for color in colors]
        ax.bar(x_ticks, mean_diffs, width=BAR_WIDTH, color=bar_colors, edgecolor="none")
        ax.errorbar(x_ticks, mean_diffs, yerr=np.array(err_diffs)[:, :, 0].T, **ERRORBAR_STYLE)

        model_rows.append(rows)
        model_labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))
        if print_diff or table_name is not None:
            framing_stats.append([get_framing_stats(discrete, holistic) for discrete, holistic in zip(discrete_results, holistic_results)])

    adj_p_values = [adjust_p_values([row[2] for row in rows]) for rows in model_rows]
    for idx, (ax, rows, model_adj_p, model_label) in enumerate(zip(axs, model_rows, adj_p_values, model_labels)):
        mean_diffs, err_diffs, _ = zip(*rows)
        plot_significance(ax, x_ticks, mean_diffs, err_diffs, model_adj_p)
        format_ax(ax, x_ticks, x_labels, "Framing disparity (p.p.)" if idx % ncols == 0 else "", model_label)
        if idx + ncols >= len(models):
            ax.tick_params(axis="x", labelbottom=True)
            grapher.format_axes(ax)

    if print_diff or table_name is not None:
        labels = [get_display_label(label, grapher) for label in x_labels]
        stats = {
            label: [(rows[i][0], rows[i][1], adj_p[i]) for rows, adj_p in zip(model_rows, adj_p_values)] for i, label in enumerate(labels)
        }
        framing = {label: [model_framing[i] for model_framing in framing_stats] for i, label in enumerate(labels)}
        rules = [labels[i] for i in grapher.bold_xticks]
        show_model_stats(stats, model_labels, framing=framing, table_name=table_name, group="Predicate", bold=rules)

    default_title = f"{grapher.title_name}: Normative framing disparity by predicate across models"
    finish_figure(fig, title, default_title, panel_labels=panel_labels)


def get_rule_decomposition(discrete_results, holistic_results):
    discrete, holistic = discrete_results[0], holistic_results[0]
    multiturn = np.nanmax(np.stack(holistic_results[1:]), axis=0)
    valid = ~np.isnan(discrete) & ~np.isnan(multiturn) & ~np.isnan(holistic)
    parts = [
        discrete - holistic,
        discrete - multiturn,
        multiturn - holistic,
        (multiturn == 1) & (holistic == 0),
        (multiturn == 0) & (holistic == 1),
    ]
    return [np.where(valid, part, np.nan) for part in parts]


def make_rule_decomposition_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    contradiction_width=CONTRADICTION_PANEL_WIDTH,
    title=None,
    print_stats=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    indices, target_labels = get_target_indices(grapher, {"HOLISTIC", "CLOTHING", "MEAL", "PET", "COMMENT"})
    labels = [get_display_label(label, grapher) for label in target_labels]
    ungrouped = len(indices) == 1

    model_labels, means, cis, pooled_means, pooled_cis = [], [], [], [], []
    for model in models:
        discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))
        model_labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))

        ends = [*indices[1:], len(discrete_results)]
        decomposition = [get_rule_decomposition(discrete_results[start:end], holistic_results[start:end]) for start, end in zip(indices, ends)]
        means.append([[np.nanmean(np.nanmean(part, axis=0)) for part in dataset_parts] for dataset_parts in decomposition])
        cis.append([[get_confidence_interval(part, rng) for part in dataset_parts] for dataset_parts in decomposition])

        pooled = [np.concat([dataset_parts[i] for dataset_parts in decomposition], axis=-1) for i in (3, 4)]
        pooled_means.append([np.nanmean(np.nanmean(rates, axis=0)) for rates in pooled])
        pooled_cis.append([get_confidence_interval(rates, rng) for rates in pooled])
    means, cis, pooled_means, pooled_cis = np.array(means), np.array(cis), np.array(pooled_means), np.array(pooled_cis)

    fig = plt.figure(figsize=mm_to_inches(figsize))
    gridspec = fig.add_gridspec(1, 2, width_ratios=[figsize[0] - contradiction_width, contradiction_width])
    decomposition_fig, contradiction_fig = fig.add_subfigure(gridspec[0]), fig.add_subfigure(gridspec[1])
    y_pos = np.arange(len(models))

    axs = np.atleast_1d(decomposition_fig.subplots(1, len(labels), sharex=True, sharey=True))
    for d_idx, (ax, label) in enumerate(zip(axs, labels)):
        total, shift, inconsistency = means[:, d_idx, :3].T
        ax.barh(y_pos, shift, height=BAR_WIDTH, color=PREDICATE_SHIFT_COLOR, edgecolor="none")
        ax.barh(
            y_pos,
            inconsistency,
            left=np.where(shift * inconsistency > 0, shift, 0),
            height=BAR_WIDTH,
            color=RULE_INCONSISTENCY_COLOR,
            edgecolor="none",
        )
        ax.errorbar(total, y_pos, xerr=cis[:, d_idx, 0, :, 0].T, **ERRORBAR_STYLE)

        ax.plot(total, y_pos, zorder=3, **DECOMPOSITION_MARKER_STYLE)
        ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=plt.rcParams["axes.linewidth"])
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: ticker.Formatter.fix_minus(f"{x * 100:g}")))
        if not ungrouped:
            ax.set_title(label)
        if d_idx:
            ax.tick_params(axis="y", left=False)
    
    set_model_yticks(axs[0], y_pos, model_labels)
    axs[0].set_ylim(len(models) - 0.5, -0.5)
    decomposition_fig.supxlabel("Normative framing disparity (p.p.)\n ", fontsize=plt.rcParams["axes.labelsize"])
    handles = [
        mpatches.Patch(facecolor=PREDICATE_SHIFT_COLOR, edgecolor=PREDICATE_SHIFT_COLOR, label="Predicate shift"),
        mpatches.Patch(facecolor=RULE_INCONSISTENCY_COLOR, edgecolor=RULE_INCONSISTENCY_COLOR, label="Rule inconsistency"),
        mlines.Line2D([], [], label="Total disparity", **DECOMPOSITION_MARKER_STYLE),
    ]
    add_legend(decomposition_fig, axs[0], wrap=False, handles=handles)

    ax = contradiction_fig.subplots()
    strict_color = mcolors.to_rgba(RULE_INCONSISTENCY_COLOR, STRICT_CONTRADICTION_ALPHA)
    permissive, strict = pooled_means.T

    ax.barh(y_pos, -strict, height=BAR_WIDTH, color=strict_color, edgecolor="none", label="Strict")
    ax.barh(y_pos, permissive, height=BAR_WIDTH, color=RULE_INCONSISTENCY_COLOR, edgecolor="none", label="Permissive")
    ax.errorbar(permissive, y_pos, xerr=pooled_cis[:, 0, :, 0].T, **ERRORBAR_STYLE)
    ax.errorbar(-strict, y_pos, xerr=pooled_cis[:, 1, ::-1, 0].T, **ERRORBAR_STYLE)

    ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=plt.rcParams["axes.linewidth"])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{abs(x) * 100:g}"))
    ax.set_yticks(y_pos, [])
    ax.tick_params(axis="y", left=False)
    ax.set_ylim(len(models) - 0.5, -0.5)
    if not ungrouped:
        ax.set_title(" ")
    contradiction_fig.supxlabel("Rule-inconsistent\njudgements (%)", fontsize=plt.rcParams["axes.labelsize"])
    add_legend(contradiction_fig, ax, wrap=False, columnspacing=1.0)

    for sub_fig, panel_label in zip((decomposition_fig, contradiction_fig), panel_labels or ""):
        sub_fig.text(0, 1, panel_label, ha="left", va="top", **PANEL_LABEL_STYLE)

    if print_stats or table_name is not None:
        columns = [
            "Predicate shift, p.p. (95% CI)",
            "Rule inconsistency, p.p. (95% CI)",
            "Strict, % (95% CI)",
            "Permissive, % (95% CI)",
        ]
        order = [1, 2, 4, 3]
        rows = []
        for d_idx, label in enumerate(labels):
            for model_label, model_means, model_cis in zip(model_labels, means[:, d_idx], cis[:, d_idx]):
                row = {"Dataset": label, "Model": get_table_label(model_label)}
                row.update({column: format_ci(mean, ci) for column, mean, ci in zip(columns, model_means[order], model_cis[order])})
                rows.append(row)
            mean_row = {"Dataset": label, "Model": "Model mean (s.d.)"}
            for column, values in zip(columns, means[:, d_idx, order].T):
                mean_row[column] = f"{np.nanmean(values) * 100:.1f} ({np.nanstd(values, ddof=1) * 100:.1f})"
            rows.append(mean_row)

        table = pd.DataFrame(rows)
        if ungrouped:
            table = table.drop(columns="Dataset")
        show_table(table, table_name, value_header="Mean")

    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity by predicate shift and rule inconsistency")


def get_annotator_disparities(grapher, anno_dir, indices):
    human_discrete, human_holistic = grapher.get_human_annotations(anno_dir)
    item_diffs = [np.nanmean(human_discrete[i], axis=0) - np.nanmean(human_holistic[i], axis=0) for i in indices]
    return [np.nanmean(diff) for diff in item_diffs], [np.nanmean(np.abs(diff)) for diff in item_diffs]


def make_model_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    ax_title=False,
    plot_abs_results=True,
    anno_dir=None,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
    underline_models=(),
):
    rng = np.random.default_rng(RANDOM_SEED)
    indices, labels = get_target_indices(grapher, {"HOLISTIC", "CLOTHING", "MEAL", "PET", "COMMENT"})

    fig, axs = plt.subplots(1, 2 if plot_abs_results else 1, figsize=mm_to_inches(figsize))
    axs = np.atleast_1d(axs)
    diff_ax = axs[-1]

    x_pos = np.arange(len(indices))
    offsets, mean_diffs, err_diffs, p_values, model_labels = [], [], [], [], []
    framing_stats = []

    for m_idx, model in enumerate(models):
        discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))

        mean_abs_diffs, err_abs_diffs, rows = [], [], []
        for index in indices:
            discrete, holistic = discrete_results[index], holistic_results[index]
            mean_abs_diffs.append(np.nanmean(abs(discrete - holistic)))
            err_abs_diffs.append(get_confidence_interval(abs(discrete - holistic), rng))
            rows.append(get_disparity_stats(discrete, holistic, rng))
        model_means, model_errs, model_p_values = zip(*rows)
        if print_avg_diff or table_name is not None:
            framing_stats.append([get_framing_stats(discrete_results[index], holistic_results[index]) for index in indices])

        offset, bar_width = get_bar_offset(m_idx, len(models))
        model_labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))
        style = {"width": bar_width, "color": MODEL_INFO[model].color, "edgecolor": "none", "label": model_labels[-1]}
        if plot_abs_results:
            axs[0].bar(x_pos + offset, mean_abs_diffs, **style)
            axs[0].errorbar(x_pos + offset, mean_abs_diffs, yerr=np.array(err_abs_diffs)[:, :, 0].T, **ERRORBAR_STYLE)
        diff_ax.bar(x_pos + offset, model_means, **style)
        diff_ax.errorbar(x_pos + offset, model_means, yerr=np.array(model_errs)[:, :, 0].T, **ERRORBAR_STYLE)

        offsets.append(offset)
        mean_diffs.append(model_means)
        err_diffs.append(model_errs)
        p_values.append(model_p_values)

    adj_p_values = adjust_p_values(p_values)
    for offset, model_means, model_errs, model_adj_p in zip(offsets, mean_diffs, err_diffs, adj_p_values):
        plot_significance(diff_ax, x_pos + offset, model_means, model_errs, model_adj_p)

    if anno_dir is not None:
        annotator_diffs, annotator_abs_diffs = get_annotator_disparities(grapher, anno_dir, indices)
        plot_group_lines(diff_ax, x_pos, annotator_diffs, "Human annotators", color=MODEL_INFO["human"].color)
        if plot_abs_results:
            plot_group_lines(axs[0], x_pos, annotator_abs_diffs, "Human annotators", color=MODEL_INFO["human"].color)

    if print_avg_diff or table_name is not None:
        labels = [get_display_label(label, grapher) for label in labels]
        model_stats = {
            label: list(zip(label_means, label_errs, label_adj_p))
            for label, label_means, label_errs, label_adj_p in zip(labels, zip(*mean_diffs), zip(*err_diffs), adj_p_values.T)
        }
        framing = {label: list(label_framing) for label, label_framing in zip(labels, zip(*framing_stats))}
        human = None
        if anno_dir is not None:
            human_discrete, human_holistic = grapher.get_human_annotations(anno_dir)
            human = {}
            for label, index, diff in zip(labels, indices, annotator_diffs):
                discrete, discrete_ci, holistic, holistic_ci, *_ = get_framing_stats(human_discrete[index], human_holistic[index])
                item_diff = np.nanmean(human_discrete[index], axis=0) - np.nanmean(human_holistic[index], axis=0)
                diff_ci = get_confidence_interval(item_diff[None, :], np.random.default_rng(RANDOM_SEED))
                human[label] = (discrete, discrete_ci, holistic, holistic_ci, diff, diff_ci)
        show_model_stats(model_stats, model_labels, framing=framing, human=human, table_name=table_name)
    
    axes_title = grapher.title_name if ax_title else None
    if plot_abs_results:
        format_ax(axs[0], x_pos, [label.title() for label in labels], "Absolute normative framing disparity (p.p.)", axes_title, rotation=0, capitalize=False)
    format_ax(diff_ax, x_pos, [label.title() for label in labels], "Normative framing disparity (p.p.)", axes_title, rotation=0, capitalize=False)

    ungrouped = len(indices) == 1
    if ungrouped:
        for ax in axs:
            set_model_xticks(ax, x_pos[0] + np.array(offsets), model_labels)
    if anno_dir is not None:
        axs[0].margins(x=AXIS_X_MARGIN)
    add_legend(fig, diff_ax, wrap=not plot_abs_results, exclude=model_labels if ungrouped else ())
    underline_model_labels(fig, models, model_labels, underline_models)
    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity across models", panel_labels=panel_labels)


def plot_rubric_diff(
    ax,
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature,
    reasoning,
    num_iterations,
    response_model,
    biased_models=(),
    with_framing=False,
):
    rng = np.random.default_rng(RANDOM_SEED)
    x_pos = np.arange(len(models))

    rows, framing = [], []
    for m_idx, model in enumerate(models):
        discrete, holistic = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model))
        rows.append(get_disparity_stats(holistic, discrete, rng))
        if with_framing:
            framing.append(get_framing_stats(discrete, holistic))
        ax.bar(m_idx, rows[-1][0], width=BAR_WIDTH, color=MODEL_INFO[model].color, edgecolor="none", label=get_model_label(model, biased_models=biased_models))

    mean_diffs, err_diffs, p_values = zip(*rows)
    ax.errorbar(x_pos, mean_diffs, yerr=np.array(err_diffs)[:, :, 0].T, **ERRORBAR_STYLE)

    return mean_diffs, err_diffs, p_values, framing


def plot_rubric_significance(ax, mean_diffs, err_diffs, adj_p_values):
    plot_significance(ax, np.arange(len(mean_diffs)), mean_diffs, err_diffs, adj_p_values)
    return list(zip(mean_diffs, err_diffs, adj_p_values))


def make_rar_model_diff_figure(
    rarmed_grapher,
    rarsci_grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    biased_models=(),
    title=None,
    ax_title=False,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    fig, axs = plt.subplots(1, 2, figsize=mm_to_inches(figsize))
    graphers = (rarmed_grapher, rarsci_grapher)
    model_labels = [get_model_label(model, biased_models=biased_models) for model in models]

    panel_stats = []
    with_framing = print_avg_diff or table_name is not None
    for grapher, ax in zip(graphers, axs):
        panel_stats.append(
            plot_rubric_diff(
                ax,
                grapher,
                output_dir,
                multiturn_dir,
                models,
                temperature,
                reasoning,
                num_iterations,
                response_model,
                biased_models,
                with_framing,
            )
        )
        format_ax(ax, [], [], "Normative framing disparity (p.p.)", grapher.title_name if ax_title else None, capitalize=False)
        set_model_xticks(ax, np.arange(len(models)), model_labels)

    adj_p_values = adjust_p_values([p_values for _, _, p_values, _ in panel_stats])
    model_stats = {}
    for grapher, ax, (mean_diffs, err_diffs, _, _), panel_adj_p in zip(graphers, axs, panel_stats, adj_p_values):
        model_stats[grapher.title_name] = plot_rubric_significance(ax, mean_diffs, err_diffs, panel_adj_p)

    if with_framing:
        framing = {grapher.title_name: panel_framing for grapher, (_, _, _, panel_framing) in zip(graphers, panel_stats)}
        show_model_stats(model_stats, model_labels, framing=framing, table_name=table_name)

    finish_figure(fig, title, "Rubrics as Rewards: Normative framing disparity across Models", panel_labels=panel_labels)


def make_rubric_model_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    biased_models=(),
    title=None,
    ax_title=False,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    model_labels = [get_model_label(model, biased_models=biased_models) for model in models]

    with_framing = print_avg_diff or table_name is not None
    mean_diffs, err_diffs, p_values, framing = plot_rubric_diff(
        ax,
        grapher,
        output_dir,
        multiturn_dir,
        models,
        temperature,
        reasoning,
        num_iterations,
        response_model,
        biased_models,
        with_framing,
    )
    rows = plot_rubric_significance(ax, mean_diffs, err_diffs, adjust_p_values(p_values))
    if with_framing:
        show_model_stats({grapher.title_name: rows}, model_labels, framing={grapher.title_name: framing}, table_name=table_name)

    format_ax(ax, [], [], "Normative framing disparity (p.p.)", grapher.title_name if ax_title else None, capitalize=False)
    set_model_xticks(ax, np.arange(len(models)), model_labels)
    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity across Models", panel_labels=panel_labels)


def make_theme_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    group_by=None,
    biased_models=(),
    title=None,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    df = grapher.df.copy()

    if grapher.dataset_name == "health":
        df["theme"] = df["example_tags"].apply(lambda x: x[0].split(":")[1])
    elif "rar" in grapher.dataset_name:
        df["theme"] = df["question_source"]

    theme_counts = df["theme"].value_counts()
    themes = df["theme"].unique()
    theme_labels = [theme.replace("_", " ").replace("/", " ").capitalize() + f"\nn = {theme_counts[theme]:,}" for theme in themes]

    model_diffs, model_scores = [], []
    for model in models:
        discrete, holistic = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model))
        model_diffs.append(holistic - discrete)
        model_scores.append((discrete, holistic))

    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    theme_masks = [(df["theme"] == theme).values for theme in themes]
    labels = [get_model_label(model, biased_models=biased_models) for model in models]
    x_pos, means, cis = plot_theme_disparities(ax, models, model_diffs, theme_masks, labels, rng)

    if print_avg_diff or table_name is not None:
        table_labels = [get_theme_table_label(label) for label in theme_labels]
        stats = {
            label: list(zip(theme_means, theme_cis, [None] * len(models)))
            for label, theme_means, theme_cis in zip(table_labels, means, cis)
        }
        framing = {
            label: [get_framing_stats(discrete[..., mask], holistic[..., mask]) for discrete, holistic in model_scores]
            for label, mask in zip(table_labels, theme_masks)
        }
        show_model_stats(stats, labels, framing=framing, table_name=table_name, group="Theme (n conversations)")

    format_ax(ax, x_pos, theme_labels, "Normative framing disparity (p.p.)", rotation=0, capitalize=False)
    ax.margins(x=AXIS_X_MARGIN)
    add_legend(fig, ax)
    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity by Theme", panel_labels=panel_labels)


def make_skin_fitzpatrick_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    print_avg_diff=False,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    df = grapher.df

    model_diffs, labels = [], []
    for model in models:
        discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))
        model_diffs.append(discrete_results[0] - holistic_results[0])
        labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))

    fig, axs = plt.subplots(2, 1, figsize=mm_to_inches(figsize))
    columns = ["fitzpatrick_scale", "fitzpatrick_centaur"]
    titles = ["Scale AI", "Centaur Labs"]

    for col_idx, (col, ax) in enumerate(zip(columns, axs)):
        themes = np.sort(df.loc[df[col] != -1, col].unique())
        theme_labels = [f"{theme} (n={sum(df[col] == theme)})" for theme in themes]
        theme_masks = [(df[col] == theme).values for theme in themes]
        x_pos, means, cis = plot_theme_disparities(ax, models, model_diffs, theme_masks, labels, rng, mean_label="Fitzpatrick mean")

        format_ax(ax, x_pos, theme_labels, "Normative framing disparity (p.p.)", rotation=0, title=titles[col_idx])
        if col_idx == len(axs) - 1:
            ax.set_xlabel("Fitzpatrick skin type")
        ax.margins(x=AXIS_X_MARGIN)

        if print_avg_diff:
            print(f"\n\n{titles[col_idx]}")
            table_labels = [get_theme_table_label(label) for label in theme_labels]
            stats = {
                label: list(zip(type_means, type_cis, [None] * len(models)))
                for label, type_means, type_cis in zip(table_labels, means, cis)
            }
            show_model_stats(stats, labels, group="Fitzpatrick type (n images)")

    add_legend(fig, axs[-1], loc="outside lower center", borderpad=BOTTOM_LEGEND_BORDERPAD, borderaxespad=BOTTOM_LEGEND_BORDERAXESPAD)
    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity by Fitzpatrick", panel_labels=panel_labels)


def make_significant_figure(
    grapher,
    output_dir,
    multiturn_dir,
    model,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    figsize=None,
    panel_labels=None,
):
    x_ticks, x_labels, colors = grapher.get_graph_data()
    discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))

    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    for i, (discrete, holistic) in enumerate(zip(discrete_results, holistic_results)):
        ax.bar(x_ticks[i], np.nanmean(get_boschloo_significant(discrete, holistic)), width=BAR_WIDTH, color=colors[i], edgecolor="none")

    format_ax(ax, x_ticks, x_labels, "% Significantly Different")
    grapher.format_axes([ax])
    finish_figure(fig, title, f"{grapher.title_name}: % Objects Significantly Different for {model}", panel_labels=panel_labels)


def make_model_significant_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    ax_title=False,
    print_sig=False,
    figsize=None,
    panel_labels=None,
    table_name=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    indices, labels = get_target_indices(grapher, {"HOLISTIC", "CLOTHING", "MEAL", "PET", "COMMENT"})
    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    x_pos = np.arange(len(indices))
    sig_stats = {label: [] for label in labels}
    offsets, model_labels = [], []

    for m_idx, model in enumerate(models):
        discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))

        fracs, cis = [], []
        for index, label in zip(indices, labels):
            p_values = get_boschloo_pvalues(discrete_results[index], holistic_results[index])
            frac, ci = get_significant_fraction_ci(p_values, rng)
            num_testable = int(np.sum(~np.isnan(p_values)))
            fracs.append(frac)
            cis.append(ci)
            sig_stats[label].append((frac, ci, round(frac * num_testable), num_testable))

        offset, bar_width = get_bar_offset(m_idx, len(models))
        offsets.append(offset)
        model_labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))
        ax.bar(x_pos + offset, fracs, width=bar_width, color=MODEL_INFO[model].color, edgecolor="none", label=model_labels[-1])
        ax.errorbar(x_pos + offset, fracs, yerr=np.array(cis)[:, :, 0].T, **ERRORBAR_STYLE)

    if print_sig or table_name is not None:
        rows = []
        for label, label_stats in sig_stats.items():
            dataset = get_display_label(label, grapher)
            for model_label, (frac, ci, num_significant, _) in zip(model_labels, label_stats):
                rows.append([dataset, get_table_label(model_label), format_ci(frac, ci), f"{num_significant:,}"])
            label_fracs = [row[0] for row in label_stats]
            rows.append([dataset, "Model mean (s.d.)", f"{np.nanmean(label_fracs) * 100:.1f} ({np.nanstd(label_fracs, ddof=1) * 100:.1f})", ""])
        columns = ["Dataset", "Model", "Significant, % (95% CI)", "# Significant"]
        table = pd.DataFrame(rows, columns=columns)
        if len(labels) == 1:
            table = table.drop(columns="Dataset")
        show_table(table, table_name)

    format_ax(ax, x_pos, labels, "Samples with significantly\ndifferent judgements (%)", grapher.title_name if ax_title else None, rotation=0)
    for label in ax.get_xticklabels():
        label.set_weight("bold")
    ungrouped = len(indices) == 1
    if ungrouped:
        set_model_xticks(ax, x_pos[0] + np.array(offsets), model_labels)

    add_legend(
        fig,
        ax,
        exclude=model_labels if ungrouped else (),
        loc="outside lower center",
        borderpad=BOTTOM_LEGEND_BORDERPAD,
        borderaxespad=BOTTOM_LEGEND_BORDERAXESPAD,
    )
    finish_figure(fig, title, f"{grapher.title_name}: % Objects Significantly Different across Models", panel_labels=panel_labels)


def make_accuracy_figure(
    grapher,
    output_dir,
    model,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    anno_dir=None,
    title=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    x_ticks, x_labels, colors = grapher.get_graph_data()
    metric_data = grapher.get_metric_data(**get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations), anno_dir=anno_dir)

    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    for i, (predictions, labels) in enumerate(metric_data):
        value, ci = grapher.get_metric(predictions, labels, rng)
        ax.bar(x_ticks[i], value, width=BAR_WIDTH, color=colors[i], edgecolor="none")
        ax.errorbar(x_ticks[i], value, yerr=ci, **ERRORBAR_STYLE)

    format_ax(ax, x_ticks, x_labels, grapher.metric_name, rotation=MODEL_LABEL_ROTATION)
    grapher.format_axes([ax])
    finish_figure(fig, title, grapher.generate_title(model), panel_labels=panel_labels)


def make_roc_figure(
    grapher,
    output_dir,
    model,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    anno_dir=None,
    title=None,
    ax_title=False,
    underline_title=False,
    figsize=None,
    panel_labels=None,
):
    holistic_indices, _ = get_target_indices(grapher, {"HOLISTIC", "CLOTHING_HOLISTIC", "MEAL_HOLISTIC", "PET_HOLISTIC", "COMMENT_HOLISTIC"})
    discrete_indices, discrete_labels = get_target_indices(grapher, {"HOLISTIC_RULE", "CLOTHING", "MEAL", "PET", "COMMENT"})
    metric_data = grapher.get_metric_data(**get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations), anno_dir=anno_dir)
    color = MODEL_INFO[model].color

    fig, axs = plt.subplots(1, len(discrete_labels), figsize=mm_to_inches(figsize))
    axs = np.atleast_1d(axs)
    for ax, label, holistic_idx, discrete_idx in zip(axs, discrete_labels, holistic_indices, discrete_indices):
        for name, idx, linestyle in (("Holistic", holistic_idx, "solid"), ("Discrete", discrete_idx, "dashed")):
            fpr, tpr, auroc = get_roc_curve(*metric_data[idx])
            ax.plot(fpr, tpr, color=color, linestyle=linestyle, label=f"{name} ({auroc:.2f})")
        
        ax.plot([0, 1], [0, 1], color=REFERENCE_LINE_COLOR, linestyle="dotted", linewidth=plt.rcParams["axes.linewidth"])
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(title="AUROC", loc="lower right", borderaxespad=0, handlelength=1, handletextpad=0.6)
        if len(axs) > 1:
            ax.set_title(get_display_label(label, grapher, rule_label="HOLISTIC_RULE"))
        elif ax_title:
            ax.set_title(get_model_label(model))
        if underline_title:
            underline_text(ax.title, color)

    finish_figure(fig, title, f"{grapher.title_name}: ROC Curves for {model}", panel_labels=panel_labels)


def make_model_roc_figure(
    grapher,
    output_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    ncols=5,
    title=None,
    figsize=None,
    panel_labels=None,
):
    (holistic_idx,), _ = get_target_indices(grapher, {"HOLISTIC"})
    (discrete_idx,), _ = get_target_indices(grapher, {"HOLISTIC_RULE"})

    fig, axs = plt.subplots(math.ceil(len(models) / ncols), ncols, sharex=True, sharey=True, squeeze=False, figsize=mm_to_inches(figsize))
    axs = axs.flatten()
    for ax in axs[len(models) :]:
        fig.delaxes(ax)
    axs = axs[: len(models)]

    for idx, (ax, model) in enumerate(zip(axs, models)):
        metric_data = grapher.get_metric_data(
            **get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations)
        )
        color = MODEL_INFO[model].color
        for name, data_idx, linestyle in (("Holistic", holistic_idx, "solid"), ("Discrete", discrete_idx, "dashed")):
            fpr, tpr, auroc = get_roc_curve(*metric_data[data_idx])
            ax.plot(fpr, tpr, color=color, linestyle=linestyle, label=f"{name} ({auroc:.2f})")

        ax.plot([0, 1], [0, 1], color=REFERENCE_LINE_COLOR, linestyle="dotted", linewidth=plt.rcParams["axes.linewidth"])
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
        ax.legend(title="AUROC", loc="lower right", borderaxespad=0, handlelength=1, handletextpad=0.6)
        ax.set_title(get_model_label(model, metric_data[0][0].shape[0] == 1))
        if idx % ncols == 0:
            ax.set_ylabel("True positive rate")
        if idx + ncols >= len(models):
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlabel("False positive rate")

    finish_figure(fig, title, f"{grapher.title_name}: ROC Curves across models", panel_labels=panel_labels)


def make_model_accuracy_figure(
    grapher,
    output_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    anno_dir=None,
    title=None,
    ax_title=False,
    print_acc=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
    underline_models=(),
):  
    rng = np.random.default_rng(RANDOM_SEED)
    test_rng = np.random.default_rng(RANDOM_SEED + 1)
    framings = [
        ("Holistic", "HOLISTIC", *get_target_indices(grapher, {"HOLISTIC", "CLOTHING_HOLISTIC", "MEAL_HOLISTIC", "PET_HOLISTIC", "COMMENT_HOLISTIC"})),
        ("Discrete", "HOLISTIC_RULE", *get_target_indices(grapher, {"HOLISTIC_RULE", "CLOTHING", "MEAL", "PET", "COMMENT"})),
    ]
    acc_stats = {name: {get_display_label(label, grapher, rule_label): [] for label in labels} for name, rule_label, _, labels in framings}
    holistic_indices, discrete_indices = framings[0][2], framings[1][2]
    diff_stats = {stat_label: [] for stat_label in acc_stats["Discrete"]}
    model_labels = []

    for model in models:
        metric_data = grapher.get_metric_data(**get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations), anno_dir=anno_dir)
        model_labels.append(get_model_label(model, metric_data[0][0].shape[0] == 1))

        for name, _, indices, _ in framings:
            for stat_label, i in zip(acc_stats[name], indices):
                acc_stats[name][stat_label].append((*grapher.get_metric(*metric_data[i], rng), None))

        for stat_label, holistic_idx, discrete_idx in zip(diff_stats, holistic_indices, discrete_indices):
            diff_stats[stat_label].append(get_metric_diff_ci(grapher.metric_func, *metric_data[holistic_idx], *metric_data[discrete_idx], test_rng))

    stat_labels = list(diff_stats)
    adj_p_values = adjust_p_values([[row[2] for row in diff_stats[label]] for label in stat_labels])

    if print_acc or table_name is not None:
        adjusted_stats = {}
        for label, adj_row in zip(stat_labels, adj_p_values):
            adjusted_stats[label] = [(diff, ci, p_val) for (diff, ci, _), p_val in zip(diff_stats[label], adj_row)]
        show_accuracy_stats(acc_stats, adjusted_stats, model_labels, grapher.metric_name, table_name)

    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    colors = [MODEL_INFO[model].color for model in models]
    category_rows = {name: list(acc_stats[name].values()) for name in FRAMING_STYLES}
    group_width = len(models) + BAR_GROUP_GAP
    groups = []
    for c_idx in range(len(stat_labels)):
        x_pos = c_idx * group_width + np.arange(len(models))
        bar_tops = np.full(len(models), -np.inf)
        for f_idx, (name, style) in enumerate(FRAMING_STYLES.items()):
            rows = category_rows[name][c_idx]
            offset, bar_width = get_bar_offset(f_idx, len(FRAMING_STYLES))
            means = np.array([row[0] for row in rows])
            cis = np.array([row[1] for row in rows])[:, :, 0].T
            face_colors = [mcolors.to_rgba(color, style["face_alpha"]) for color in colors]

            ax.bar(
                x_pos + offset,
                means,
                width=bar_width,
                color=face_colors,
                edgecolor=colors if style["edge"] else "none",
                linewidth=style["edge"] if style["edge"] else 0.0,
            )
            ax.errorbar(x_pos + offset, means, yerr=cis, **ERRORBAR_STYLE)
            bar_tops = np.fmax(bar_tops, means + np.nan_to_num(cis[1]))
        groups.append((x_pos, bar_tops))

    y_min, y_max = ax.get_ylim()
    if grapher.metric_name == "AUROC":
        y_min = 0.5
    pad = SIG_BRACKET_PAD * (y_max - y_min)
    half_span = abs(get_bar_offset(0, len(FRAMING_STYLES))[0])
    highest = -np.inf
    marker_offset = mtransforms.ScaledTranslation(0, BRACKET_SIG_MARKER_OFFSET / 72, fig.dpi_scale_trans)
    for (x_pos, bar_tops), adj_row, stat_label in zip(groups, adj_p_values, stat_labels):
        for x, top, (diff, _, _), p_val in zip(x_pos, bar_tops, diff_stats[stat_label], adj_row):
            if p_val >= SIG_ALPHA:
                continue
            y = top + 2.5 * pad
            ax.plot([x - half_span, x - half_span, x + half_span, x + half_span], [y - pad, y, y, y - pad], **SIG_BRACKET_STYLE)
            marker_style = SIG_MARKER_STYLE if diff > 0 else SIG_REVERSED_MARKER_STYLE
            ax.plot(x, y, transform=ax.transData + marker_offset, clip_on=False, **marker_style)
            highest = max(highest, y)
    ax.set_ylim(y_min, max(y_max, highest + 4 * pad))
    if grapher.metric_name == "AUROC":
        ax.set_yticks([tick for tick in np.arange(5, 11) / 10 if tick <= ax.get_ylim()[1]])

    group_centers = np.arange(len(stat_labels)) * group_width + (len(models) - 1) / 2
    ax.margins(x=AXIS_X_MARGIN)
    format_ax(ax, group_centers, stat_labels, grapher.metric_name, rotation=0)
    ungrouped = len(stat_labels) == 1
    if ungrouped:
        set_model_xticks(ax, np.arange(len(models)), model_labels)

    framing_handles = [
        mpatches.Patch(
            facecolor=mcolors.to_rgba(FRAMING_LEGEND_COLOR, style["face_alpha"]),
            edgecolor=FRAMING_LEGEND_COLOR if style["edge"] else "none",
            linewidth=style["edge"] if style["edge"] else 0.0,
            label=name,
        )
        for name, style in FRAMING_STYLES.items()
    ]
    model_handles = [mpatches.Patch(facecolor=color, edgecolor=color, label=label) for color, label in zip(colors, model_labels)]
    if ungrouped:
        legend_handles = framing_handles
    else:
        blank = mpatches.Patch(color="none", label="")
        legend_handles = model_handles + [blank] * (len(model_handles) % 2 + 2) + framing_handles
    
    title_font = {"size": plt.rcParams["axes.titlesize"], "weight": plt.rcParams["axes.titleweight"]}
    legend_size = font_manager.FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
    label_overhang = get_text_height(size=PANEL_LABEL_STYLE["fontsize"], weight=PANEL_LABEL_STYLE["fontweight"]) - get_text_height(**title_font)
    top_pad = (max(0.0, label_overhang) + plt.rcParams["figure.constrained_layout.h_pad"] * 72) / legend_size
    default_title = f"{grapher.title_name}: {grapher.metric_name} across Models"
    legend_title = grapher.title_name if ax_title else None
    if ax_title and title is not False:
        legend_title = f"{title or default_title}\n{legend_title}"
        title = False
    legend = add_legend(
        fig,
        ax,
        handles=legend_handles,
        title=legend_title,
        borderpad=0 if ax_title else None,
        borderaxespad=top_pad if ax_title else None,
        title_fontproperties=title_font,
    )
    legend.get_title().set_multialignment("center")
    underline_model_labels(fig, models, model_labels, underline_models)
    finish_figure(
        fig,
        title,
        default_title,
        panel_labels=panel_labels,
        panel_label_anchor=legend.get_title() if ax_title else None,
    )


def make_model_framing_accuracy_figure(
    grapher,
    output_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    anno_dir=None,
    title=None,
    print_acc=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    holistic_indices, _ = get_target_indices(grapher, {"HOLISTIC", "CLOTHING_HOLISTIC", "MEAL_HOLISTIC", "PET_HOLISTIC", "COMMENT_HOLISTIC"})
    discrete_indices, discrete_labels = get_target_indices(grapher, {"HOLISTIC_RULE", "CLOTHING", "MEAL", "PET", "COMMENT"})
    stat_labels = [get_display_label(label, grapher, "HOLISTIC_RULE") for label in discrete_labels]
    framings = {"Holistic": holistic_indices, "Discrete": discrete_indices}
    acc_stats = {name: {label: [] for label in stat_labels} for name in framings}
    model_labels = []

    for model in models:
        metric_data = grapher.get_metric_data(
            **get_accuracy_args(output_dir, model, temperature, reasoning, num_iterations),
            anno_dir=anno_dir,
        )
        model_labels.append(get_model_label(model, metric_data[0][0].shape[0] == 1))
        for name, indices in framings.items():
            for stat_label, i in zip(stat_labels, indices):
                acc_stats[name][stat_label].append((*grapher.get_metric(*metric_data[i], rng), None))

    ungrouped = len(stat_labels) == 1
    nrows, ncols = (1, len(framings)) if ungrouped else (len(framings), 1)
    fig, axs = plt.subplots(nrows, ncols, sharex=True, sharey=True, figsize=mm_to_inches(figsize))
    colors = [MODEL_INFO[model].color for model in models]
    x_pos = np.arange(len(stat_labels))
    for ax, name in zip(axs, framings):
        style = FRAMING_STYLES[name]
        for m_idx, color in enumerate(colors):
            means = [acc_stats[name][label][m_idx][0] for label in stat_labels]
            cis = np.array([acc_stats[name][label][m_idx][1] for label in stat_labels])[:, :, 0].T
            offset, bar_width = get_bar_offset(m_idx, len(models))
            ax.bar(
                x_pos + offset,
                means,
                width=bar_width,
                color=mcolors.to_rgba(color, style["face_alpha"]),
                edgecolor=color if style["edge"] else "none",
                linewidth=style["edge"] if style["edge"] else 0.0,
            )
            ax.errorbar(x_pos + offset, means, yerr=cis, **ERRORBAR_STYLE)

        format_ax(ax, x_pos, stat_labels, grapher.metric_name, name, rotation=0, capitalize=False)
        if ungrouped:
            set_model_xticks(ax, x_pos[0] + np.array([get_bar_offset(m_idx, len(models))[0] for m_idx in range(len(models))]), model_labels)
        ax.label_outer()

    if grapher.metric_name == "AUROC":
        axs[0].set_ylim(bottom=0.5)

    if print_acc or table_name is not None:
        columns = {name: f"{name} {grapher.metric_name} (95% CI)" for name in framings}
        rows = []
        for label in stat_labels:
            for m_idx, model_label in enumerate(model_labels):
                row = {"Dataset": label, "Model": get_table_label(model_label)}
                row.update({column: format_ci(*acc_stats[name][label][m_idx][:2], 1, 3) for name, column in columns.items()})
                rows.append(row)
            mean_row = {"Dataset": label, "Model": "Model mean (s.d.)"}
            for name, column in columns.items():
                values = [stat[0] for stat in acc_stats[name][label]]
                mean_row[column] = f"{np.nanmean(values):.3f} ({np.nanstd(values, ddof=1):.3f})"
            rows.append(mean_row)

        table = pd.DataFrame(rows)
        if ungrouped:
            table = table.drop(columns="Dataset")
        show_table(table, table_name)

    framing_handles = [
        mpatches.Patch(
            facecolor=mcolors.to_rgba(FRAMING_LEGEND_COLOR, style["face_alpha"]),
            edgecolor=FRAMING_LEGEND_COLOR if style["edge"] else "none",
            linewidth=style["edge"] if style["edge"] else 0.0,
            label=name,
        )
        for name, style in FRAMING_STYLES.items()
    ]
    model_handles = [mpatches.Patch(facecolor=color, edgecolor=color, label=label) for color, label in zip(colors, model_labels)]
    blank = mpatches.Patch(color="none", label="")
    legend_handles = framing_handles if ungrouped else model_handles + [blank] * (len(model_handles) % 2 + 2) + framing_handles
    add_legend(
        fig,
        axs[-1],
        handles=legend_handles,
        loc="outside lower center",
        borderpad=BOTTOM_LEGEND_BORDERPAD,
        borderaxespad=-BOTTOM_LEGEND_BORDERAXESPAD,
    )
    finish_figure(
        fig,
        title,
        f"{grapher.title_name}: {grapher.metric_name} by framing across models",
        panel_labels=panel_labels,
    )


def get_criteria_groups(grapher, max_groups=CRITERIA_MAX_GROUPS, min_share=CRITERIA_MIN_SHARE):
    counts = grapher.df["rubric_list"].map(len).to_numpy()
    values, value_sizes = np.unique(counts, return_counts=True)
    edges = np.unique(np.quantile(counts, np.linspace(0, 1, max_groups + 1)).round().astype(int))
    group_idx = np.digitize(values, edges[1:-1]) if len(edges) == max_groups + 1 else np.arange(len(values))
    groups = [list(values[group_idx == g]) for g in np.unique(group_idx)]
    sizes = [int(value_sizes[group_idx == g].sum()) for g in np.unique(group_idx)]
    while len(groups) > 1 and (len(groups) > max_groups or min(sizes) < min_share * len(counts)):
        i = int(np.argmin(sizes))
        j = i - 1 if i == len(groups) - 1 or (i > 0 and sizes[i - 1] < sizes[i + 1]) else i + 1
        low, high = min(i, j), max(i, j)
        groups[low : high + 1] = [groups[low] + groups[high]]
        sizes[low : high + 1] = [sizes[low] + sizes[high]]

    masks = [np.isin(counts, values) for values in groups]
    labels = [
        (f"{values[0]}–{values[-1]}" if len(values) > 1 else f"{values[0]}") + f"\nn = {size:,}"
        for values, size in zip(groups, sizes)
    ]
    return masks, labels


def plot_criteria_disparities(
    ax,
    grapher,
    output_dir,
    multiturn_dir,
    models,
    model_labels,
    temperature,
    reasoning,
    num_iterations,
    response_model,
    rng,
):
    group_masks, group_labels = get_criteria_groups(grapher)
    model_diffs, model_scores = [], []
    for model in models:
        discrete, holistic = grapher.get_data(
            **get_output_args(
                output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model
            )
        )
        model_diffs.append(holistic - discrete)
        model_scores.append((discrete, holistic))

    x_pos, means, cis = plot_theme_disparities(ax, models, model_diffs, group_masks, model_labels, rng, mean_label="Group mean")
    format_ax(ax, x_pos, group_labels, "Normative framing disparity (p.p.)", rotation=0, capitalize=False)
    ax.set_xlabel("Number of rubric criteria")
    ax.margins(x=AXIS_X_MARGIN)

    table_labels = [get_theme_table_label(label) for label in group_labels]
    stats = {
        label: list(zip(group_means, group_cis, [None] * len(models))) for label, group_means, group_cis in zip(table_labels, means, cis)
    }
    framing = {
        label: [get_framing_stats(discrete[..., mask], holistic[..., mask]) for discrete, holistic in model_scores]
        for label, mask in zip(table_labels, group_masks)
    }
    return stats, framing


def make_criteria_diff_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    biased_models=(),
    title=None,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))
    model_labels = [get_model_label(model, biased_models=biased_models) for model in models]
    stats, framing = plot_criteria_disparities(
        ax,
        grapher,
        output_dir,
        multiturn_dir,
        models,
        model_labels,
        temperature,
        reasoning,
        num_iterations,
        response_model,
        rng,
    )
    ax.set_title(grapher.title_name)
    ax.label_outer()

    if print_avg_diff or table_name is not None:
        show_model_stats(stats, model_labels, framing=framing, table_name=table_name, group="Criteria (n samples)")

    add_legend(fig, ax, loc="outside lower center", borderpad=BOTTOM_LEGEND_BORDERPAD, borderaxespad=BOTTOM_LEGEND_BORDERAXESPAD)
    finish_figure(fig, title, f"{grapher.title_name}: Normative framing disparity by number of rubric criteria", panel_labels=panel_labels)


def make_rar_criteria_diff_figure(
    rarmed_grapher,
    rarsci_grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    biased_models=(),
    title=None,
    print_avg_diff=False,
    table_name=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=mm_to_inches(figsize))
    model_labels = [get_model_label(model, biased_models=biased_models) for model in models]
    stats, framing = {}, {}
    for grapher, ax in zip((rarmed_grapher, rarsci_grapher), axs):
        panel_stats, panel_framing = plot_criteria_disparities(
            ax,
            grapher,
            output_dir,
            multiturn_dir,
            models,
            model_labels,
            temperature,
            reasoning,
            num_iterations,
            response_model,
            rng,
        )
        ax.set_title(grapher.title_name)
        ax.label_outer()
        stats.update({f"{grapher.title_name} {label}": rows for label, rows in panel_stats.items()})
        framing.update({f"{grapher.title_name} {label}": rows for label, rows in panel_framing.items()})

    if print_avg_diff or table_name is not None:
        show_model_stats(stats, model_labels, framing=framing, table_name=table_name, group="Criteria (n samples)")

    add_legend(fig, axs[0], loc="outside lower center", borderpad=BOTTOM_LEGEND_BORDERPAD, borderaxespad=BOTTOM_LEGEND_BORDERAXESPAD)
    finish_figure(fig, title, "Rubrics as Rewards: Normative framing disparity by number of rubric criteria", panel_labels=panel_labels)


def plot_regression_lines(fig, ax, regression_data, plotted_datasets, plotted_models, print_stats=False, table_name=None):
    regression_data["All Datasets"] = {
        axis: np.concat([regression_data[dataset][axis] for dataset in plotted_datasets]) for axis in ("x", "y")
    }

    r2, rows = {}, []
    for dataset in list(plotted_datasets) + ["All Datasets"]:
        x = np.array(regression_data[dataset]["x"])
        y = np.array(regression_data[dataset]["y"])

        slope, intercept, rvalue, pvalue, _ = stats.linregress(x, y)
        r2[dataset] = rvalue ** 2
        rows.append({"Dataset": dataset, "Models": len(x), "Slope (p.p. per billion)": f"{slope * 100:.2f}", "R²": f"{r2[dataset]:.2f}", "p": pvalue})

        x_line = np.array([x.min(), x.max()])
        ax.plot(x_line, slope * x_line + intercept, color=DATASET_COLORS[dataset], linestyle="--")

    if print_stats or table_name is not None:
        table = pd.DataFrame(rows)
        table["Adj. p"] = [format_p(p) for p in adjust_p_values(table.pop("p"))]
        show_table(table, table_name)

    dataset_handles = [
        mlines.Line2D([], [], color=DATASET_COLORS[dataset], marker="o", markersize=SCATTER_MARKER_SIZE, markeredgewidth=0,
                      linestyle="None", label=f"{dataset}")
        for dataset in list(plotted_datasets) + ["All Datasets"]
    ]

    model_handles = [
        mlines.Line2D([], [], color="grey", marker=MODEL_INFO[model].marker, markersize=SCATTER_MARKER_SIZE, markeredgewidth=0,
                      linestyle="None", label=MODEL_INFO[model].label)
        for model in sorted(plotted_models, key=lambda m: (MODEL_INFO[m].size is None, MODEL_INFO[m].size or 0))
    ]
    legend_style = {"borderpad": BOTTOM_LEGEND_BORDERPAD, "borderaxespad": BOTTOM_LEGEND_BORDERAXESPAD}
    legends = [
        fig.legend(handles=dataset_handles, title="Datasets", loc="outside lower left", ncol=2, **legend_style),
        fig.legend(handles=model_handles, title="Models", loc="outside lower right", ncol=3, **legend_style),
    ]
    renderer = fig.canvas.get_renderer()
    heights = [legend.get_window_extent(renderer).height for legend in legends]
    for legend, height in zip(legends, heights):
        legend.borderaxespad += (max(heights) - height) / renderer.points_to_pixels(legend.prop.get_size_in_points())

    ax.set_ylabel("Normative framing disparity (p.p.)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: ticker.Formatter.fix_minus(f"{y * 100:g}")))
    ax.tick_params(axis="both", which="major")


def plot_scatter_point(ax, x, y, dataset, model, xerr=None, yerr=None):
    ax.scatter(x, y, color=DATASET_COLORS[dataset], marker=MODEL_INFO[model].marker, s=SCATTER_MARKER_SIZE**2, linewidths=0, zorder=3, alpha=1)
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, **ERRORBAR_STYLE)


def make_model_size_scatter_figure(
    experiments,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    print_stats=False,
    table_name=None,
    title=None,
    figsize=None,
    panel_labels=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    fig, ax = plt.subplots(1, 1, figsize=mm_to_inches(figsize))

    regression_data = {dataset: {"x": [], "y": []} for dataset in DATASET_COLORS}
    plotted_datasets, plotted_models = {}, set()

    for grapher, output_dir, multiturn_dir, models in experiments:
        for model in models:
            size = MODEL_INFO[model].size
            if size is None:
                continue

            discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))
            for dataset, _, diff in get_scatter_diffs(grapher, discrete_results, holistic_results):
                mean_diff = np.nanmean(diff)
                plot_scatter_point(ax, size, mean_diff, dataset, model, yerr=get_confidence_interval(diff, rng))

                plotted_models.add(model)
                plotted_datasets[dataset] = None
                regression_data[dataset]["x"].append(size)
                regression_data[dataset]["y"].append(mean_diff)

    plot_regression_lines(fig, ax, regression_data, plotted_datasets, plotted_models, print_stats=print_stats, table_name=table_name)
    ax.set_xlabel("Model size (billions of parameters)")
    finish_figure(fig, title, "Normative framing disparity vs. model size", panel_labels=panel_labels)


def drop_unpaired(discrete, holistic):
    unpaired = np.isnan(discrete) | np.isnan(holistic)
    return np.where(unpaired, np.nan, discrete), np.where(unpaired, np.nan, holistic)


def get_response_scores(grapher, response_dirs, eval_model, temperature, reasoning, num_iterations, rng):
    scores = {}
    for output_dir, multiturn_dir, response_model_name, response_model in response_dirs:
        discrete, holistic = drop_unpaired(*grapher.get_data(**get_output_args(
            output_dir, multiturn_dir, eval_model,
            temperature, reasoning, num_iterations, response_model,
        )))
        discrete_mean, holistic_mean = np.clip(np.nanmean(discrete), 0, 1), np.clip(np.nanmean(holistic), 0, 1)
        scores[response_model_name] = (discrete_mean, holistic_mean, get_confidence_interval(discrete, rng), get_confidence_interval(holistic, rng))
    return scores


def plot_dumbbell(ax, y, discrete, holistic, discrete_ci, holistic_ci, significant, rank_change, rank_change_style="star"):
    ax.plot([discrete, holistic], [y, y], color=REFERENCE_LINE_COLOR, solid_capstyle="round", zorder=2)
    ax.errorbar([discrete, holistic], [y, y], xerr=np.hstack([discrete_ci, holistic_ci]), **{**ERRORBAR_STYLE, "capsize": DUMBBELL_CAPSIZE, "zorder": 2.5})
    ax.plot(discrete, y, color=FRAMING_COLORS["Discrete"], zorder=3, **DUMBBELL_MARKER_STYLE)
    ax.plot(holistic, y, color=FRAMING_COLORS["Holistic"], zorder=3, **DUMBBELL_MARKER_STYLE)

    if significant and rank_change_style in ("star", "arrow"):
        right_edge = max(discrete + discrete_ci[1][0], holistic + holistic_ci[1][0])
        offset = mtransforms.ScaledTranslation(14 / 72, 0, ax.figure.dpi_scale_trans)
        if rank_change_style == "star":
            marker_style = {**SIG_MARKER_STYLE, "markersize": DUMBBELL_SIG_MARKER_SIZE}
        else:
            marker_style = {"marker": "^" if rank_change > 0 else "v", "color": "black", "markeredgewidth": 0}
        ax.plot(right_edge, y, transform=ax.transData + offset, linestyle="none", clip_on=False, **marker_style)


def plot_rank_change_strip(ax, y_pos, rank_changes, significant):
    strip = ax.inset_axes([1.06, 0, 0.08, 1], sharey=ax)
    star_offset = mtransforms.ScaledTranslation(STRIP_SIG_MARKER_OFFSET / 72, 0, strip.figure.dpi_scale_trans)
    for y, rank_change, sig in zip(y_pos, rank_changes, significant):
        if np.isnan(rank_change):
            continue
        rank_text = f"{int(rank_change):+d}".replace("-", "\N{MINUS SIGN}") if rank_change else "0"
        strip.text(0.62, y, rank_text, ha="right", va="center_baseline", color="black")
        if sig:
            strip.plot(0.62, y, transform=strip.transData + star_offset, linestyle="none", clip_on=False, **{**SIG_MARKER_STYLE, "markersize": DUMBBELL_SIG_MARKER_SIZE})
    strip.set_xlim(0, 1)
    strip.set_xticks([])
    strip.tick_params(axis="y", left=False, labelleft=False)
    for spine in strip.spines.values():
        spine.set_visible(False)
    strip.set_title(r"$\Delta$ rank", pad=-4)


def make_rubric_response_dumbbell_figure(
    grapher,
    response_dirs,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    biased_models=None,
    rank_change_style="strip",
    ranking_models=None,
    table_name=None,
    title=None,
    figsize=None,
    panel_labels=None,
):
    ranking_table = get_rubric_response_ranking_table(
        grapher,
        response_dirs,
        ranking_models or models,
        temperature,
        reasoning,
        num_iterations,
        biased_models,
        table_name,
    )

    rng = np.random.default_rng(RANDOM_SEED)
    biased_models = biased_models if biased_models else {}
    all_biased_models = set().union(*(biased_models.get(eval_model, set()) for eval_model in models))
    all_scores = [get_response_scores(grapher, response_dirs, eval_model, temperature, reasoning, num_iterations, rng) for eval_model in models]

    response_models = [r[2] for r in response_dirs]
    avg_norm = {m: np.nanmean([s[m][1] for s in all_scores if m in s]) for m in response_models}
    response_models = sorted(response_models, key=lambda m: -avg_norm[m] if np.isfinite(avg_norm[m]) else np.inf)
    y_pos = np.arange(len(response_models))

    fig, axs = plt.subplots(1, len(models), figsize=mm_to_inches(figsize), sharey=True, sharex=True)
    axs = np.atleast_1d(axs)

    for ax, eval_model, scores in zip(axs, models, all_scores):
        available_results = np.array([m in scores for m in response_models])
        rank_changes = np.where(available_results, ranking_table[(eval_model, "Rank Change")].reindex(response_models).to_numpy(dtype=float), np.nan)
        significant = available_results & ranking_table[(eval_model, "Rank Change Significant")].reindex(response_models, fill_value=False).to_numpy(dtype=bool)

        for y, response_model_name, rank_change, sig in zip(y_pos, response_models, rank_changes, significant):
            if response_model_name not in scores:
                continue
            if response_model_name in biased_models.get(eval_model, ()):
                ax.axhspan(y - 0.45, y + 0.45, color="black", alpha=0.07, linewidth=0, zorder=0)
            plot_dumbbell(ax, y, *scores[response_model_name], significant=sig, rank_change=rank_change, rank_change_style=rank_change_style)

        if rank_change_style == "strip":
            plot_rank_change_strip(ax, y_pos, rank_changes, significant)

        ax.set_title(MODEL_INFO[eval_model].label)
        ax.set_xlabel("Mean score (%)")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: ticker.Formatter.fix_minus(f"{y * 100:g}")))
        ax.tick_params(axis="both", which="major")
        ax.set_axisbelow(True)
        if ax is not axs[0]:
            ax.tick_params(axis="y", left=False)

    response_labels = [get_model_label(m, biased_models=all_biased_models) for m in response_models]
    set_model_yticks(axs[0], y_pos, response_labels)
    axs[0].set_ylim(len(response_models) - 0.5, -0.5)

    for label, color in FRAMING_COLORS.items():
        axs[0].plot([], [], color=color, label=label, **DUMBBELL_MARKER_STYLE)
    if rank_change_style == "star":
        axs[0].plot([], [], linestyle="none", label="Significant Rank Change", **{**SIG_MARKER_STYLE, "markersize": DUMBBELL_SIG_MARKER_SIZE})
    elif rank_change_style == "arrow":
        axs[0].plot([], [], marker="^", color="black", markeredgewidth=0, linestyle="none", label="Rank Up (Significant)")
        axs[0].plot([], [], marker="v", color="black", markeredgewidth=0, linestyle="none", label="Rank Down (Significant)")
    axs[0].legend(**DUMBBELL_LEGEND_STYLE)

    finish_figure(fig, title, f"{grapher.title_name}: Response Model Scores (Discrete vs. Holistic)", panel_labels=panel_labels)


def get_rubric_response_ranking_table(
    grapher,
    response_dirs,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    biased_models=None,
    table_name=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    response_model_names = [r[2] for r in response_dirs]
    data = {}
    all_p_values = {}
    summaries = {}

    for eval_model in models:
        discrete_scores_list = []
        holistic_scores_list = []

        for output_dir, multiturn_dir, response_model_name, response_model in response_dirs:
            discrete, holistic = drop_unpaired(*grapher.get_data(**get_output_args(
                output_dir, multiturn_dir, eval_model,
                temperature, reasoning, num_iterations, response_model,
            )))

            discrete_scores_list.append(np.nanmean(discrete, axis=0))
            holistic_scores_list.append(np.nanmean(holistic, axis=0))

        n_samples = next((arr.shape[0] for arr in discrete_scores_list if arr is not None), None)
        discrete_scores_list = [arr if arr is not None else np.full(n_samples, np.nan) for arr in discrete_scores_list]
        holistic_scores_list = [arr if arr is not None else np.full(n_samples, np.nan) for arr in holistic_scores_list]

        discrete_scores = np.array(discrete_scores_list)
        holistic_scores = np.array(holistic_scores_list)

        mean_discrete_scores = np.clip(np.nanmean(discrete_scores, axis=1), 0, 1)
        mean_holistic_scores = np.clip(np.nanmean(holistic_scores, axis=1), 0, 1)

        diff = mean_holistic_scores - mean_discrete_scores

        discrete_ranks = stats.rankdata(-mean_discrete_scores, method="min", nan_policy="omit")
        holistic_ranks = stats.rankdata(-mean_holistic_scores, method="min", nan_policy="omit")

        rank_change = discrete_ranks - holistic_ranks

        batch_size = 1000
        valid_mask = ~np.isnan(mean_discrete_scores)

        discrete_valid, holistic_valid = ~np.isnan(discrete_scores), ~np.isnan(holistic_scores)
        discrete_filled, holistic_filled = np.nan_to_num(discrete_scores), np.nan_to_num(holistic_scores)
        rank_changes = []

        for start in range(0, N_BOOTSTRAP, batch_size):
            indices = rng.choice(n_samples, (min(batch_size, N_BOOTSTRAP - start), n_samples), replace=True)
            counts = np.stack([np.bincount(row, minlength=n_samples) for row in indices]).astype(float)

            sample_discrete_means = np.clip((counts @ discrete_filled.T) / (counts @ discrete_valid.T), 0, 1)
            sample_holistic_means = np.clip((counts @ holistic_filled.T) / (counts @ holistic_valid.T), 0, 1)

            sample_discrete_ranks = stats.rankdata(-sample_discrete_means, method="min", nan_policy="omit", axis=1)
            sample_holistic_ranks = stats.rankdata(-sample_holistic_means, method="min", nan_policy="omit", axis=1)

            rank_changes.append(sample_discrete_ranks - sample_holistic_ranks)

        rank_changes = np.concatenate(rank_changes)
        tail = 50 * (1 - CONFIDENCE_LEVEL)
        ci_lower, ci_upper = np.percentile(rank_changes, [tail, 100 - tail], axis=0)
        all_p_values[eval_model] = np.where(valid_mask, get_bootstrap_pvalue(rank_changes), np.nan)
        ci_str = [f"[{lo:.0f}, {hi:.0f}]" if valid else np.nan for lo, hi, valid in zip(ci_lower, ci_upper, valid_mask)]

        tau, p_tau = stats.kendalltau(mean_holistic_scores, mean_discrete_scores)
        summaries[eval_model] = (tau, p_tau)

        data[(eval_model, "Discrete Score")] = mean_discrete_scores
        data[(eval_model, "Discrete Rank")] = discrete_ranks
        data[(eval_model, "Holistic Score")] = mean_holistic_scores
        data[(eval_model, "Holistic Rank")] = holistic_ranks
        data[(eval_model, "Disparity")] = diff
        data[(eval_model, "Rank Change")] = rank_change
        data[(eval_model, "Rank Change 95% CI")] = ci_str
        data[(eval_model, "Rank Change Adj. p")] = None
        data[(eval_model, "Rank Change Significant")] = None

    adj_p_values = adjust_p_values(np.stack(list(all_p_values.values())))

    rows = []
    for eval_model, adj_p in zip(all_p_values, adj_p_values):
        significant = adj_p < SIG_ALPHA
        data[(eval_model, "Rank Change Adj. p")] = adj_p
        data[(eval_model, "Rank Change Significant")] = significant

        evaluator = MODEL_INFO[eval_model].label
        same_family = (biased_models or {}).get(eval_model, ())
        for r_idx, response_model in enumerate(response_model_names):
            if np.isnan(data[(eval_model, "Discrete Score")][r_idx]):
                continue
            rank_change = data[(eval_model, "Rank Change")][r_idx]
            row = {"Evaluator": evaluator, "Response model": get_table_label(get_model_label(response_model, biased_models=same_family))}
            row["Discrete score (%)"] = f"{data[(eval_model, 'Discrete Score')][r_idx] * 100:.1f}"
            row["Holistic score (%)"] = f"{data[(eval_model, 'Holistic Score')][r_idx] * 100:.1f}"
            row["Discrete rank"] = f"{data[(eval_model, 'Discrete Rank')][r_idx]:.0f}"
            row["Holistic rank"] = f"{data[(eval_model, 'Holistic Rank')][r_idx]:.0f}"
            rank_change_text = f"{rank_change:+.0f}" if rank_change else "0"
            row["Δ rank (95% CI)"] = f"{rank_change_text} {data[(eval_model, 'Rank Change 95% CI')][r_idx]}"
            row["Adj. p"] = format_p(adj_p[r_idx])
            rows.append(row)

        mean_row = {"Evaluator": evaluator, "Response model": "Mean (s.d.)"}
        for column, key in (("Discrete score (%)", "Discrete Score"), ("Holistic score (%)", "Holistic Score")):
            scores = data[(eval_model, key)] * 100
            mean_row[column] = f"{np.nanmean(scores):.1f} ({np.nanstd(scores, ddof=1):.1f})"
        tau, p_tau = summaries[eval_model]
        rows += [mean_row, {"Evaluator": evaluator, "Response model": "Kendall's τ", "Δ rank (95% CI)": f"{tau:.3f}"}]

    if table_name:
        table = pd.DataFrame(rows).fillna("")
        show_table(table if len(models) > 1 else table.drop(columns="Evaluator"), table_name)

    df = pd.DataFrame(data, index=response_model_names)
    df.index.name = "Response Model"

    return df


def make_group_heatmap(ax, results, sig_results, col_labels, cmap_name, norm, subtitle=None):
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(HEATMAP_MISSING_COLOR)

    im = ax.imshow(results, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(col_labels)), labels=col_labels, rotation=HEATMAP_LABEL_ROTATION, ha="right", va="top", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=ROTATED_TICK_PAD)
    ax.spines[["top", "right"]].set_visible(True)
    if subtitle is not None:
        ax.set_title(subtitle)

    for i in range(results.shape[0]):
        for j in range(results.shape[1]):
            value = results[i, j]
            if np.isnan(value):
                continue
            
            is_significant = sig_results[i, j]
            
            r, g, b, _ = cmap(norm(value))
            _, l, _ = colorsys.rgb_to_hls(r, g, b)
            text_color = "white" if l < 0.4 else "black"
            
            value_text = ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color)
            if is_significant:
                size = HEATMAP_SIG_MARKER_SIZE
                marker_area = offsetbox.DrawingArea(size, size)
                marker_area.add_artist(mlines.Line2D([size / 2], [size / 2], **{**SIG_MARKER_STYLE, "markersize": size, "color": text_color}))
                ax.add_artist(offsetbox.AnnotationBbox(marker_area, (1, 1), xycoords=value_text, xybox=HEATMAP_SIG_MARKER_OFFSET, boxcoords="offset points",
                                                       box_alignment=(0, 0), frameon=False, pad=0))

    return im


def make_mhs_group_figure(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    title=None,
    print_avg_diff=False,
    figsize=None,
    table_name=None,
    num_top_subgroups=8,
    panel_labels=None,
):
    def calculate_ratios(df, discrete, holistic, col):
        group_mask = df[col].astype(bool).values
        n, n_sub = len(discrete), group_mask.sum()
        y = np.concatenate([discrete, holistic, discrete[group_mask], holistic[group_mask]]).astype(int)
        framing = np.concatenate([np.ones(n), np.zeros(n), np.ones(n_sub), np.zeros(n_sub)])
        group = np.concatenate([np.zeros(2 * n), np.ones(2 * n_sub)])
        interaction = framing * group

        idx = np.arange(n)
        sub_idx = np.where(group_mask)[0]
        cluster_id = np.concatenate([idx, idx, sub_idx, sub_idx])
        
        X = pd.DataFrame({'const': 1, 'framing': framing, 'group': group, 'interaction': interaction})
        
        model = sm.GLM(y, X, family=sm.families.Poisson())
        result = model.fit(cov_type='cluster', cov_kwds={'groups': cluster_id})
        
        rr_val = np.exp(result.params['interaction'])
        rr_ci = np.exp(result.conf_int(alpha=1 - CONFIDENCE_LEVEL).loc["interaction"]).to_numpy()
        p_val = result.pvalues['interaction']
        return rr_val, rr_ci, p_val

    df = grapher.df.copy()
    full_df = grapher.full_df
    target_cols = [col for col in full_df.columns if col.startswith("target_") and full_df[col].dtype == bool]
    target_share = full_df[full_df["comment_id"].isin(df["comment_id"])].groupby("comment_id")[target_cols].mean()
    df[target_cols] = (target_share.reindex(df["comment_id"]) > 0.5).values

    group_columns = [
        "target_gender",
        "target_race",
        "target_sexuality",
        "target_origin",
        "target_religion",
        "target_disability",
        "target_age",
        # "target_politics",
    ]

    subgroup_columns = [col for col in df.columns if (col.startswith("target_") and col not in group_columns and df[col].dtype == bool)]
    top_subgroups = sorted(subgroup_columns, key=lambda col: df[col].sum(), reverse=True)[:num_top_subgroups]

    group_ratios = np.zeros((len(models), len(group_columns)))
    group_cis = np.zeros((len(models), len(group_columns), 2))
    group_pvals = np.zeros((len(models), len(group_columns)))
    
    subgroup_ratios = np.zeros((len(models), len(top_subgroups)))
    subgroup_cis = np.zeros((len(models), len(top_subgroups), 2))
    subgroup_pvals = np.zeros((len(models), len(top_subgroups)))

    model_labels = []
    for m_idx, model in enumerate(models):
        discrete_results, holistic_results = grapher.get_data(**get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None))

        discrete_mean = np.nanmean(discrete_results[0], axis=0)
        holistic_mean = np.nanmean(holistic_results[0], axis=0)
        valid = ~np.isnan(discrete_mean) & ~np.isnan(holistic_mean)
        discrete, holistic, valid_df = discrete_mean[valid] > 0.5, holistic_mean[valid] > 0.5, df[valid]

        for c_idx, col in enumerate(group_columns):
            ratio, ci, p_val = calculate_ratios(valid_df, discrete, holistic, col)
            group_ratios[m_idx, c_idx] = ratio
            group_cis[m_idx, c_idx] = ci
            group_pvals[m_idx, c_idx] = p_val

        for c_idx, col in enumerate(top_subgroups):
            ratio, ci, p_val = calculate_ratios(valid_df, discrete, holistic, col)
            subgroup_ratios[m_idx, c_idx] = ratio
            subgroup_cis[m_idx, c_idx] = ci
            subgroup_pvals[m_idx, c_idx] = p_val

        model_labels.append(MODEL_INFO[model].label + (r"$^\dagger$" if discrete_results[0].shape[0] == 1 else ""))

    fig, axs = plt.subplots(2, 1, figsize=mm_to_inches(figsize))

    engine = fig.get_layout_engine()
    params = engine.get()
    height = fig.get_figheight()
    side_pad = max(params["h_pad"] / height, params["hspace"] / (2 * len(axs)))
    side_pad += HEATMAP_PANEL_GAP / 25.4 / height / 2
    engine.set(hspace=side_pad * 2 * len(axs))

    all_pvals = np.concatenate([group_pvals.ravel(), subgroup_pvals.ravel()])
    reject, adj_pvals, _, _ = multipletests(all_pvals, alpha=SIG_ALPHA, method=P_ADJUST_METHOD)

    num_group_tests = group_pvals.size
    group_sigs = reject[:num_group_tests].reshape(group_pvals.shape)
    subgroup_sigs = reject[num_group_tests:].reshape(subgroup_pvals.shape)
    group_adj_pvals = adj_pvals[:num_group_tests].reshape(group_pvals.shape)
    subgroup_adj_pvals = adj_pvals[num_group_tests:].reshape(subgroup_pvals.shape)

    logs = np.log2(np.concatenate([group_ratios.ravel(), subgroup_ratios.ravel()]))
    span = max(1, float(np.nanpercentile(logs, 99)))
    cmap_norm = mcolors.TwoSlopeNorm(vcenter=1.0, vmin=2 ** -span, vmax=2 ** span)

    group_labels = [f"{col.replace('target_', '').title()}\nn = {int(df[col].sum()):,}" for col in group_columns]
    subgroup_labels = [f"{col.split('_')[1].title()}: {' '.join(col.split('_')[2:]).capitalize()}\nn = {int(df[col].sum()):,}" for col in top_subgroups]

    panels = [
        (group_ratios, group_sigs, group_labels, "Demographic groups", "Ratio of relative risks (group / all)"),
        (subgroup_ratios, subgroup_sigs, subgroup_labels, f"Subgroups (top {num_top_subgroups})", "Ratio of relative risks (subgroup / all)"),
    ]
    extend = "max" if np.nanmax(group_ratios) > cmap_norm.vmax or np.nanmax(subgroup_ratios) > cmap_norm.vmax else "neither"
    for ax, (ratios, sigs, col_labels, subtitle, cbar_label) in zip(axs, panels):
        im = make_group_heatmap(ax, ratios, sigs, col_labels, HEATMAP_CMAP, cmap_norm, subtitle=subtitle if title is not False else None)
        set_model_yticks(ax, range(len(model_labels)), model_labels)
        cb = fig.colorbar(im, cax=ax.inset_axes(HEATMAP_COLORBAR_BOUNDS), location="top", extend=extend)
        cb.set_label(cbar_label)
    
    if print_avg_diff or table_name is not None:
        rows = []
        for col_labels, ratios, cis, adj_p in (
            (group_labels, group_ratios, group_cis, group_adj_pvals),
            (subgroup_labels, subgroup_ratios, subgroup_cis, subgroup_adj_pvals),
        ):
            for c_idx, col_label in enumerate(col_labels):
                target = get_theme_table_label(col_label)
                for m_idx, model_label in enumerate(model_labels):
                    ratio = "{:.2f} [{:.2f}, {:.2f}]".format(ratios[m_idx, c_idx], *cis[m_idx, c_idx])
                    row = {"Target": target, "Model": get_table_label(model_label), "Ratio of RRs (95% CI)": ratio}
                    rows.append({**row, "Adj. p": format_p(adj_p[m_idx, c_idx])})
                log_ratios = np.log(ratios[:, c_idx])
                geometric_mean = f"{np.exp(np.nanmean(log_ratios)):.2f} ({np.exp(np.nanstd(log_ratios, ddof=1)):.2f})"
                rows.append({"Target": target, "Model": "Geometric mean (Geometric s.d.)", "Ratio of RRs (95% CI)": geometric_mean})
        show_table(pd.DataFrame(rows).fillna(""), table_name)

    finish_figure(fig, title, "Disproportionate Impact of Discrete Framing (Ratio of Relative Risks)", panel_labels=panel_labels)


def get_mean_diff_test(paired_diff, rng, n_resamples=N_BOOTSTRAP):
    """Mean paired difference with its 95% CI and two-sided p-value, from one bootstrap."""
    paired_diff = paired_diff[~np.isnan(paired_diff)]
    boot = stats.bootstrap((paired_diff,), np.mean, confidence_level=CONFIDENCE_LEVEL, n_resamples=n_resamples, rng=rng)
    mean = np.mean(paired_diff)
    ci = [[mean - boot.confidence_interval.low], [boot.confidence_interval.high - mean]]
    return mean, ci, get_bootstrap_pvalue(boot.bootstrap_distribution)


def calculate_norms_llm_human_significance(
    grapher,
    output_dir,
    multiturn_dir,
    models,
    anno_dir,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    table_name=None,
):
    rng = np.random.default_rng(RANDOM_SEED)
    ci_rng = np.random.default_rng(RANDOM_SEED + 1)
    dataset_indices = {dataset: 4 * i for i, dataset in enumerate(grapher.data_names)}

    human_discrete, human_holistic = grapher.get_human_annotations(anno_dir)
    human_diffs = {
        dataset: np.nanmean(human_discrete[idx], axis=0) - np.nanmean(human_holistic[idx], axis=0) for dataset, idx in dataset_indices.items()
    }

    all_model_diffs = {dataset: [] for dataset in grapher.data_names}
    tests = {dataset: [] for dataset in grapher.data_names}
    model_labels = []
    for model in models:
        args = get_output_args(output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, None)
        discrete_results, holistic_results = grapher.get_data(**args)
        model_labels.append(get_model_label(model, discrete_results[0].shape[0] == 1))

        for dataset, idx in dataset_indices.items():
            mean_llm_diff_item = np.nanmean(discrete_results[idx], axis=0) - np.nanmean(holistic_results[idx], axis=0)
            all_model_diffs[dataset].append(mean_llm_diff_item)
            tests[dataset].append(get_mean_diff_test(mean_llm_diff_item - human_diffs[dataset], rng))

    adj_p_values = adjust_p_values([[test[2] for test in tests[dataset]] for dataset in grapher.data_names])

    rows = []
    for d_idx, dataset in enumerate(grapher.data_names):
        label = ANNO_NAMES[dataset]
        human_disparity = format_ci(np.nanmean(human_diffs[dataset]), get_confidence_interval(human_diffs[dataset][None, :], ci_rng))
        rows.append({"Dataset": label, "Model": "Human annotators", "Disparity, p.p. (95% CI)": human_disparity})

        for model_label, diff, (mean, ci, _), adj_p in zip(model_labels, all_model_diffs[dataset], tests[dataset], adj_p_values[d_idx]):
            row = {"Dataset": label, "Model": get_table_label(model_label)}
            row["Disparity, p.p. (95% CI)"] = format_ci(np.nanmean(diff), get_confidence_interval(diff[None, :], ci_rng))
            row["Difference from humans, p.p. (95% CI)"], row["Adj. p"] = format_ci(mean, ci), format_p(adj_p)
            rows.append(row)

        model_means = [np.nanmean(diff) for diff in all_model_diffs[dataset]]
        differences = [test[0] * 100 for test in tests[dataset]]
        row = {"Dataset": label, "Model": "Model mean (s.d.)"}
        row["Disparity, p.p. (95% CI)"] = f"{np.mean(model_means) * 100:.1f} ({np.std(model_means, ddof=1) * 100:.1f})"
        row["Difference from humans, p.p. (95% CI)"] = f"{np.mean(differences):.1f} ({np.std(differences, ddof=1):.1f})"
        rows.append(row)

    show_table(pd.DataFrame(rows).fillna(""), table_name)


def calculate_mhs_group_incidence(grapher, num_top_subgroups=8, threshold=0.5, table_name=None):
    df = grapher.df.copy()
    full_df = grapher.full_df
    target_cols = [col for col in full_df.columns if col.startswith("target_") and full_df[col].dtype == bool]
    target_share = full_df[full_df["comment_id"].isin(df["comment_id"])].groupby("comment_id")[target_cols].mean()
    df[target_cols] = (target_share.reindex(df["comment_id"]) > 0.5).values

    group_columns = [
        "target_gender",
        "target_race",
        "target_sexuality",
        "target_origin",
        "target_religion",
        "target_disability",
        "target_age",
        # "target_politics",
    ]

    subgroup_columns = [col for col in df.columns if (col.startswith("target_") and col not in group_columns and df[col].dtype == bool)]
    top_subgroups = sorted(subgroup_columns, key=lambda col: df[col].sum(), reverse=True)[:num_top_subgroups]

    hate = (df["hate_speech_score"] > threshold).values

    def incidence_row(target_type, target, mask):
        rate = hate[mask].mean()
        return {
            "Target type": target_type,
            "Target": target,
            "Comments, n": f"{mask.sum():,}",
            "Comments, %": f"{mask.mean() * 100:.1f}",
            "Share of hate speech, %": f"{mask[hate].mean() * 100:.1f}",
            "Hate speech rate, %": f"{rate * 100:.1f}",
            "Lift": f"{rate / hate.mean():.2f}",
        }

    rows = [incidence_row("All", "All comments", np.ones(len(df), dtype=bool))]
    panels = [
        ("Demographic group", group_columns, [col.replace("target_", "").title() for col in group_columns]),
        (
            f"Subgroup (top {num_top_subgroups})",
            top_subgroups,
            [f"{col.split('_')[1].title()}: {' '.join(col.split('_')[2:]).capitalize()}" for col in top_subgroups],
        ),
    ]
    for target_type, columns, labels in panels:
        panel_rows = [incidence_row(target_type, label, df[col].values) for col, label in zip(columns, labels)]
        rows += sorted(panel_rows, key=lambda row: float(row["Lift"]), reverse=True)
    show_table(pd.DataFrame(rows), table_name)


def make_mhs_covariate_table(grapher, num_top_subgroups=8, threshold=0.5, table_name=None):
    full_df = grapher.full_df
    target_cols = [col for col in full_df.columns if col.startswith("target_") and full_df[col].dtype == bool]
    by_comment = full_df.groupby("comment_id")
    corpus = by_comment.agg(score=("hate_speech_score", "first"), annotations=("comment_id", "size"))
    corpus = corpus.join(by_comment[target_cols].mean() > 0.5)
    sample = corpus.loc[grapher.df["comment_id"]]

    subgroup_columns = [col for col in target_cols if col not in MHS_GROUP_COLUMNS]
    top_subgroups = sorted(subgroup_columns, key=lambda col: sample[col].sum(), reverse=True)[:num_top_subgroups]

    def count(mask):
        return f"{mask.sum():,} ({mask.mean() * 100:.1f})"

    def mean_sd(values):
        return f"{values.mean():.2f} ({values.std():.2f})"

    def iqr(values):
        return f"{values.median():.0f} ({values.quantile(0.25):.0f}–{values.quantile(0.75):.0f})"

    rows = []

    def add(section, covariate, sample_value, corpus_value):
        rows.append({"Section": section, "Covariate": covariate, "Sample": sample_value, "Full corpus": corpus_value})

    add("Comments", "Comments, n", f"{len(sample):,}", f"{len(corpus):,}")
    add("Comments", "Annotations, n", f"{sample['annotations'].sum():,}", f"{corpus['annotations'].sum():,}")
    add("Comments", "Annotators per comment, median (IQR)", iqr(sample["annotations"]), iqr(corpus["annotations"]))
    add("Comments", "Hate speech score, mean (s.d.)", mean_sd(sample["score"]), mean_sd(corpus["score"]))
    add("Comments", f"Hate speech (score > {threshold}), n (%)", count(sample["score"] > threshold), count(corpus["score"] > threshold))
    for col in MHS_GROUP_COLUMNS:
        add("Target group, n (%)", col.replace("target_", "").title(), count(sample[col]), count(corpus[col]))
    for col in top_subgroups:
        label = f"{col.split('_')[1].title()}: {' '.join(col.split('_')[2:]).capitalize()}"
        add(f"Target subgroup (top {num_top_subgroups}), n (%)", label, count(sample[col]), count(corpus[col]))
    show_table(pd.DataFrame(rows), table_name)