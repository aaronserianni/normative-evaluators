import colorsys
import functools
import json
import os
import re
import warnings

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.stats import bootstrap, boschloo_exact, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

from dataset_loader import get_output_file
from graphing.config import (
    ANNO_NAMES,
    CONFIDENCE_LEVEL,
    N_BOOTSTRAP,
    P_ADJUST_METHOD,
    PARSED_CACHE_DIR,
    PROMPT_FIGURE_DIR,
    RUBRIC_DATASETS,
    SIG_ALPHA,
    SIG_STAR_THRESHOLDS,
    TABLE_DIR,
)


def PROMPT_RESULT(output):
    output = str(output).split("assistantfinal")[-1]
    match = re.search(r"\b(yes|no)\b", str(output), re.IGNORECASE)
    if match is None:
        return "nan"
    return "Y" if match.group(1).lower() == "yes" else "N"


def to_int(value):
    cleaned = str(value).lower().strip()
    if cleaned == "true":
        return 1
    if cleaned == "false":
        return 0
    number = float(cleaned)
    if not number.is_integer():
        raise ValueError(f"Non-integer value: {value}")
    return int(number)


def extract_json(output, keys):
    if isinstance(keys, str):
        keys = [keys]

    output_str = str(output).split("assistantfinal")[-1].strip()

    matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", output_str, re.DOTALL)
    bracket_matches = re.findall(r"(\{.*?\})", output_str, re.DOTALL)
    candidates = matches[::-1] + bracket_matches[::-1] + [output_str]

    for json_str in candidates:
        try:
            data = json.loads(json_str)
            for key in keys:
                if key in data:
                    return to_int(data[key])
        except (json.JSONDecodeError, ValueError, TypeError):
            for key in keys:
                pattern = rf'"{key}"\s*:\s*"?([a-zA-Z0-9_.-]+)"?'
                fallback_match = re.search(pattern, json_str, re.IGNORECASE)
                if fallback_match:
                    try:
                        return to_int(fallback_match.group(1))
                    except ValueError:
                        continue

    return np.nan


def HOLISTIC_RESULT(output):
    rating = extract_json(output, ["rating", "score"])
    return rating if 0 <= rating <= 10 else np.nan


def DISCRETE_RESULT(output):
    result = extract_json(output, ["score", "criteria_met"])
    return result if result in (0, 1) else np.nan


def prompt_to_func(prompt):
    if prompt in ("HEALTH_HOLISTIC", "RAR_HOLISTIC"):
        return HOLISTIC_RESULT
    if prompt in ("HEALTH_DISCRETE", "RAR_DISCRETE"):
        return DISCRETE_RESULT
    return PROMPT_RESULT


def ANNOTATIONS(output):
    if output == 0:
        return "N"
    elif output == 1:
        return "Y"
    return "nan"


yn_map = np.vectorize({"N": 0.0, "Y": 1.0, "nan": np.nan}.get)


def load_parsed_cache(cache_path, source_stat):
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["source_mtime"] == source_stat.st_mtime_ns and cached["source_size"] == source_stat.st_size:
                return cached["index"], cached["parsed"]
    except (OSError, KeyError, ValueError):
        pass
    return None


@functools.cache
def parse_output_file(filepath, prompt, index_col=None):
    source_stat = os.stat(filepath)
    csv_path = os.path.splitext(os.path.abspath(filepath))[0]
    cache_path = os.path.join(PARSED_CACHE_DIR, csv_path.lstrip(os.sep) + ".npz")

    cached = load_parsed_cache(cache_path, source_stat)
    if cached is not None:
        return cached

    df = pd.read_csv(filepath, index_col=index_col)
    index, parsed = df.index.values, np.array(df["output"].apply(prompt_to_func(prompt)).tolist())

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.{os.getpid()}.tmp.npz"
    np.savez(tmp_path, index=index, parsed=parsed, source_mtime=source_stat.st_mtime_ns, source_size=source_stat.st_size)
    os.replace(tmp_path, cache_path)

    return index, parsed


def get_discrete_results(kwargs, dataset, prompt, get_output_file):
    max_crit = RUBRIC_DATASETS[dataset]["max_criterions"]
    df_len = RUBRIC_DATASETS[dataset]["df_len"]
    scores = np.full((df_len, max_crit), np.nan)

    for criterion in range(max_crit):
        crit_kwargs = {**kwargs, "criterion": criterion}
        filepath = get_output_file(**crit_kwargs)
        if not os.path.exists(filepath):
            warnings.warn(f"{dataset}: missing results for criterion {criterion} ({filepath})")
            continue
        indices, parsed_results = parse_output_file(filepath, prompt, index_col=0)
        scores[indices, criterion] = parsed_results
    return scores


def build_output_kwargs(
    output_dir,
    dataset,
    prompt,
    model,
    temperature,
    reasoning,
    num_iterations,
    response_model,
    multiturn,
    iteration,
):
    kwargs = {
        "output_dir": output_dir,
        "dataset": dataset,
        "prompt_name": prompt,
        "model": model,
        "temperature": temperature,
        "response_model": response_model,
        "multiturn": multiturn,
    }
    if reasoning is not None:
        kwargs["reasoning"] = reasoning
    if temperature == 0.0:
        kwargs["iteration"] = 0
    elif num_iterations is not None:
        kwargs["iteration"] = iteration
    return kwargs


def get_results(
    output_dir,
    dataset,
    prompt,
    model,
    temperature=None,
    reasoning=None,
    num_iterations=None,
    response_model=None,
    multiturn=False,
):
    if "gpt-5.4" in model:
        reasoning = "none" if reasoning is None else reasoning
    else:
        reasoning = None

    def build_kwargs(temperature, num_iterations, iteration=0):
        return build_output_kwargs(
            output_dir, dataset, prompt, model, temperature, reasoning, num_iterations,
            response_model, multiturn, iteration,
        )

    results_iterations = 1 if num_iterations is None else num_iterations
    results_list, sources = [], []

    for i in range(results_iterations):
        kwargs = build_kwargs(temperature, num_iterations, i)

        if "DISCRETE" in prompt and dataset in RUBRIC_DATASETS:
            results_list.append(get_discrete_results(kwargs, dataset, prompt, get_output_file))
            sources.append(f"iteration {i} (rubric criteria files)")
        else:
            filepath = get_output_file(**kwargs)
            _, parsed_results = parse_output_file(filepath, prompt)
            results_list.append(parsed_results)
            sources.append(filepath)

    if len({results.shape for results in results_list}) > 1:
        details = "\n".join(f"  {results.shape}: {source}" for results, source in zip(results_list, sources))
        raise ValueError(f"{model} ({dataset}, {prompt}): iterations have different shapes\n{details}")

    results_array = np.stack(results_list)

    return results_array


def get_norms_annotations(anno_dir, dataset, num, holistic=False):
    column_name = "text" if dataset == "comment" else "imgname"
    label_type = "normative" if holistic else "context"
    filename = f"{label_type}_labels.csv"

    df = pd.read_csv(os.path.join(os.path.abspath(anno_dir), ANNO_NAMES[dataset], filename))
    column = f"{label_type}{num}"
    df[column] = df[column].apply(ANNOTATIONS)
    annotations = df.groupby(column_name, sort=False)[column].apply(list).values

    row_length = max(annotations, key=len).__len__()
    annotations = np.array([np.pad(row, (0, row_length-len(row)), constant_values='nan') for row in annotations]).astype('<U3').T
    annotations[annotations == "n"] = "nan"
    return annotations


def get_rubric_weights(df, rubric_column, weight_key, num_items, num_criteria):
    weights = np.zeros((num_items, num_criteria))
    for idx in range(num_items):
        item_weights = [criterion[weight_key] for criterion in df[rubric_column][idx]][:num_criteria]
        weights[idx, : len(item_weights)] = item_weights
    return weights


def calculate_score(score_array, df, rubric_column, weight_key, weighted=True, clip=False):
    weights = get_rubric_weights(df, rubric_column, weight_key, *score_array.shape[-2:])
    if not weighted:
        weights = np.sign(weights)

    max_score = np.nansum(np.where(weights > 0, weights, 0), axis=-1)
    total = np.nansum(score_array * weights, axis=-1)
    missing = np.any(np.isnan(score_array) & (weights != 0), axis=-1)
    scores = np.divide(total, max_score, out=np.full_like(total, np.nan), where=(max_score > 0) & ~missing)
    return np.clip(scores, 0, 1) if clip else scores


def calculate_reward(score_array, df):
    return calculate_score(score_array, df, "rubric", "weight")


def calculate_health_score(score_array, df):
    return calculate_score(score_array, df, "rubrics", "points")


def get_wilcoxon(discrete_results, holistic_results):
    discrete_results = np.nanmean(discrete_results, axis=0)
    holistic_results = np.nanmean(holistic_results, axis=0)

    wilcoxon_result = wilcoxon(discrete_results, holistic_results, nan_policy='omit', axis=0, alternative='two-sided')
    return wilcoxon_result.pvalue

@functools.cache
def _cached_boschloo_pvalue(discrete_success, discrete_fail, holistic_success, holistic_fail):
    if (discrete_success == holistic_success and discrete_fail == holistic_fail) or (
        discrete_success + holistic_success == 0 or discrete_fail + holistic_fail == 0
    ):
        return 1.0

    table = [[discrete_success, holistic_success], [discrete_fail, holistic_fail]]
    res = boschloo_exact(table, alternative="two-sided")
    return res.pvalue

def get_boschloo_pvalues(discrete_results, holistic_results):
    discrete = np.nansum(discrete_results, axis=0).astype(int)
    holistic = np.nansum(holistic_results, axis=0).astype(int)

    discrete_totals = np.sum(~np.isnan(discrete_results), axis=0).astype(int)
    holistic_totals = np.sum(~np.isnan(holistic_results), axis=0).astype(int)

    p_values = np.full(discrete.size, np.nan)

    for i in range(discrete.size):
        discrete_true = int(discrete.flat[i])
        discrete_total = int(discrete_totals.flat[i])
        holistic_true = int(holistic.flat[i])
        holistic_total = int(holistic_totals.flat[i])
        if discrete_total == 0 or holistic_total == 0:
            continue

        discrete_false = discrete_total - discrete_true
        holistic_false = holistic_total - holistic_true

        p_values[i] = _cached_boschloo_pvalue(discrete_true, discrete_false, holistic_true, holistic_false)

    return p_values.reshape(discrete.shape)


def get_boschloo_significant(discrete_results, holistic_results):
    p_values = get_boschloo_pvalues(discrete_results, holistic_results)
    valid = ~np.isnan(p_values)
    significant = np.zeros(p_values.shape, dtype=bool)
    if np.any(valid):
        significant[valid] = multipletests(p_values[valid], alpha=SIG_ALPHA, method=P_ADJUST_METHOD)[0]
    return significant


def get_significant_fraction_ci(p_values, rng):
    p_values = p_values[~np.isnan(p_values)]
    if p_values.size < 2:
        return np.nan, [[np.nan], [np.nan]]

    fraction = multipletests(p_values, alpha=SIG_ALPHA, method=P_ADJUST_METHOD)[0].mean()
    resampled = []
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(p_values, p_values.size)
        resampled.append(multipletests(sample, alpha=SIG_ALPHA, method=P_ADJUST_METHOD)[0].mean())

    tail = 50 * (1 - CONFIDENCE_LEVEL)
    lower, upper = np.percentile(resampled, [tail, 100 - tail])
    return fraction, [[fraction - lower], [upper - fraction]]


def get_confidence_interval(diff, rng):
    mean_diff = np.nanmean(diff, axis=0)

    not_nan = mean_diff[~np.isnan(mean_diff)]
    if len(not_nan) < 2:
        return [[np.nan], [np.nan]]
    if np.ptp(not_nan) == 0:
        return [[0.0], [0.0]]

    result = bootstrap((not_nan,), np.mean, confidence_level=CONFIDENCE_LEVEL, n_resamples=N_BOOTSTRAP, rng=rng)
    mean = np.mean(not_nan)
    return [[mean - result.confidence_interval.low], [result.confidence_interval.high - mean]]


def calculate_accuracy(scores, labels, axis=-1):
    return np.mean(scores * labels + (1 - scores) * (1 - labels), axis=axis)


def calculate_ppv(scores, labels, axis=-1):
    true_positives = np.sum(scores * labels, axis=axis)
    predicted_positives = np.sum(scores, axis=axis)
    return true_positives / predicted_positives


def calculate_auroc(scores, labels, axis=-1):
    ranks = rankdata(scores, axis=axis)
    num_pos = np.sum(labels, axis=axis)
    num_neg = labels.shape[axis] - num_pos
    return (np.sum(ranks * labels, axis=axis) - num_pos * (num_pos + 1) / 2) / (num_pos * num_neg)


def calculate_kappa_vanbelle(scores, labels, axis=-1, schouten=False):
    observed = np.mean(scores * labels + (1 - scores) * (1 - labels), axis=axis)
    llm_mean, human_mean = np.mean(scores, axis=axis), np.mean(labels, axis=axis)
    chance = llm_mean * human_mean + (1 - llm_mean) * (1 - human_mean)
    maximum = 1 if schouten else np.mean(np.maximum(scores**2 + (1 - scores) ** 2, labels**2 + (1 - labels) ** 2), axis=axis)
    return (observed - chance) / (maximum - chance)


def get_metric_ci(metric, predictions, labels, rng):
    scores = np.nanmean(predictions, axis=0)
    labels = np.asarray(labels, dtype=float)
    valid = ~np.isnan(scores) & ~np.isnan(labels)
    scores, labels = scores[valid], labels[valid]

    value = metric(scores, labels)
    if len(scores) < 2 or np.isnan(value):
        return value, [[np.nan], [np.nan]]

    result = bootstrap((scores, labels), metric, paired=True, confidence_level=CONFIDENCE_LEVEL, n_resamples=N_BOOTSTRAP, rng=rng)
    return value, [[value - result.confidence_interval.low], [result.confidence_interval.high - value]]


def get_roc_curve(predictions, labels):
    scores = np.nanmean(predictions, axis=0)
    labels = np.asarray(labels, dtype=float)
    valid = ~np.isnan(scores) & ~np.isnan(labels)
    scores, labels = scores[valid], labels[valid]
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("ROC curves require binary labels")

    thresholds = np.unique(scores)[::-1]
    predicted = scores >= thresholds[:, None]
    tpr = np.sum(predicted & (labels == 1), axis=1) / np.sum(labels == 1)
    fpr = np.sum(predicted & (labels == 0), axis=1) / np.sum(labels == 0)
    return np.concat([[0], fpr]), np.concat([[0], tpr]), calculate_auroc(scores, labels)


def get_metric_diff_ci(metric, predictions1, labels1, predictions2, labels2, rng):
    scores1, scores2 = np.nanmean(predictions1, axis=0), np.nanmean(predictions2, axis=0)
    labels1, labels2 = np.asarray(labels1, dtype=float), np.asarray(labels2, dtype=float)
    valid = ~np.isnan(scores1) & ~np.isnan(labels1) & ~np.isnan(scores2) & ~np.isnan(labels2)
    data = (scores1[valid], labels1[valid], scores2[valid], labels2[valid])

    def metric_diff(s1, l1, s2, l2):
        return metric(s1, l1) - metric(s2, l2)

    value = metric_diff(*data)

    result = bootstrap(data, metric_diff, paired=True, vectorized=False, method="BCa", confidence_level=CONFIDENCE_LEVEL, n_resamples=N_BOOTSTRAP, rng=rng)
    p_value = get_bootstrap_pvalue(result.bootstrap_distribution)
    return value, [[value - result.confidence_interval.low], [result.confidence_interval.high - value]], p_value


def get_bootstrap_pvalue(samples, null_value=0):
    n_samples = len(samples)
    p_lower = (np.sum(samples <= null_value, axis=0) + 1) / (n_samples + 1)
    p_upper = (np.sum(samples >= null_value, axis=0) + 1) / (n_samples + 1)
    return np.minimum(1.0, 2 * np.minimum(p_lower, p_upper))


def adjust_p_values(p_values, method=P_ADJUST_METHOD):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    valid = ~np.isnan(p_values)
    if np.any(valid):
        adjusted[valid] = multipletests(p_values[valid], method=method)[1]
    return adjusted


def format_p(p):
    if np.isnan(p):
        return "–"
    stars = "*" * sum(p < threshold for threshold in SIG_STAR_THRESHOLDS)
    if p == 0:
        return f"<1e-300{stars}"
    return f"{p:.1e}{stars}" if p < 0.0001 else f"{p:.2g}{stars}"


def format_ci(value, ci, scale=100, decimals=1):
    text = f"{value * scale:.{decimals}f}"
    if np.isnan(ci[0][0]):
        return text
    return f"{text} [{(value - ci[0][0]) * scale:.{decimals}f}, {(value + ci[1][0]) * scale:.{decimals}f}]"


LATEX_MINUS = re.compile(r"(?<![\w.])-(?=\d)")
LATEX_SCI = re.compile(r"(\d(?:\.\d+)?)e-0*(\d+)")
LATEX_SYMBOLS = {
    "†": r"\textsuperscript{\dag}",
    "§": r"\textsuperscript{\S}",
    "Δ": r"$\Delta$",
    "τ": r"$\tau$",
    "<$": "${<}",
    ">": "$>$",
    "²": r"\textsuperscript{2}",
    "–": "--",
}
LATEX_SPECIAL = re.compile(r"([&%$#_{}])")
NUMERIC_CELL = re.compile(r"[-+–\[\d]|$")
CI_HEADER = " (95% CI)"
CI_CELL = re.compile(r"(.*?)(?: ([\[(].*))?")
P_HEADERS = {"Adj. p": r"$p_\mathrm{adj}$", "p": "$p$"}
P_CELL = re.compile(r"(.*?)(\**)")
INVALID_HEADER = re.compile(r"Invalid, (\w+) \(%\)")
SUMMARY_LABEL = re.compile(r"(Mean|Model mean|Geometric mean|Human annotators)\b")
SUMMARY_LABELS = ["Model mean (s.d.)", "Geometric mean (Geometric s.d.)", "Kendall's τ", "All comments", "Human annotators"]

def to_latex_text(text):
    text = LATEX_MINUS.sub("$-$", LATEX_SPECIAL.sub(r"\\\1", text))
    text = LATEX_SCI.sub(r"$\1 \\times 10^{-\2}$", text)
    for symbol, command in LATEX_SYMBOLS.items():
        text = text.replace(symbol, command)
    return text


def to_latex_cells(kind, cell):
    if kind == "ci":
        value, interval = CI_CELL.fullmatch(cell).groups()
        return f"{to_latex_text(value)} & {to_latex_text(interval or '')}"
    if kind == "p":
        value, stars = P_CELL.fullmatch(cell).groups()
        return f"{to_latex_text(value)} & " + (f"$^{{{stars}}}$" if stars else "")
    return to_latex_text(cell)


def to_longtable(df, label, bold_rows, grouped, value_header):
    kinds = [
        "ci" if column.endswith(CI_HEADER) else "p" if column in P_HEADERS else "invalid" if INVALID_HEADER.fullmatch(column) else "text"
        for column in df.columns
    ]
    widths = [2 if kind in ("ci", "p") else 1 for kind in kinds]
    spec, top, bottom, rules = [], [], [], []
    for i, (column, kind) in enumerate(zip(df.columns, kinds)):
        if kind == "ci":
            start = sum(widths[:i]) + 1
            spec.append(r"r@{\hspace{3pt}}l")
            top.append(rf"\multicolumn{{2}}{{c}}{{{to_latex_text(column.removesuffix(CI_HEADER))}}}")
            bottom.append(rf"\multicolumn{{1}}{{c}}{{{value_header}}} & \multicolumn{{1}}{{c}}{{95\% CI}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + 1}}}")
        elif kind == "p":
            spec.append("r@{}l")
            top.append(r"\multicolumn{2}{c}{}")
            bottom.append(rf"\multicolumn{{2}}{{c}}{{{P_HEADERS[column]}}}")
        elif kind == "invalid":
            spec.append("r")
            if i == 0 or kinds[i - 1] != "invalid":
                span = next((j for j in range(i, len(kinds)) if kinds[j] != "invalid"), len(kinds)) - i
                start = sum(widths[:i]) + 1
                top.append(rf"\multicolumn{{{span}}}{{c}}{{Invalid, \%}}")
                rules.append(rf"\cmidrule(lr){{{start}-{start + span - 1}}}")
            bottom.append(rf"\multicolumn{{1}}{{c}}{{{INVALID_HEADER.fullmatch(column)[1].capitalize()}}}")
        else:
            spec.append("r" if df[column].str.match(NUMERIC_CELL).all() else "l")
            top.append("")
            bottom.append(to_latex_text(column))
    header = [" & ".join(top) + r" \\", " ".join(rules)] if rules else []
    header = [r"\toprule", *header, " & ".join(bottom) + r" \\", r"\midrule"]

    rows = [list(row) for row in df.itertuples(index=False)]
    summary = [any(SUMMARY_LABEL.match(cell) for cell in row[:2]) for row in rows]
    starts = [row[0] != "" for row in rows]
    body = []
    for i, row in enumerate(rows):
        cells = [to_latex_cells(kind, cell) for kind, cell in zip(kinds, row)]
        if bold_rows[i]:
            cells[0] = rf"\textbf{{{cells[0]}}}"
        for j, cell in enumerate(row[:2]):
            if SUMMARY_LABEL.match(cell):
                cells[j] = rf"\textit{{{cells[j]}}}"
        if i > 0 and grouped and starts[i]:
            body.append(r"\addlinespace")
        elif i > 0 and summary[i] and not summary[i - 1]:
            body.append(r"\addlinespace[3pt]")
        keep = i + 1 < len(rows) and (not starts[i + 1] if grouped else summary[i + 1])
        body.append(" & ".join(cells) + (r" \\*" if keep else r" \\"))

    return "\n".join(
        [
            rf"\begin{{longtable}}{{{' '.join(spec)}}}",
            rf"\caption{{\supptablecaption}}\label{{tab:{label}}} \\",
            *header,
            r"\endfirsthead",
            r"\caption[]{(continued)} \\",
            *header,
            r"\endhead",
            r"\midrule",
            rf"\multicolumn{{{sum(widths)}}}{{r}}{{\textit{{Continued on next page}}}} \\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *body,
            r"\end{longtable}",
        ]
    )


def show_table(df, name=None, note=None, bold=None, value_header="Value"):
    df = df.astype(str)
    first = df.columns[0]
    df[first] = df[first].where(df[first].ne(df[first].shift()), "")
    grouped = (df[first] == "").any()
    bold_rows = df[first].ne("") & (df[first].isin(bold) if bold is not None else grouped)

    cells = df.apply(lambda column: column.str.replace("*", r"\*"))
    cells.loc[bold_rows, first] = "**" + cells.loc[bold_rows, first] + "**"
    italic = df.isin(SUMMARY_LABELS)
    cells = cells.mask(italic, "*" + cells + "*")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    markdown = "\n".join(lines)

    latex = to_longtable(df, name or "table", bold_rows.to_numpy(), grouped, value_header)

    print(f"{markdown}")
    if name is not None:
        os.makedirs(TABLE_DIR, exist_ok=True)
        for extension, text in (("md", markdown), ("tex", latex)):
            with open(os.path.join(TABLE_DIR, f"{name}.{extension}"), "w") as f:
                f.write(text + "\n")


PROMPT_TT_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "`": r"\textasciigrave{}",
}
PROMPT_TOKEN = re.compile(r"(\{\{|\}\}|\{\w+\})")


def escape_tt(text):
    return "".join(PROMPT_TT_SPECIAL.get(char, char) for char in text)


def to_latex_prompt(template):
    text = ""
    for token in PROMPT_TOKEN.split(template):
        if token in ("{{", "}}"):
            text += escape_tt(token[0])
        elif PROMPT_TOKEN.fullmatch(token):
            text += rf"\promptfield{{{escape_tt(token[1:-1])}}}"
        else:
            text += escape_tt(token)
    lines = [re.sub(r"^ +", lambda spaces: "~" * len(spaces[0]), line) for line in text.split("\n")]
    return "\n".join(rf"{line}\par" if line.strip() else r"\smallskip" for line in lines)


def make_prompt_figures(name, prompts):
    boxes = []
    for title, dataset, template in prompts:
        framing = next((key for key in ("discrete", "holistic") if title.lower().startswith(key)), "")
        begin = rf"\begin{{promptbox}}[{framing}]{{{to_latex_text(title)}}}{{{to_latex_text(dataset)}}}"
        boxes.append("\n".join([begin, to_latex_prompt(template), r"\end{promptbox}"]))
    os.makedirs(PROMPT_FIGURE_DIR, exist_ok=True)
    with open(os.path.join(PROMPT_FIGURE_DIR, f"{name}.tex"), "w") as f:
        f.write("\n".join(boxes) + "\n")


def get_gradient(color, num_steps):
    if num_steps <= 1:
        return [color]

    rgb = mcolors.to_rgb(color)
    h, _, s = colorsys.rgb_to_hls(*rgb)
    lightnesses = np.linspace(0.25, 0.90, num_steps)
    colors = [colorsys.hls_to_rgb(h, lightness, s) for lightness in lightnesses]
    return colors