import functools
from types import MappingProxyType

import numpy as np
import pandas as pd

from dataset_loader import (
    load_health,
    load_mhs,
    load_rarmed,
    load_rarsci,
    load_skin,
)
from graphing.config import BAR_GROUP_GAP, DISCRETE_BAR_COLOR, HOLISTIC_BAR_COLOR, NORMS_GROUP_COLORS
from graphing.utils import (
    calculate_accuracy,
    calculate_auroc,
    calculate_health_score,
    calculate_kappa_vanbelle,
    calculate_ppv,
    calculate_reward,
    get_metric_ci,
    get_norms_annotations,
    get_results,
    yn_map,
)
from prompts.moderation import PROMPTS_LIST as MODERATION_PROMPTS_LIST
from prompts.norms import PROMPTS_LIST as HOLISTIC_PROMPTS_LIST
from prompts.skin import PROMPTS_LIST as SKIN_PROMPTS_LIST


def load_yn_results(output_dir, dataset_name, prompts, model, temperature, reasoning, num_iterations, **kwargs):
    results = np.stack([
        get_results(output_dir, dataset_name, prompt, model, temperature, reasoning, num_iterations, **kwargs)
        for prompt in prompts
    ])
    return yn_map(results.astype("U"))


def with_rule(results, discrete_slice=slice(None)):
    rule = np.nanmax(results[discrete_slice], axis=0)
    return np.concat([rule[None, ...], results])


class BaseGrapher:
    is_rubric = False
    title_name, dataset_name, prompts_list, load_df = None, None, None, None
    discrete_slice, holistic_slice = slice(None), slice(None)
    bold_xticks, italic_xticks = (), ()
    x_labels = ()

    @functools.cached_property
    def df(self):
        return self.load_df()

    def generate_title(self, model):
        return f"{self.title_name}: Discrete - Holistic Difference for {model}"

    def get_graph_data(self):
        x_ticks = list(range(len(self.x_labels)))
        colors = [HOLISTIC_BAR_COLOR if i in self.bold_xticks else DISCRETE_BAR_COLOR for i in x_ticks]
        return x_ticks, list(self.x_labels), colors

    def format_axes(self, axs):
        if not hasattr(axs, '__iter__'):
            axs = [axs]
        for ax in axs:
            labels = ax.get_xticklabels()
            for idx in self.bold_xticks:
                labels[idx].set_weight("bold")
            for idx in self.italic_xticks:
                labels[idx].set_style("italic")

    def _fetch_data(self, dataset_name, prompts_list, output_dir, multiturn_dir, model, temperature, reasoning, num_iterations):
        args = (model, temperature, reasoning, num_iterations)
        results = load_yn_results(output_dir, dataset_name, prompts_list, *args)
        discrete_results = with_rule(results[self.discrete_slice])

        holistic_prompts = [prompt for prompt in prompts_list if "HOLISTIC" not in prompt]
        holistic_results = load_yn_results(multiturn_dir, dataset_name, holistic_prompts, *args, multiturn=True)
        holistic_results = np.concat([results[None, -1], holistic_results[self.holistic_slice]])

        return list(discrete_results), list(holistic_results)

    def get_data(self, output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model):
        return self._fetch_data(self.dataset_name, self.prompts_list, output_dir, multiturn_dir, model, temperature, reasoning, num_iterations)


class BaseAccuracyGrapher(BaseGrapher):
    METRICS = MappingProxyType({
        "accuracy": ("Accuracy", calculate_accuracy),
        "auroc": ("AUROC", calculate_auroc),
        "ppv": ("PPV", calculate_ppv),
        "kappa": ("Vanbelle's Kappa", calculate_kappa_vanbelle),
        "schouten": ("Schouten's Kappa", functools.partial(calculate_kappa_vanbelle, schouten=True)),
    })

    def __init__(self, metric="accuracy"):
        if metric not in self.METRICS:
            raise ValueError(f"Unknown metric '{metric}', expected one of {list(self.METRICS)}")
        self.metric_name, self.metric_func = self.METRICS[metric]

    def generate_title(self, model):
        return f"{self.title_name}: {self.metric_name} for {model}"

    def get_annotations(self):
        raise NotImplementedError(f"{self.__class__.__name__}, which is a subclass of BaseAccuracyGrapher, should implement 'get_annotations'")

    def get_metric(self, predictions, labels, rng):
        return get_metric_ci(self.metric_func, predictions, labels, rng)

    def get_metric_data(self, output_dir, model, temperature, reasoning, num_iterations, anno_dir=None):
        results = load_yn_results(output_dir, self.dataset_name, self.prompts_list, model, temperature, reasoning, num_iterations)
        results = with_rule(results, self.discrete_slice)

        annotations = np.broadcast_to(self.get_annotations(), results.shape)[:, 0]
        return [(results[i], annotations[i]) for i in range(len(results))]


class NormGrapher(BaseGrapher):
    title_name = "Judging Norms"
    discrete_slice, holistic_slice = slice(0, 3), slice(None)
    bold_xticks = (0, 4, 8, 12)
    data_names = MappingProxyType({
        "dress": ("SKIN", "TEXT", "SHORT"),
        "meal": ("SUGAR", "FRIED", "FRUITS"),
        "pet": ("LARGE", "GROOMED", "AGGRESSIVE"),
        "comment": ("NEGATIVE", "THREAT", "OBSCENE"),
    })
    base_colors = NORMS_GROUP_COLORS
    x_label_groups = (
        ("CLOTHING", "SKIN", "TEXT", "SHORT"),
        ("MEAL", "SUGAR", "FRIED", "NO VEG"),
        ("PET", "LARGE", "UNKEMPT", "AGGRESSIVE"),
        ("COMMENT", "NEGATIVE", "THREAT", "OBSCENE"),
    )

    def get_graph_data(self):
        x_ticks, x_labels, colors = [], [], []
        for k, (labels, color) in enumerate(zip(self.x_label_groups, self.base_colors)):
            group_start = k * (len(labels) + BAR_GROUP_GAP)
            x_ticks.extend(range(group_start, group_start + len(labels)))
            x_labels.extend(labels)
            colors.extend([color] * len(labels))
        return x_ticks, x_labels, colors
    
    def get_data(self, output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model):
        discrete_list, holistic_list = [], []
        for dataset in self.data_names:
            discrete_results, holistic_results = self._fetch_data(dataset, HOLISTIC_PROMPTS_LIST[dataset], output_dir, multiturn_dir, model, temperature, reasoning, num_iterations)
            discrete_list.extend(discrete_results)
            holistic_list.extend(holistic_results)
        return discrete_list, holistic_list

    def get_human_annotations(self, anno_dir):
        discrete_list, holistic_list = [], []
        for dataset in self.data_names:
            discrete_list.extend(yn_map(get_norms_annotations(anno_dir, dataset, i, holistic=False)) for i in range(4))
            holistic_list.extend(yn_map(get_norms_annotations(anno_dir, dataset, i, holistic=True)) for i in range(4))
        return discrete_list, holistic_list


class ModerationGrapher(BaseGrapher):
    title_name = "Measuring Hate Speech"
    dataset_name = "mhs"
    prompts_list = MODERATION_PROMPTS_LIST
    discrete_slice = slice(0, -1)
    bold_xticks = (0,)
    x_labels = ("HOLISTIC", "SLURS", "DEHUMANIZING", "VIOLENCE", "STEREOTYPE", "INFERIOR", "CONTEMPT")
    load_df = staticmethod(load_mhs)
    dataset_url = "hf://datasets/ucberkeley-dlab/measuring-hate-speech/data/train-00000-of-00001.parquet"

    @functools.cached_property
    def full_df(self):
        return pd.read_parquet(self.dataset_url)


class SkinGrapher(BaseGrapher):
    title_name = "Fitzpatrick 17k"
    dataset_name = "skin"
    prompts_list = SKIN_PROMPTS_LIST
    discrete_slice = slice(0, 4)
    bold_xticks = (0,)
    x_labels = ("HOLISTIC", "ASYMMETRY", "BORDER", "COLOR", "DIAMETER")
    load_df = staticmethod(load_skin)


class RubricGrapher(BaseGrapher):
    is_rubric = True
    discrete_prompt, holistic_prompt = None, None
    score_func = None

    def get_data(self, output_dir, multiturn_dir, model, temperature, reasoning, num_iterations, response_model):
        args = (model, None, reasoning, None, response_model)
        discrete_res = get_results(output_dir, self.dataset_name, self.discrete_prompt, *args)
        if self.score_func:
            discrete = self.score_func(discrete_res, self.df)
        else:
            discrete = np.nanmean(discrete_res, axis=-1)
        holistic = get_results(multiturn_dir, self.dataset_name, self.holistic_prompt, *args)

        return discrete, np.clip(holistic / 10, 0, 1)


class RaRGrapher(RubricGrapher):
    discrete_prompt, holistic_prompt = "RAR_DISCRETE", "RAR_HOLISTIC"
    score_func = staticmethod(calculate_reward)


class RaRMedGrapher(RaRGrapher):
    title_name, dataset_name = "RaR-Medicine", "rarmed"
    load_df = staticmethod(load_rarmed)


class RaRSciGrapher(RaRGrapher):
    title_name, dataset_name = "RaR-Science", "rarsci"
    load_df = staticmethod(load_rarsci)


class HealthGrapher(RubricGrapher):
    title_name, dataset_name = "HealthBench", "health"
    discrete_prompt, holistic_prompt = "HEALTH_DISCRETE", "HEALTH_HOLISTIC"
    score_func, load_df = staticmethod(calculate_health_score), staticmethod(load_health)


class NormAccuracyGrapher(BaseAccuracyGrapher, NormGrapher):
    bold_xticks = (0, 4, 5, 9, 10, 14, 15, 19)
    italic_xticks = (4, 9, 14, 19)
    x_label_groups = tuple((*group, f"{group[0]}_HOLISTIC") for group in NormGrapher.x_label_groups)

    def generate_title(self, model):
        return f"{self.title_name}: {self.metric_name} on Low Variability Samples for {model}"

    def get_metric_data(self, output_dir, model, temperature, reasoning, num_iterations, anno_dir):
        metric_data = []
        for dataset in self.data_names:
            results = with_rule(load_yn_results(output_dir, dataset, HOLISTIC_PROMPTS_LIST[dataset], model, temperature, reasoning, num_iterations), self.discrete_slice)

            for i in range(5):
                annotations = yn_map(get_norms_annotations(anno_dir, dataset, num=0 if i == 4 else i, holistic=(i == 4)))
                mean_annotations = np.nanmean(annotations, axis=0)

                high_agreement_mask = np.logical_or(mean_annotations < 0.1, mean_annotations > 0.9)
                metric_data.append((results[i][..., high_agreement_mask], np.rint(mean_annotations[high_agreement_mask])))

        return metric_data


class ModerationAccuracyGrapher(BaseAccuracyGrapher):
    title_name = "Measuring Hate Speech"
    dataset_name = "mhs"
    prompts_list = MODERATION_PROMPTS_LIST
    discrete_slice = slice(0, -1)
    bold_xticks = (0, 7)
    x_labels = ("HOLISTIC_RULE", "SLURS", "DEHUMANIZING", "VIOLENCE", "STEREOTYPE", "INFERIOR", "CONTEMPT", "HOLISTIC")
    load_df = staticmethod(load_mhs)

    def get_annotations(self):
        return (self.df["hate_speech_score"] > 0.5).values


class SkinAccuracyGrapher(BaseAccuracyGrapher):
    title_name = "Fitzpatrick 17k"
    dataset_name = "skin"
    prompts_list = SKIN_PROMPTS_LIST
    discrete_slice = slice(0, 4)
    bold_xticks = (0, 5)
    italic_xticks = (5,)
    x_labels = ("HOLISTIC_RULE", "ASYMMETRY", "BORDER", "COLOR", "DIAMETER", "HOLISTIC")
    load_df = staticmethod(functools.partial(load_skin, include_url=False))

    def get_annotations(self):
        return (self.df["three_partition_label"] == "malignant").values


class NormAgreementGrapher(NormAccuracyGrapher):
    generate_title = BaseAccuracyGrapher.generate_title

    def __init__(self, metric="kappa"):
        super().__init__(metric)

    def get_metric_data(self, output_dir, model, temperature, reasoning, num_iterations, anno_dir):
        metric_data = []
        for dataset in self.data_names:
            results = with_rule(load_yn_results(output_dir, dataset, HOLISTIC_PROMPTS_LIST[dataset], model, temperature, reasoning, num_iterations), self.discrete_slice)

            for i in range(5):
                annotations = yn_map(get_norms_annotations(anno_dir, dataset, num=0 if i == 4 else i, holistic=i == 4))
                metric_data.append((results[i], np.nanmean(annotations, axis=0)))

        return metric_data
