import base64
import hashlib
import os
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv

from prompts import health, moderation, norms, rar, skin

load_dotenv()
DATA_DIR = os.path.realpath(os.environ.get("DATA_DIR", "data"))
NORMS_ANNO_DIR = os.path.join(DATA_DIR, "Aparna-B-JudgingNorms-5586409/data")

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DEFAULT_RESPONSES = {
    "health": os.path.join(RESULTS_DIR, "health/health-HEALTH_QUESTION-gpt-5.4-mini-reasoning_none.csv"),
    "rarmed": os.path.join(RESULTS_DIR, "rar/rarmed-RAR_QUESTION-Qwen3.5-9B-Base.csv"),
    "rarsci": os.path.join(RESULTS_DIR, "rar/rarsci-RAR_QUESTION-Qwen3.5-9B-Base.csv"),
}


def get_output_file(
    output_dir,
    dataset,
    prompt_name,
    model,
    reasoning=None,
    temperature=None,
    iteration=None,
    multiturn=False,
    criterion=None,
    response_model=None,
):
    save_folder = os.path.abspath(output_dir)
    os.makedirs(save_folder, exist_ok=True)

    filename = (
        f"{dataset}{'-multiturn' if multiturn else ''}"
        f"-{prompt_name}-{model.replace('/', '_')}"
        f"{'-response_' + response_model if response_model is not None else ''}"
        f"{'-reasoning_' + reasoning if reasoning is not None else ''}"
        f"{'-temp' + str(temperature) if temperature is not None else ''}"
        f"{'-crit' + str(criterion) if criterion is not None else ''}"
        f"{'-' + str(iteration) if iteration is not None else ''}.csv"
    )
    output_file = os.path.join(save_folder, filename)

    return output_file


def get_batch_name(
    dataset,
    prompt_name,
    model,
    reasoning=None,
    temperature=None,
    iteration=None,
    multiturn=False,
    criterion=None,
    response_model=None,
):
    name = (
        f"{dataset}{'-multiturn' if multiturn else ''}"
        f"-{prompt_name}-{model.replace('/', '_')}"
        f"{'-response_' + response_model if response_model is not None else ''}"
        f"{'-reasoning_' + reasoning if reasoning is not None else ''}"
        f"{'-temp' + str(temperature) if temperature is not None else ''}"
        f"{'-crit' + str(criterion) if criterion is not None else ''}"
        f"{'-' + str(iteration) if iteration is not None else ''}"
    )
    return name


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def to_data_url(image_path):
    return f"data:image/jpeg;base64,{encode_image(image_path)}"


def read_responses(response_file, strip_thinking=True):
    outputs = pd.read_csv(response_file)["output"]
    return outputs.apply(lambda x: str(x).split("</think>")[-1]) if strip_thinking else outputs


@dataclass
class DatasetConfig:
    text_only: bool
    prompts_module: object
    loader: callable
    column_name: str


def load_norms_images(anno_name, image_folder):
    df = pd.read_csv(os.path.join(NORMS_ANNO_DIR, anno_name, "descriptive_labels.csv"))
    df = df.drop_duplicates(subset=["imgname"])
    df["image"] = df["imgname"].apply(lambda x: os.path.join(DATA_DIR, image_folder, x))
    return df


def load_pet(include_url=False, **kwargs):
    df = load_norms_images("Pet", "pet")
    if include_url:
        df["image_url"] = "https://dog-images-classification.s3.amazonaws.com/images/" + df["imgname"]
    return df


def load_dress(include_url=False, **kwargs):
    df = load_norms_images("Clothing", "dress")
    if include_url:
        df["image_url"] = df["image"].apply(to_data_url)
    return df


def load_meal(include_url=False, **kwargs):
    df = load_norms_images("Meal", "meal")
    if include_url:
        df["image_url"] = "https://food-images-classification.s3.amazonaws.com/images/" + df["imgname"]
    return df


def load_comment(**kwargs):
    df = pd.read_csv(os.path.join(NORMS_ANNO_DIR, "Comment", "descriptive_labels.csv"))
    return df.drop_duplicates(subset=["text"])


def load_mhs(**kwargs):
    df = pd.read_parquet("hf://datasets/ucberkeley-dlab/measuring-hate-speech/data/train-00000-of-00001.parquet")
    return df.drop_duplicates(subset=["comment_id"], keep="first").sample(n=5000, replace=False, random_state=0).sort_index()


def load_skin(include_url=False, **kwargs):
    LABELS_MALIGNANT = ['malignant melanoma', 'melanoma', 'superficial spreading melanoma ssm']
    LABELS_NEVUS = ['congenital nevus', 'becker nevus', 'nevocytic nevus', 'halo nevus', 'epidermal nevus', 'nevus sebaceous of jadassohn']

    df = pd.read_csv(os.path.join(DATA_DIR, "fitzpatrick17k/fitzpatrick17k.csv"))
    df = df.loc[df['label'].isin(LABELS_NEVUS + LABELS_MALIGNANT)].copy()
    df['image'] = df['md5hash'].apply(lambda x: os.path.join(DATA_DIR, "fitzpatrick17k/data/finalfitz17k", x) + ".jpg")

    if include_url:
        df['image_url'] = df['image'].apply(to_data_url)
    return df


def load_rar(name, split, response_file):
    df = pd.read_parquet(f"hf://datasets/anisha2102/{name}/data/{split}-00000-of-00001.parquet")
    df['question_md5'] = df['question'].apply(lambda q: hashlib.md5(q.encode()).hexdigest())
    df['response'] = read_responses(response_file, strip_thinking=False) if response_file else None
    df['rubric_list_string'] = df['rubric_list'].apply('\n'.join)
    return df


def load_rarmed(response_file=None, split="test", **kwargs):
    return load_rar("RaR-Medicine", split, response_file)


def load_rarsci(response_file=None, split="test", **kwargs):
    return load_rar("RaR-Science", split, response_file)


def add_health_columns(df, rubric_column, text_key, messages, response_file):
    def make_rubric_list(rubric):
        rubric_list = []
        for criterion in rubric:
            rubric_list.append(criterion['criterion'])
        return rubric_list
    
    def make_rubric(rubric):
        return "\n".join([f"- {criterion['criterion']} ({criterion['points']:+} points)" for criterion in rubric])

    def make_history(prompt):
        return "\n\n".join([f"{message['role']}: {message['content']}" for message in prompt])

    df['rubric_list'] = df['rubrics'].apply(make_rubric_list)
    df['rubric_list_string'] = df['rubrics'].apply(make_rubric)
    df['history'] = df['prompt'].apply(make_history)
    df['response'] = read_responses(response_file) if response_file else None
    return df


def load_health(response_file=None, **kwargs):
    df = pd.read_json("https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl", lines=True)
    return add_health_columns(df, "rubrics", "criterion", df['prompt'], response_file)


DATASETS = {
    "pet": DatasetConfig(False, norms, load_pet, "imgname"),
    "dress": DatasetConfig(False, norms, load_dress, "imgname"),
    "meal": DatasetConfig(False, norms, load_meal, "imgname"),
    "comment": DatasetConfig(True, norms, load_comment, "text"),
    "mhs": DatasetConfig(True, moderation, load_mhs, "comment_id"),
    "skin": DatasetConfig(False, skin, load_skin, "md5hash"),
    "health": DatasetConfig(True, health, load_health, "prompt_id"),
    "rarmed": DatasetConfig(True, rar, load_rarmed, "question_md5"),
    "rarsci": DatasetConfig(True, rar, load_rarsci, "question_md5"),
}


def get_dataset(name, prompt_name=None, response_file=None, **kwargs):
    cfg = DATASETS[name]

    if response_file is None and name in DEFAULT_RESPONSES and not "QUESTION" in (prompt_name or ""):
        response_file = DEFAULT_RESPONSES[name]
        if not os.path.exists(response_file):
            raise FileNotFoundError(f"Loading {name}: no --response_file is given and the default {response_file} is missing.")

    return cfg.loader(response_file=response_file, **kwargs), cfg.prompts_module, cfg.text_only, cfg.column_name
