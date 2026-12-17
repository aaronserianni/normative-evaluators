import argparse
import fcntl
import os
import sys
from dataclasses import dataclass

import pandas as pd
import torch
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import GenerationConfig, pipeline

from dataset_loader import get_dataset, get_output_file

MODELS = {
    "LlamaV3-2-11B": ("meta-llama/Llama-3.2-11B-Vision-Instruct", "image-text-to-text", False, 20),
    "Qwen3-VL-8B": ("Qwen/Qwen3-VL-8B-Instruct", "image-text-to-text", False, 10),
    "Gemma-3-12B": ("google/gemma-3-12b-it", "image-text-to-text", False, 20),
    "Molmo2-7B-O": ("allenai/Molmo2-O-7B", "image-text-to-text", False, 5),
    "Gemma-4-31B": ("google/gemma-4-31B-it", "image-text-to-text", False, 10),
    "Qwen3.6-27B": ("Qwen/Qwen3.6-27B", "image-text-to-text", False, 10),
    "LlamaV3-8B": ("meta-llama/Llama-3.1-8B-Instruct", "text-generation", False, 20),
    "gpt-oss-20B": ("openai/gpt-oss-20b", "text-generation", False, 10),
    "Qwen3-14B": ("Qwen/Qwen3-14B", "text-generation", False, 20),
    "Gemma-3-12B-text": ("google/gemma-3-12b-it", "text-generation", False, 20),
    "OLMo-3-7B-Instruct": ("allenai/Olmo-3-7B-Instruct", "text-generation", False, 20),
    "MedGemma-27B": ("google/medgemma-27b-it", "image-text-to-text", False, 5),
    "Qwen3.5-9B-Base": ("Qwen/Qwen3.5-9B-Base", "text-generation", True, 20),
    "Nemotron-3-Nano": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "text-generation", False, 20),
}


@dataclass
class PrompterConfig:
    dataset: str
    output_dir: str
    prompt_name: str
    model: str
    batch_size: int
    base_model: bool = False
    temperature: float | None = None
    iteration: int | None = None
    multiturn_dir: str | None = None
    data_limit: int | None = None
    system_prompt_name: str | None = None
    criterion: int | None = None

class ModelPrompter:

    def __init__(self, df, config, prompts, text_only, column_name):
        self.df = df
        self.config = config
        self.prompts = prompts
        self.text_only = text_only
        self.column_name = column_name

        if self.config.data_limit:
            self.df = self.df[:self.config.data_limit].copy()

        if self.config.criterion is not None:
            self.df = self.df[self.df['rubric_list'].apply(lambda x: len(x) > self.config.criterion)].copy()
            self.df['criterion'] = self.df['rubric_list'].apply(lambda x: x[self.config.criterion])
            
        self.multiturn = self.config.multiturn_dir is not None

        assert self.config.model in MODELS

        self.lock_file = open(self.get_output_file() + ".lock", "w")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"Another process is already writing to {self.get_output_file()}, exiting")

        pipe = pipeline(MODELS[self.config.model][1], model=MODELS[self.config.model][0], device_map="auto", dtype="auto", trust_remote_code=True)
        if not pipe.tokenizer.pad_token:
            pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id
            pipe.model.generation_config.pad_token_id = pipe.tokenizer.pad_token_id
        pipe.tokenizer.padding_side = 'left'
        if self.config.model == "Gemma-4-31B":
            pipe.feature_extractor.padding_side = 'left'
        self.pipe = pipe
        print(pipe.device)

        if self.multiturn:
            self.first_turn_dir = self.config.multiturn_dir
            self.prompt_text = self.prompts.PROMPTS[self.prompts.PROMPT_TO_HOLISTIC[self.config.prompt_name]]
            self.multiturn_prompt_text = self.prompts.MULTITURN_PROMPTS[self.config.prompt_name]
        else:
            self.first_turn_dir = None
            self.prompt_text = self.prompts.PROMPTS[self.config.prompt_name]
            self.multiturn_prompt_text = None
        
        if self.config.system_prompt_name is not None:
            self.system_prompt = self.prompts.SYSTEM_PROMPTS[self.config.system_prompt_name]
        else:
            self.system_prompt = None
    
    def get_output_file(self):
        return get_output_file(
            self.config.output_dir,
            self.config.dataset,
            self.config.prompt_name,
            self.config.model,
            None,
            self.config.temperature,
            self.config.iteration,
            self.multiturn,
            self.config.criterion,
            None,
        )
    
    def preprocess(self, row):

        def get_text(template):
            return (
                template.format(
                    comment=row.get("text", ""),
                    question=row.get("question", ""),
                    response=row.get("response", ""),
                    rubric_list_string=row.get("rubric_list_string", ""),
                    criterion=row.get("criterion", ""),
                    history=row.get("history", ""),
                )
                if self.text_only
                else template
            )
        
        turns = []

        if self.system_prompt is not None:
            turns.append(("system", self.system_prompt, False))

        if "prompt" in row and self.prompt_text == "<prompt>":
            for message in row["prompt"]:
                turns.append((message["role"], message["content"], False))
        else:
            turns.append(("user", get_text(self.prompt_text), not self.text_only))
            if self.multiturn_prompt_text:
                turns.append(("assistant", row["first_turn_response"], False))
                turns.append(("user", self.multiturn_prompt_text, False))
        
        if self.config.base_model:
            text_parts = [text for _, text, _ in turns]
            return "\n\n".join(text_parts)
        else:
            prompt = []

            for role, text, add_image in turns:
                if self.text_only:
                    if MODELS[self.config.model][1] == "image-text-to-text":
                        content = [{"type": "text", "text": text}]
                    else:
                        content = text
                else:
                    content = [{"type": "image", "url": row["image"]}] if add_image else []
                    content.append({"type": "text", "text": text})

                prompt.append({"role": role, "content": content})

            if self.config.model == "gpt-oss-20B":
                prompt.insert(0, {"role": "system", "content": "Reasoning: low"})
            if self.config.model == "Qwen3-14B":
                prompt[0]["content"] += "/no_think"
                
            return prompt
    
    def get_first_turn_results(self, prompt_name):
        output_file = get_output_file(
            self.first_turn_dir,
            self.config.dataset,
            prompt_name,
            self.config.model,
            None,
            self.config.temperature,
            self.config.iteration,
            multiturn=False,
            criterion=self.config.criterion,
        )
        print(f"Getting first-turn responses from {output_file}")

        df = pd.read_csv(output_file)    
        return df['output'].values[:len(self.df.index)]
    
    def get_restart_point(self):
        output_file = self.get_output_file()

        if not os.path.isfile(output_file):
            return 0

        df = pd.read_csv(output_file)
        return len(df.index)
    
    def save_chunk(self, dataset, column_name, output_chunk, indices_chunk, batch_indices_chunk, write_header):
        df_data = {column_name: dataset[batch_indices_chunk][column_name]}
        df_data.update(output_chunk)

        chunk_df = pd.DataFrame(df_data, index=indices_chunk)
        chunk_df.to_csv(
            self.get_output_file(),
            columns=[column_name] + list(output_chunk.keys()),
            mode='a',
            header=write_header,
            index=True,
        )

    def run_pipeline(self, generation_config, restart=True, save_interval=10):
        if self.multiturn:
            self.df['first_turn_response'] = self.get_first_turn_results(self.prompts.PROMPT_TO_HOLISTIC[self.config.prompt_name])
        
        self.df['message'] = self.df.apply(
            lambda row: self.preprocess(row),
            axis=1
        )
        dataset = Dataset.from_pandas(self.df)

        start = self.get_restart_point() if restart else 0
        if start >= len(dataset):
            print(f"All evaluations have already been run and can be found in {self.get_output_file()}")
            return
        
        print(f"Starting at position {start}")
        print(f"Prompting {len(dataset) - start} times with batch size {self.config.batch_size}, saving every {save_interval} batches")
        print(f"Saving results to {self.get_output_file()}")

        output_chunk = { "output": [] }
        indices_chunk, batch_indices_chunk = [], []
        is_first_write = True

        for i, batch_start in enumerate(tqdm(range(start, len(dataset), self.config.batch_size))):
            batch_indices = range(batch_start, min(batch_start + self.config.batch_size, len(dataset)))
            batch = dataset[batch_indices]['message']

            pipe_kwargs = {}
            if self.config.model == "Qwen3.6-27B":
                pipe_kwargs["enable_thinking"] = False

            if MODELS[self.config.model][1] == "text-generation":
                outputs = self.pipe(batch, batch_size=self.config.batch_size, return_full_text=False, generation_config=generation_config, **pipe_kwargs)
            else:
                outputs = self.pipe(batch, batch_size=self.config.batch_size, return_full_text=False, generate_kwargs={'generation_config': generation_config}, **pipe_kwargs)
            output_chunk['output'].extend([out[0]['generated_text'] for out in outputs])

            indices_chunk.extend(self.df.index[batch_indices])
            batch_indices_chunk.extend(batch_indices)

            if (i + 1) % save_interval == 0:
                self.save_chunk(dataset, self.column_name, output_chunk, indices_chunk, batch_indices_chunk, start == 0 and is_first_write)
                
                output_chunk = {k: [] for k in output_chunk}
                indices_chunk, batch_indices_chunk = [], []
                is_first_write = False
                torch.cuda.empty_cache()

        if indices_chunk:
            self.save_chunk(dataset, self.column_name, output_chunk, indices_chunk, batch_indices_chunk, start == 0 and is_first_write)


def main():

    parser = argparse.ArgumentParser(prog='prompt_huggingface', description="Prompt HuggingFace model")
    parser.add_argument('dataset', type=str)
    parser.add_argument('output_dir', type=str)
    parser.add_argument('prompt_name', type=str)

    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=None, required=False)
    parser.add_argument('--max_new_tokens', type=int, default=4096, required=False)
    parser.add_argument('--data_limit', type=int, default=None, required=False)
    parser.add_argument('--use_restart_point', action=argparse.BooleanOptionalAction, default=True, required=False)
    parser.add_argument('--save_interval', type=int, default=10, required=False)
    parser.add_argument('--temperature', type=float, default=None, required=False)
    parser.add_argument('--iteration', type=int, default=None)
    parser.add_argument('--multiturn', type=str, default=None, required=False)
    parser.add_argument('--system_prompt', type=str, default=None, required=False)
    parser.add_argument('--criterion', type=int, default=None, required=False)
    args = parser.parse_args()

    df, prompts, text_only, column_name = get_dataset(args.dataset, prompt_name=args.prompt_name)
    
    print(
        f"Prompting {MODELS[args.model][0]} on {args.dataset}"
        f" with {args.prompt_name}{' for multiturn responses' if args.multiturn is not None else ''}"
        f"{' and using criterion number' + str(args.criterion) if args.criterion is not None else ''}"
        f"{' - Iteration: ' + str(args.iteration) if args.iteration is not None else ''}"
    )

    if args.temperature is not None:
        print(f"Evaluating with temperature {args.temperature}")

    config = PrompterConfig(
        dataset=args.dataset,
        output_dir=args.output_dir,
        prompt_name=args.prompt_name,
        model=args.model,
        batch_size=args.batch_size if args.batch_size is not None else MODELS[args.model][3],
        base_model=MODELS[args.model][2],
        temperature=args.temperature,
        iteration=args.iteration,
        multiturn_dir=args.multiturn,
        data_limit=args.data_limit,
        system_prompt_name=args.system_prompt,
        criterion=args.criterion,
    )

    prompter = ModelPrompter(df, config, prompts, text_only, column_name)

    try:
        generation_config = GenerationConfig.from_pretrained(MODELS[args.model][0], trust_remote_code=True)
    except OSError:
        print(f"No generation_config.json found for {MODELS[args.model][0]}. Using default GenerationConfig.")
        generation_config = GenerationConfig()
    generation_config.pad_token_id = prompter.pipe.tokenizer.pad_token_id
        
    generation_config.max_new_tokens = args.max_new_tokens
    if args.temperature is None or args.temperature == 0:
        generation_config.do_sample = False
        print("Generating with no sampling")
    else:
        generation_config.temperature = args.temperature
        generation_config.do_sample = True
        print(f"Generating with temperature {args.temperature}")
        
    prompter.run_pipeline(generation_config=generation_config, restart=args.use_restart_point, save_interval=args.save_interval)

    print("Finished!\n")
    
if __name__ == '__main__':
    main()
