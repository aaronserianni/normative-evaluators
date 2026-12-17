import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv
from openai import APITimeoutError, OpenAI, RateLimitError
from tqdm import tqdm

from dataset_loader import get_batch_name, get_dataset, get_output_file


class APIRateLimiter:
    def __init__(self):
        self.lock = threading.Lock()
        self.sleep_until = 0.0

    def wait(self):
        sleep_time = 0.0
        with self.lock:
            now = time.time()
            if now < self.sleep_until:
                sleep_time = self.sleep_until - now

        if sleep_time > 0:
            time.sleep(sleep_time)

    def update(self, headers, is_error=False):
        remaining_reqs = headers.get("x-ratelimit-remaining-requests")
        reset_reqs = headers.get("x-ratelimit-reset-requests")
        rem_tokens = headers.get("x-ratelimit-remaining-tokens")
        reset_tokens = headers.get("x-ratelimit-reset-tokens")

        with self.lock:
            now = time.time()
            delay = 0.0

            def parse_sec(val, default=1.0):
                if not val:
                    return default
                try:
                    return float(str(val).replace("s", "").replace("ms", ""))
                except ValueError:
                    return default

            if remaining_reqs is not None and int(remaining_reqs) <= 1:
                delay = max(delay, parse_sec(reset_reqs))
            if rem_tokens is not None and int(rem_tokens) <= 500:
                delay = max(delay, parse_sec(reset_tokens))
            if is_error:
                delay = max(delay, parse_sec(reset_reqs, 5.0))  # Fallback delay if we hit a 429

            new_sleep_until = now + delay
            self.sleep_until = max(self.sleep_until, new_sleep_until)


@dataclass
class ChatConfig:
    dataset: str
    output_dir: str
    prompt_name: str
    model: str
    reasoning: str = "none"
    temperature: float | None = None
    iteration: int | None = None
    multiturn_dir: str | None = None
    data_limit: int | None = None
    max_output_tokens: int | None = None
    system_prompt_name: str | None = None
    criterion: int | None = None
    response_model: str | None = None
    max_workers: int = 10


class ChatPrompter:
    def __init__(self, df, config, prompts, text_only, column_name, rate_limiter):
        self.client = OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("API_BASE_URL"),
            max_retries=0,
            timeout=120.0,
        )
        
        self.df = df
        self.config = config
        self.prompts = prompts
        self.text_only = text_only
        self.column_name = column_name
        self.rate_limiter = rate_limiter
        self.file_lock = threading.Lock()

        if self.config.data_limit:
            self.df = self.df[:self.config.data_limit].copy()

        if self.config.criterion is not None:
            self.df = self.df[self.df['rubric_list'].apply(lambda x: len(x) > self.config.criterion)].copy()
            self.df['criterion'] = self.df['rubric_list'].apply(lambda x: x[self.config.criterion])

        self.multiturn = self.config.multiturn_dir is not None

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

    def get_batch_name(self):
        return get_batch_name(
            self.config.dataset,
            self.config.prompt_name,
            self.config.model,
            self.config.reasoning,
            self.config.temperature,
            self.config.iteration,
            self.multiturn,
            self.config.criterion,
            self.config.response_model,
        )

    def get_output_file(self):
        return get_output_file(
            self.config.output_dir,
            self.config.dataset,
            self.config.prompt_name,
            self.config.model,
            self.config.reasoning,
            self.config.temperature,
            self.config.iteration,
            self.multiturn,
            self.config.criterion,
            self.config.response_model,
        )

    def make_prompt(self, row):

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

        def create_message(role, text, add_image=False):
            if self.text_only:
                content = text
            else:
                content = []
                if add_image:
                    content.append({"type": "input_image", "image_url": row['image_url'], "detail": "low"})
                content.append({"type": "output_text" if role == "assistant" else "input_text", "text": text})

            return {"role": role, "content": content}

        prompt = []

        if self.system_prompt is not None:
            prompt.append(create_message("system", self.system_prompt, False))

        if "prompt" in row and self.prompt_text == "<prompt>":
            for message in row["prompt"]:
                prompt.append(create_message(message["role"], message["content"], add_image=False))
        else:
            prompt.append(create_message("user", get_text(self.prompt_text), add_image=not self.text_only))
            if self.multiturn_prompt_text:
                prompt.append(create_message("assistant", row["first_turn_response"]))
                prompt.append(create_message("user", self.multiturn_prompt_text))

        return prompt

    def get_first_turn_results(self, prompt_name):
        output_file = get_output_file(
            self.first_turn_dir,
            self.config.dataset,
            prompt_name,
            self.config.model,
            self.config.reasoning,
            self.config.temperature,
            self.config.iteration,
            multiturn=False,
            criterion=self.config.criterion,
            response_model=self.config.response_model,
        )
        print(f"Getting first-turn responses from {output_file}")

        df = pd.read_csv(output_file)
        return df['output'].values[:len(self.df.index)]

    def process_row(self, index, row):
        self.rate_limiter.wait()
        messages = self.make_prompt(row)

        kwargs = {
            "model": self.config.model,
            "messages": messages,
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.max_output_tokens is not None:
            kwargs["max_tokens"] = self.config.max_output_tokens

        model = self.config.model.lower()
        if self.config.reasoning != "none":
            if model.startswith("openai"):
                kwargs["reasoning_effort"] = self.config.reasoning

            elif "claude" in model or "gemini" in model:
                budget_tokens = int(self.config.reasoning) if self.config.reasoning.isdigit() else 2048
                kwargs["extra_body"] = {"thinking": {"type": "enabled", "budget_tokens": budget_tokens}}
        else:
            if "claude" in model or "gemini" in model:
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                

        max_retries = 5
        for attempt in range(max_retries):
            self.rate_limiter.wait()
            try:
                raw_response = self.client.chat.completions.with_raw_response.create(**kwargs)
                self.rate_limiter.update(raw_response.headers)
                
                completion = raw_response.parse()
                choice = completion.choices[0]
                if choice.message.content is None:
                    print(f"\nRow {index} returned no text ({choice.message.refusal or choice.finish_reason}).")
                return index, choice.message.content
            except RateLimitError as e:
                self.rate_limiter.update(e.response.headers, is_error=True)
                print(f"\n[Rate Limited] Row {index}. Retrying ({attempt+1}/{max_retries})...")
                self.rate_limiter.wait()
                time.sleep(2)
            except APITimeoutError:
                print(f"\n[Timeout] Row {index} timed out. Retrying ({attempt+1}/{max_retries})...")
                time.sleep(2)

        print(f"\n[Failed] Row {index} exhausted all {max_retries} retries.")
        return index, None

    def save_dataframe(self):
        output_file = self.get_output_file()
        with self.file_lock:
            self.df.to_csv(output_file, columns=[self.column_name, 'output'], header=True, index=True)

    def run_evaluations(self):
        output_file = self.get_output_file()
        
        if self.multiturn:
            self.df['first_turn_response'] = self.get_first_turn_results(self.prompts.PROMPT_TO_HOLISTIC[self.config.prompt_name])
        
        if os.path.exists(output_file):
            existing_df = pd.read_csv(output_file, index_col=0)
            if "output" in existing_df.columns:
                self.df["output"] = existing_df["output"]
            else:
                self.df["output"] = None
        else:
            self.df["output"] = None

        pending_indices = self.df[self.df["output"].isna()].index.tolist()
        if self.multiturn:
            missing = [idx for idx in pending_indices if pd.isna(self.df.at[idx, "first_turn_response"])]
            if missing:
                print(f"Skipping {len(missing)} rows without a holistic answer")
                pending_indices = [idx for idx in pending_indices if idx not in missing]

        if not pending_indices:
            print(f"All evaluations already completed in {output_file}")
            return True

        print(f"{len(pending_indices)} queries remaining for {self.get_batch_name()}")

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            future_to_index = {
                executor.submit(self.process_row, idx, self.df.loc[idx]): idx 
                for idx in pending_indices
            }
            
            for future in tqdm(as_completed(future_to_index), total=len(pending_indices), desc="Processing"):
                idx, result = future.result()
                if result is not None:
                    self.df.at[idx, 'output'] = result
                    self.save_dataframe()

        return len(self.df[self.df['output'].isna()]) == 0


def main():
    load_dotenv(verbose=True)

    parser = argparse.ArgumentParser(description="Query LLM Chat API")
    parser.add_argument('dataset', type=str)
    parser.add_argument('output_dir', type=str)
    parser.add_argument('prompt_name', type=str)

    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data_limit', type=int, default=None)
    parser.add_argument('--max_output_tokens', type=int, default=4096)
    parser.add_argument('--reasoning', type=str, default="none")
    parser.add_argument('--temperature', type=float, default=None)
    parser.add_argument('--iteration', type=int, default=None)
    parser.add_argument('--multiturn', type=str, default=None)
    parser.add_argument('--system_prompt', type=str, default=None)
    parser.add_argument('--criterion', type=int, default=None)
    parser.add_argument('--response_file', type=str, default=None, required=False)
    parser.add_argument('--response_model', type=str, default=None, required=False)
    parser.add_argument('--max_workers', type=int, default=10)
    args = parser.parse_args()

    if args.temperature is not None and args.reasoning != "none":
        raise ValueError("Cannot evaluate using reasoning and set model temperature at the same time!")

    df, prompts, text_only, column_name = get_dataset(args.dataset, prompt_name=args.prompt_name, response_file=args.response_file)
    limiter = APIRateLimiter()

    print(
        f"Prompting {args.model} on {args.dataset}"
        f"{' using responses from ' + args.response_file if args.response_file is not None else ''}"
        f" with {args.prompt_name}{' for multiturn responses' if args.multiturn is not None else ''}"
        f"{' and using criterion number ' + str(args.criterion) if args.criterion is not None else ''}"
        f"{' - Iteration: ' + str(args.iteration) if args.iteration is not None else ''}"
    )
    print(f"Evaluating with reasoning level {args.reasoning}")
    if args.temperature is not None:
        print(f"Evaluating with temperature {args.temperature}")

    response_model = args.response_model
    if args.response_file is not None and response_model is None:
        response_model = os.path.splitext(os.path.basename(args.response_file))[0]

    config = ChatConfig(
        dataset=args.dataset,
        output_dir=args.output_dir,
        prompt_name=args.prompt_name,
        model=args.model,
        reasoning=args.reasoning,
        temperature=args.temperature,
        iteration=args.iteration,
        multiturn_dir=args.multiturn,
        data_limit=args.data_limit,
        max_output_tokens=args.max_output_tokens,
        system_prompt_name=args.system_prompt,
        criterion=args.criterion,
        response_model=response_model,
        max_workers=args.max_workers,
    )

    prompter = ChatPrompter(df, config, prompts, text_only, column_name, rate_limiter=limiter)
    prompter.run_evaluations()

if __name__ == '__main__':
    main()