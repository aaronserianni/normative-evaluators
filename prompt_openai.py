import argparse
import glob
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from dataset_loader import get_batch_name, get_dataset, get_output_file


def is_recoverable_expired(batch):
    if batch.status != "expired" or not getattr(batch, 'request_counts', None):
        return False
    total = batch.request_counts.total or 0
    missing = total - (batch.request_counts.completed or 0)
    return missing < total / 2


class AggregateRequestCounts:
    def __init__(self):
        self.completed = 0
        self.total = 0
        self.failed = 0

class AggregateBatch:
    def __init__(self, batches):
        self.batches = batches
        self.id = "[" + ", ".join([b.id for b in batches]) + "]"
        self.request_counts = AggregateRequestCounts()
        
        statuses = {"completed" if is_recoverable_expired(batch) else batch.status for batch in batches}
                
        if any(status in statuses for status in ["failed", "expired", "cancelling", "cancelled"]):
            for status in ["failed", "expired", "cancelling", "cancelled"]:
                if status in statuses:
                    self.status = status
                    break
        elif any(status in statuses for status in ["in_progress", "finalizing", "validating"]):
            for status in ["in_progress", "finalizing", "validating"]:
                if status in statuses:
                    self.status = status
                    break
        elif "submitted" in statuses:
            self.status = "submitted"
        elif statuses == {"completed"}:
            self.status = "completed"
        else:
            self.status = next(iter(statuses)) if statuses else "submitted"
            
        for batch in batches:
            if getattr(batch, 'request_counts', None):
                self.request_counts.completed += (batch.request_counts.completed or 0)
                self.request_counts.total += (batch.request_counts.total or 0)
                self.request_counts.failed += (batch.request_counts.failed or 0)


@dataclass
class BatchConfig:
    dataset: str
    output_dir: str
    batch_dir: str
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


class BatchPrompter:

    MAX_BYTES = 100 * 1024 * 1024

    def __init__(self, df, config, prompts, text_only, column_name):

        self.client = OpenAI()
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
            prompt.append(create_message("developer", self.system_prompt, False))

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

    def make_request_body(self, row):
        body = {
            "model": self.config.model,
            "input": self.make_prompt(row),
            "reasoning": ({"effort": self.config.reasoning, "summary": "auto"} if self.config.reasoning != "none" else {"effort": "none"}),
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_output_tokens,
        }
        return {k: v for k, v in body.items() if v is not None}

    def make_batch_files(self):
        os.makedirs(os.path.join(self.config.batch_dir, 'files'), exist_ok=True)
        base_filename = os.path.join(self.config.batch_dir, 'files', self.get_batch_name())

        existing_chunks = sorted(glob.glob(f"{base_filename}.*.jsonl"))

        if not existing_chunks and not os.path.isfile(f"{base_filename}.jsonl"):
            if self.multiturn:
                self.df['first_turn_response'] = self.get_first_turn_results(self.prompts.PROMPT_TO_HOLISTIC[self.config.prompt_name])

            tasks = []
            for index, (_, row) in enumerate(self.df.iterrows()):
                task = {
                    "custom_id": str(index + 1),
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": self.make_request_body(row)
                }

                tasks.append(task)
            
            chunks = []
            current_chunk = []
            current_bytes = 0

            for task in tasks:
                task_str = json.dumps(task) + '\n'
                task_bytes = len(task_str.encode('utf-8'))
                
                if current_bytes + task_bytes > self.MAX_BYTES and current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_bytes = 0
                
                current_chunk.append(task)
                current_bytes += task_bytes
            
            if current_chunk:
                chunks.append(current_chunk)

            if len(chunks) == 1:
                chunk = chunks[0]
                chunk_filename = f"{base_filename}.jsonl"
                with open(chunk_filename, 'w') as batch_file:
                    batch_file.writelines(json.dumps(obj) + '\n' for obj in chunk)
                existing_chunks = [chunk_filename]
            else:
                for i, chunk in enumerate(chunks):
                    chunk_filename = f"{base_filename}.{i + 1}.jsonl"
                    with open(chunk_filename, 'w') as batch_file:
                        batch_file.writelines(json.dumps(obj) + '\n' for obj in chunk)
            
                existing_chunks = sorted(glob.glob(f"{base_filename}.*.jsonl"))
        elif os.path.isfile(f"{base_filename}.jsonl"):
            existing_chunks = [f"{base_filename}.jsonl"]
            
        batch_files = []
        for chunk_filename in existing_chunks:
            with open(chunk_filename, "rb") as f:
                batch_file = self.client.files.create(file=f, purpose="batch")
                batch_files.append(batch_file)

        return batch_files

    def remove_batch_file(self):
        base_filename = os.path.join(self.config.batch_dir, 'files', self.get_batch_name())
        
        filename = base_filename + ".jsonl"
        if os.path.isfile(filename):
            os.remove(filename)
            
        for filename in glob.glob(f"{base_filename}.*.jsonl"):
            os.remove(filename)


    def create_batch(self, batch_file):
        batch = self.client.batches.create(
            input_file_id=batch_file.id,
            endpoint="/v1/responses",
            completion_window="24h"
        )

        self.save_batch_id(batch.id)

        return batch

    def get_batch(self):
        batch_ids = self.get_batch_id()

        if batch_ids is None:
            print("Batch has not yet been created!")
            return None
        else:
            batches = [self.client.batches.retrieve(batch_id) for batch_id in batch_ids]

        return AggregateBatch(batches)

    def retry_missing_requests(self, missing_ids, filename):
        missing_results = []

        if self.multiturn:
            self.df['first_turn_response'] = self.get_first_turn_results(self.prompts.PROMPT_TO_HOLISTIC[self.config.prompt_name])
        
        for custom_id in sorted(missing_ids, key=int):
            index = int(custom_id) - 1
            row = self.df.iloc[index]
            req_body = self.make_request_body(row)

            max_retries = 3
            for attempt in range(max_retries):
                try:
                    print(f"Retrying custom_id {custom_id} (Attempt {attempt + 1}/{max_retries})")
                    response_body = self.client.post("/responses", cast_to=dict[str, Any], body=req_body)
                    result_obj = {
                        "custom_id": str(custom_id),
                        "response": {
                            "body": response_body
                        }
                    }
                    missing_results.append(result_obj)

                    with open(filename, 'a') as file:
                        file.write(json.dumps(result_obj) + '\n')
                    
                    break
                except Exception as e:
                    print(f"Retry attempt {attempt + 1} failed for custom_id {custom_id}: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(2)
            else:
                raise RuntimeError(f"Failed to retrieve result for custom_id {custom_id} after {max_retries} attempts.")
        
        return missing_results

    def get_batch_results(self):
        aggregate_batch = self.get_batch()
        if not aggregate_batch: 
            return None

        if aggregate_batch.status == "completed":
            os.makedirs(os.path.join(self.config.batch_dir, 'results'), exist_ok=True)
            filename = os.path.join(self.config.batch_dir, 'results', self.get_batch_name() + ".jsonl")

            if not os.path.isfile(filename):
                with open(filename, 'wb') as outfile:
                    for batch in aggregate_batch.batches:
                        if getattr(batch, 'output_file_id', None):
                            file_response = self.client.files.content(batch.output_file_id)
                            outfile.write(file_response.content)

            results = []
            with open(filename, 'r') as file:
                for line in file:
                    json_object = json.loads(line.strip())
                    results.append(json_object)

            expected_ids = {str(i + 1) for i in range(len(self.df.index))}
            retrieved_ids = {res['custom_id'] for res in results}
            missing_ids = expected_ids - retrieved_ids
            
            if missing_ids:
                print(f"Batch completed but {len(missing_ids)} requests failed. Retrying synchronously")

                for batch in aggregate_batch.batches:
                    if getattr(batch, 'error_file_id', None):
                        file_response = self.client.files.content(batch.error_file_id)
                        os.makedirs(os.path.join(self.config.batch_dir, 'errors'), exist_ok=True)
                        error_filename = os.path.join(self.config.batch_dir, 'errors', batch.error_file_id + ".jsonl")
                        print(f"Writing error file to {error_filename}")
                        with open(error_filename, 'wb') as error_file:
                            error_file.write(file_response.content)

                missing_results = self.retry_missing_requests(missing_ids, filename)
                results.extend(missing_results)

            return results
        elif aggregate_batch.status == "failed":
            for batch in aggregate_batch.batches:
                if getattr(batch, 'error_file_id', None):
                    file_response = self.client.files.content(batch.error_file_id)
                    os.makedirs(os.path.join(self.config.batch_dir, 'errors'), exist_ok=True)
                    error_filename = os.path.join(self.config.batch_dir, 'errors', batch.error_file_id + ".jsonl")
                    print(f"Writing error file to {error_filename}")
                    with open(error_filename, 'wb') as error_file:
                        error_file.write(file_response.content)
        return None

    def save_batch_id(self, batch_ids):
        os.makedirs(self.config.batch_dir, exist_ok=True)
        filename = os.path.join(self.config.batch_dir, "batch_ids.json")

        if os.path.isfile(filename):
            with open(filename, 'r') as file:
                saved_batch_ids = json.load(file)
        else:
            saved_batch_ids = {}

        saved_batch_ids[self.get_batch_name()] = batch_ids

        with open(filename, 'w') as file:
            json.dump(saved_batch_ids, file, sort_keys=True, indent=4)

    def get_batch_id(self):
        os.makedirs(self.config.batch_dir, exist_ok=True)
        filename = os.path.join(self.config.batch_dir, "batch_ids.json")
        if os.path.isfile(filename):
            with open(filename, 'r') as file:
                saved_batch_ids = json.load(file)
            if self.get_batch_name() in saved_batch_ids:
                batch_ids = saved_batch_ids[self.get_batch_name()]
                return batch_ids if isinstance(batch_ids, list) else [batch_ids]
        return None

    def remove_batch_id(self):
        filename = os.path.join(self.config.batch_dir, "batch_ids.json")

        if os.path.isfile(filename):
            with open(filename, 'r') as file:
                batch_ids = json.load(file)

            batch_id = batch_ids.pop(self.get_batch_name(), None)
            
            with open(filename, 'w') as file:
                json.dump(batch_ids, file, sort_keys=True, indent=4)
            
            return batch_id

    def check_results(self):
        output_file = self.get_output_file()
        if not os.path.isfile(output_file):
            return False

        df = pd.read_csv(output_file)
        return len(df.index) == len(self.df.index)

    def get_batch_info(self, results, print_info=True):
        model = results[0]['response']['body']['model']

        input_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        total_tokens = 0
        for result in results:
            input_tokens += result['response']['body']['usage']['input_tokens']
            cached_tokens += result['response']['body']['usage']['input_tokens_details']['cached_tokens']
            output_tokens += result['response']['body']['usage']['output_tokens']
            reasoning_tokens += result['response']['body']['usage']['output_tokens_details']['reasoning_tokens']
            total_tokens += result['response']['body']['usage']['total_tokens']

        if print_info:
            print(f"Prompted batch with {model} using {input_tokens} input tokens, {output_tokens} output tokens, and {total_tokens} total tokens")
            print(f"{cached_tokens} tokens were cached, and used {reasoning_tokens} reasoning tokens")
        
        return input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens

    def get_model_outputs(self, results):
        outputs = []
        for result in results:
            if result['response']['body']['output'][0]['type'] == "reasoning":
                outputs.append((int(result['custom_id']), result['response']['body']['output'][1]['content'][0]['text']))
            else:
                outputs.append((int(result['custom_id']), result['response']['body']['output'][0]['content'][0]['text']))
        outputs.sort()

        return [output[1] for output in outputs]

    def get_model_reasonings(self, results):
        reasonings = []
        for result in results:
            if result['response']['body']['output'][0]['type'] == "reasoning" and len(result['response']['body']['output'][0]['summary']) > 0:
                reasonings.append((int(result['custom_id']), result['response']['body']['output'][0]['summary'][0]['text']))
            else:
                reasonings.append((int(result['custom_id']), ""))
        reasonings.sort()

        return [reasoning[1] for reasoning in reasonings]

    def start_batch(self):
        batch_files = self.make_batch_files()
        batches = [self.create_batch(batch_file) for batch_file in batch_files]
        batch_ids = [batch.id for batch in batches]
        self.save_batch_id(batch_ids)
        return self.get_batch()
    
    def restart_failed_chunks(self):
        aggregate_batch = self.get_batch()
        if not aggregate_batch:
            return False

        new_batch_ids = []
        restarted_any_chunks = False

        for batch in aggregate_batch.batches:
            if batch.status in ["failed", "expired", "cancelled", "cancelling"] and not is_recoverable_expired(batch):
                print(f"Restarting chunk {batch.id} (Status: {batch.status})...")
                
                if getattr(batch, 'error_file_id', None):
                    try:
                        file_response = self.client.files.content(batch.error_file_id)
                        os.makedirs(os.path.join(self.config.batch_dir, 'errors'), exist_ok=True)
                        error_filename = os.path.join(self.config.batch_dir, 'errors', batch.error_file_id + ".jsonl")
                        with open(error_filename, 'wb') as error_file:
                            error_file.write(file_response.content)
                        print(f"Saved error details for {batch.id} to {error_filename}")
                    except Exception as e:
                        print(f"Could not download error file for {batch.id}: {e}")

                new_batch = self.client.batches.create(
                    input_file_id=batch.input_file_id,
                    endpoint="/v1/responses",
                    completion_window="24h"
                )
                new_batch_ids.append(new_batch.id)
                restarted_any_chunks = True
            else:
                new_batch_ids.append(batch.id)

        if restarted_any_chunks:
            self.save_batch_id(new_batch_ids)

        return restarted_any_chunks

    def save_batch_results(self, results):
        output = self.get_model_outputs(results)
        self.df['output'] = output

        if self.config.reasoning != "none":
            reasoning = self.get_model_reasonings(results)
            self.df['reasoning'] = reasoning

        columns = [self.column_name, 'output', 'reasoning'] if self.config.reasoning != "none" else [self.column_name, 'output']
        self.df.to_csv(
            self.get_output_file(),
            columns=columns,
            mode='w',
            header=True,
            index=True,
        )

    def run_batch(self):
        if self.check_results():
            print(f"All evaluations have already run and can be found in {self.get_output_file()}")
            return

        batch_id = self.get_batch_id()

        if batch_id is None:
            batch = self.start_batch()
            print(f"Started processing {batch.id}")
            return

        aggregate_batch = self.get_batch()

        if aggregate_batch.status in ["failed", "expired", "cancelled", "cancelling"]:
            print(f"{aggregate_batch.id} has failed chunks. Attempting to restart only the failed chunks...")
            if self.restart_failed_chunks():
                aggregate_batch = self.get_batch()
        
        print(f"{aggregate_batch.id} is {aggregate_batch.status}")
        print(f"{aggregate_batch.request_counts.completed} of {aggregate_batch.request_counts.total} samples completed, {aggregate_batch.request_counts.failed} failed")

        results = self.get_batch_results()
        if results is not None:
            print(f"The batch has completed! Saving results to {self.get_output_file()}")
            self.get_batch_info(results)
            self.save_batch_results(results)


def main():
    load_dotenv(verbose=True)

    parser = argparse.ArgumentParser(prog='prompt_model', description="Query OpenAI API")
    parser.add_argument('dataset', type=str)
    parser.add_argument('output_dir', type=str)
    parser.add_argument('batch_dir', type=str)
    parser.add_argument('prompt_name', type=str)

    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data_limit', type=int, default=None, required=False)
    parser.add_argument('--max_output_tokens', type=int, default=4096, required=False)
    parser.add_argument('--reasoning', type=str, default="none")
    parser.add_argument('--temperature', type=float, default=None, required=False)
    parser.add_argument('--iteration', type=int, default=None)
    parser.add_argument('--multiturn', type=str, default=None, required=False)
    parser.add_argument('--system_prompt', type=str, default=None, required=False)
    parser.add_argument('--criterion', type=int, default=None, required=False)
    parser.add_argument('--response_file', type=str, default=None, required=False)
    parser.add_argument('--response_model', type=str, default=None, required=False)
    args = parser.parse_args()

    if args.temperature is not None and args.reasoning != "none":
        raise ValueError("Cannot evaluate using reasoning and set model temperature at the same time!")

    df, prompts, text_only, column_name = get_dataset(args.dataset, prompt_name=args.prompt_name, include_url=True, response_file=args.response_file)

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

    config = BatchConfig(
        dataset=args.dataset,
        output_dir=args.output_dir,
        batch_dir=args.batch_dir,
        prompt_name=args.prompt_name,
        model=args.model,
        reasoning=args.reasoning,
        temperature=args.temperature,
        iteration=args.iteration,
        multiturn_dir=args.multiturn,
        data_limit=args.data_limit,
        max_output_tokens=args.max_output_tokens,
        system_prompt_name=args.system_prompt,
        response_model=response_model,
        criterion=args.criterion,
    )

    prompter = BatchPrompter(df, config, prompts, text_only, column_name)
    prompter.run_batch()


if __name__ == '__main__':
    main()
