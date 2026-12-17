import argparse
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from prompt_openai import BatchConfig, BatchPrompter, get_dataset
from prompts import norms


@dataclass
class BatchStatus:
    COLORS = {
        "unstarted": "\033[90m",  # grey
        "submitted": "\033[33m",  # yellow
        "validating": "\033[33m",  # yellow
        "in_progress": "\033[36m",  # cyan
        "finalizing": "\033[36m",  # cyan
        "completed": "\033[32m",  # green
        "saved": "\033[32m",  # green
        "failed": "\033[31m",  # red
        "expired": "\033[31m",  # red
        "cancelling": "\033[33m",  # red
        "cancelled": "\033[31m",  # red
    }

    batch_name: str
    state: str
    detail: str
    prompter: BatchPrompter
    display_state: str = None

    def __post_init__(self):
        if self.display_state is None:
            self.display_state = self.state

    @classmethod
    def color(cls, state):
        return cls.COLORS.get(state, "")

    @staticmethod
    def default_color():
        return "\033[0m"


class BatchRunner:

    def __init__(self, prompters):
        self.prompters = prompters

    def get_batch_status(self, prompter: BatchPrompter):
        name = prompter.get_batch_name()

        if prompter.check_results():
            return BatchStatus(name, "saved", f"Results saved to {prompter.get_output_file()}", prompter)

        batch_id = prompter.get_batch_id()
        if batch_id is None:
            return BatchStatus(name, "unstarted", "", prompter)

        try:
            batch = prompter.get_batch()
        except Exception as e:
            return BatchStatus(name, "failed", str(e), prompter)
        
        base_state = str(batch.status)
        display_state = base_state
        
        if hasattr(batch, 'batches') and len(batch.batches) > 1:
            completed_batches = sum(1 for b in batch.batches if b.status == "completed")
            failed_batches = sum(1 for b in batch.batches if b.status in ["failed", "expired", "cancelled", "cancelling"])
            total_batches = len(batch.batches)
            
            chunk_info = f" ({completed_batches}/{total_batches}"
            if failed_batches > 0:
                chunk_info += f", {failed_batches} failed"
            chunk_info += ")"
            
            display_state = f"{base_state}{chunk_info}"

        detail = f"{batch.request_counts.completed}/{batch.request_counts.total} done, {batch.request_counts.failed} failed"

        return BatchStatus(name, base_state, detail, prompter, display_state)

    def get_all_statuses(self):
        return [self.get_batch_status(prompter) for prompter in self.prompters]

    @staticmethod
    def print_table(statuses):
        name_width = max(len(status.batch_name) for status in statuses)
        state_width = max(len(status.display_state) for status in statuses)

        print("\n" + "=" * (name_width + state_width + 20))
        print(f"{'Batch Name':<{name_width}}  {'State':<{state_width}}  Details")
        print("-" * (name_width + state_width + 20))
        for status in statuses:
            print(f"{status.batch_name:<{name_width}}"
                  f"  {BatchStatus.color(status.state)}{status.display_state:<{state_width}}{BatchStatus.default_color()}"
                  f"  {status.detail}")
        print("=" * (name_width + state_width + 20) + "\n")

    @staticmethod
    def print_tokens(statuses):
        PRICING = {
            "gpt-5.4": {"input": 1.25, "cached": 0.13, "output": 7.50},
            "gpt-5.4-mini": {"input": 0.375, "cached": 0.0375, "output": 2.25},
            "gpt-5.4-nano": {"input": 0.10, "cached": 0.01, "output": 0.625},
        }

        num_saved = 0
        all_input_tokens, all_cached_tokens, all_output_tokens, all_reasoning_tokens, all_total_tokens = 0, 0, 0, 0, 0
        total_cost = 0.0

        for status in statuses:
            if status.state == "saved":
                num_saved += 1
                results = status.prompter.get_batch_results()
                input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens = status.prompter.get_batch_info(results, print_info=False)
                all_input_tokens += input_tokens
                all_cached_tokens += cached_tokens
                all_output_tokens += output_tokens
                all_reasoning_tokens += reasoning_tokens
                all_total_tokens += total_tokens

                model = status.prompter.config.model
                if model in PRICING:
                    rates = PRICING[model]
                    uncached_input = max(0, input_tokens - cached_tokens)
                    batch_cost = (
                        (uncached_input * rates["input"] / 1_000_000)
                        + (cached_tokens * rates["cached"] / 1_000_000)
                        + (output_tokens * rates["output"] / 1_000_000)
                    )
                    total_cost += batch_cost

        if num_saved > 0:
            print(f"{'=' * 40}")
            print(f"  Token Usage ({num_saved} batches)")
            print(f"{'=' * 40}")
            print(f"  Input:     {all_input_tokens:>10,}")
            print(f"  Reasoning: {all_reasoning_tokens:>10,}")
            print(f"  Cached:    {all_cached_tokens:>10,}")
            print(f"  Output:    {all_output_tokens:>10,}")
            print(f"  {'─' * 28}")
            print(f"  Total:     {all_total_tokens:>10,}")

            if total_cost > 0:
                print(f"  {'─'*28}")
                print(f"  Est. Cost: ${total_cost:>9.2f}")
                
            print(f"{'='*40}\n")

    def status(self):
        statuses = self.get_all_statuses()
        self.print_table(statuses)
        self.print_tokens(statuses)
        return statuses

    def run(self, limit=None):
        statuses = self.get_all_statuses()

        active_states = {"submitted", "validating", "in_progress", "finalizing", "cancelling"}
        num_active = sum(1 for status in statuses if status.state in active_states)

        for status in statuses:
            if status.state == "unstarted":
                if limit is not None and num_active >= limit:
                    continue

                print(f"Starting batch for {status.batch_name}")
                status.prompter.start_batch()
                status.state = "submitted"
                status.display_state = "submitted"
                status.detail = "Just submitted"
                num_active += 1
            elif status.state in ["failed", "expired", "cancelled"]:
                if limit is not None and num_active >= limit:
                    continue

                print(f"Restarting failed chunks for {status.batch_name}")
                status.prompter.restart_failed_chunks()
                status.state = "submitted"
                status.display_state = "submitted"
                status.detail = "Failed chunks restarted"
                num_active += 1
            elif status.state == "completed":
                print(f"Saving results for {status.batch_name}")
                results = status.prompter.get_batch_results()
                if results is not None:
                    status.prompter.save_batch_results(results)
                    status.state = "saved"
                    status.display_state = "saved"
                    status.detail = f"Results saved to {status.prompter.get_output_file()}"

        self.print_table(statuses)
        self.print_tokens(statuses)

        all_done = all(status.state == "saved" for status in statuses)
        if all_done:
            print("All batches are completed and saved!\n")
        else:
            remaining = sum(1 for s in statuses if s.state != "saved")
            print(f"{remaining} batches are still pending.\n")
    
    def restart(self, limit=None):
        statuses = self.get_all_statuses()

        active_states = {"submitted", "validating", "in_progress", "finalizing", "cancelling"}
        num_active = sum(1 for status in statuses if status.state in active_states)

        for status in statuses:
            if limit is not None and num_active >= limit:
                    continue

            if status.state in ["failed", "expired", "cancelled"]:
                print(f"Restarting failed chunks for {status.batch_name}")
                status.prompter.restart_failed_chunks()
                status.state = "submitted"
                status.display_state = "submitted"
                status.detail = "Failed chunks restarted"

        self.print_table(statuses)
        self.print_tokens(statuses)

    def clear(self):
        statuses = self.get_all_statuses()

        print()
        for status in statuses:
            if status.state == "failed":
                status.prompter.remove_batch_file()
                batch_id = status.prompter.remove_batch_id()
                print(f"Removed batch_id {batch_id}")
                status.state = "unstarted"
                status.display_state = "unstarted"
                status.detail = ""

        self.print_table(statuses)


DATASET_CRITERIONS = {
    "rarmed": [0, 16],
    "rarsci": [0, 12],
    "health": [0, 48],
}
SYSTEM_PROMPT_DATASETS = ("rarmed", "rarsci")


def make_prompters(args, dataset, prompt_names, df, prompts, text_only, column_name, system_prompts=None, num_criterions=None):
    response_model = args.response_model
    if response_model is None and args.response_file is not None:
        response_model = os.path.splitext(os.path.basename(args.response_file))[0]

    iterations = range(args.iterations) if args.iterations is not None else [args.iteration]

    prompters = []
    for iteration in iterations:
        for i, prompt_name in enumerate(prompt_names):
            if args.multiturn is not None and "HOLISTIC" in prompt_name:
                continue

            criteria = range(num_criterions[i]) if num_criterions and num_criterions[i] > 0 else [None]
            for criterion in criteria:
                output_dir = args.output_dir
                if num_criterions:
                    output_dir = os.path.join(args.output_dir, "holistic" if criterion is None else "discrete")
                config = BatchConfig(
                    dataset=dataset,
                    output_dir=output_dir,
                    batch_dir=args.batch_dir,
                    model=args.model,
                    reasoning=args.reasoning,
                    temperature=args.temperature,
                    iteration=iteration,
                    multiturn_dir=args.multiturn,
                    data_limit=args.data_limit,
                    max_output_tokens=args.max_output_tokens,
                    prompt_name=prompt_name,
                    system_prompt_name=system_prompts[i] if system_prompts else None,
                    criterion=criterion,
                    response_model=response_model,
                )
                prompters.append(BatchPrompter(df, config, prompts, text_only, column_name))

    return prompters


def parse_args():
    parser = argparse.ArgumentParser(prog="prompt_model", description="Query OpenAI API")
    parser.add_argument("command", choices=["status", "run", "restart", "clear"])
    parser.add_argument("dataset", type=str)
    parser.add_argument("output_dir", type=str)
    parser.add_argument("batch_dir", type=str)

    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--active_limit", type=int, default=None, required=False)
    parser.add_argument("--data_limit", type=int, default=None, required=False)
    parser.add_argument("--max_output_tokens", type=int, default=4096, required=False)
    parser.add_argument("--reasoning", type=str, default="none")
    parser.add_argument("--temperature", type=float, default=None, required=False)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--multiturn", type=str, default=None, required=False)
    parser.add_argument("--response_file", type=str, default=None, required=False)
    parser.add_argument("--response_model", type=str, default=None, required=False)
    args = parser.parse_args()

    if args.temperature is not None and args.reasoning != "none":
        raise ValueError("Cannot evaluate using reasoning and set model temperature at the same time!")
    if args.iteration is not None and args.iterations is not None:
        raise ValueError("Cannot evaluate on a single iteration and over multiple iterations at the same time!")

    return args


def describe_run(args):
    parts = [f"Prompting {args.model} using all prompts on {args.dataset}"]

    optional = [
        (args.response_file, f"using responses from {args.response_file}"),
        (args.multiturn, "for multiturn responses"),
        (args.temperature, f"with temperature {args.temperature}"),
        (args.iteration, f"- Iteration {args.iteration}"),
        (args.iterations, f"- Iterations 0 to {args.iterations - 1 if args.iterations else 0}"),
    ]
    parts += [text for value, text in optional if value is not None]
    parts.append(f"\nUsing reasoning level {args.reasoning}")

    print(f"{' '.join(parts)}\n")

def build_prompters(args):
    if args.dataset == "norms":
        prompters = []
        for dataset, prompt_names in norms.PROMPTS_LIST.items():
            data = get_dataset(dataset, include_url=True, response_file=args.response_file)
            prompters.extend(make_prompters(args, dataset, prompt_names, *data))
        return prompters

    df, prompts, text_only, column_name = get_dataset(args.dataset, include_url=True, response_file=args.response_file)

    prompt_names = (prompts.PROMPTS_LIST if isinstance(prompts.PROMPTS_LIST, list) else prompts.PROMPTS_LIST[args.dataset])
    sys_prompts = prompts.SYSTEM_PROMPTS_LIST if args.dataset in SYSTEM_PROMPT_DATASETS else None

    return make_prompters(
        args,
        args.dataset,
        prompt_names,
        df,
        prompts,
        text_only,
        column_name,
        sys_prompts,
        DATASET_CRITERIONS.get(args.dataset),
    )

def main():
    load_dotenv(verbose=True)
    args = parse_args()

    describe_run(args)

    runner = BatchRunner(build_prompters(args))

    if args.command == "status":
        runner.status()
    elif args.command == "run":
        runner.run(limit=args.active_limit)
    elif args.command == "restart":
        runner.restart(limit=args.active_limit)
    elif args.command == "clear":
        runner.clear()


if __name__ == '__main__':
    main()
