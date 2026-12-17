import argparse
import os
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv

from dataset_loader import get_dataset
from prompt_api import APIRateLimiter, ChatConfig, ChatPrompter
from prompts import norms


@dataclass
class EvalStatus:
    COLORS = {
        "unstarted": "\033[90m",  # grey
        "partial": "\033[33m",    # yellow
        "saved": "\033[32m",  # green
    }
    name: str
    state: str
    detail: str
    prompter: ChatPrompter

    @classmethod
    def color(cls, state):
        return cls.COLORS.get(state, "")
    
    @staticmethod
    def default_color():
        return "\033[0m"


class ChatRunner:
    def __init__(self, prompters):
        self.prompters = prompters

    def get_status(self, prompter: ChatPrompter):
        name = prompter.get_batch_name()
        output_file = prompter.get_output_file()
        total_rows = len(prompter.df)
        
        if not os.path.exists(output_file):
            return EvalStatus(name, "unstarted", "", prompter)
        
        df = pd.read_csv(output_file)
        completed = df['output'].notna().sum() if 'output' in df.columns else 0
        
        if completed >= total_rows:
            return EvalStatus(name, "saved", f"Results saved to {output_file}", prompter)
        else:
            return EvalStatus(name, "partial", f"{completed}/{total_rows} done", prompter)

    @staticmethod
    def print_table(statuses):
        name_width = max([len(status.name) for status in statuses])
        state_width = max(len(status.state) for status in statuses)

        print("\n" + "=" * (name_width + state_width + 20))
        print(f"{'Evaluation Name':<{name_width}}  {'State':<{state_width}}  Details")
        print("-" * (name_width + state_width + 20))
        for status in statuses:
            print(f"{status.name:<{name_width}}  "
                  f"{EvalStatus.color(status.state)}{status.state:<{state_width}}{EvalStatus.default_color()}  "
                  f"{status.detail}")
        print("=" * (name_width + state_width + 20) + "\n")

    def status(self):
        statuses = [self.get_status(p) for p in self.prompters]
        self.print_table(statuses)
        return statuses

    def run(self):
        statuses = [self.get_status(p) for p in self.prompters]
        
        for status in statuses:
            if status.state != "saved":
                print(f"\n--- Starting Evaluation: {status.name} ---")
                status.prompter.run_evaluations()
        
        statuses = [self.get_status(p) for p in self.prompters]

        self.print_table(statuses)

        all_done = all(status.state == "saved" for status in statuses)
        if all_done:
            print("All evaluations are completed and saved!\n")
        else:
            remaining = sum(1 for s in statuses if s.state != "saved")
            print(f"{remaining} evaluations are still pending.\n")


DATASET_CRITERIONS = {
    "rarmed": [0, 16],
    "rarsci": [0, 12],
    "health": [0, 48],
}
SYSTEM_PROMPT_DATASETS = ("rarmed", "rarsci")


def make_prompters(args, dataset, prompt_names, df, prompts, text_only, column_name, limiter, system_prompts=None, num_criterions=None):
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
                config = ChatConfig(
                    dataset=dataset,
                    output_dir=output_dir,
                    model=args.model,
                    reasoning=args.reasoning,
                    temperature=args.temperature,
                    iteration=iteration,
                    multiturn_dir=args.multiturn,
                    data_limit=args.data_limit,
                    max_output_tokens=args.max_output_tokens,
                    max_workers=args.max_workers,
                    response_model=response_model,
                    prompt_name=prompt_name,
                    system_prompt_name=system_prompts[i] if system_prompts else None,
                    criterion=criterion,
                )
                prompters.append(ChatPrompter(df, config, prompts, text_only, column_name, rate_limiter=limiter))

    return prompters


def parse_args():
    parser = argparse.ArgumentParser(description="Run local synchronous chat evaluations")
    parser.add_argument("command", choices=["status", "run"])
    parser.add_argument("dataset", type=str)
    parser.add_argument("output_dir", type=str)

    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data_limit", type=int, default=None)
    parser.add_argument("--max_output_tokens", type=int, default=4096)
    parser.add_argument("--reasoning", type=str, default="none")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--multiturn", type=str, default=None)
    parser.add_argument("--response_file", type=str, default=None, required=False)
    parser.add_argument("--response_model", type=str, default=None, required=False)
    parser.add_argument("--max_workers", type=int, default=10)

    args = parser.parse_args()

    if args.temperature is not None and args.reasoning != "none":
        raise ValueError("Cannot evaluate using reasoning and set model temperature at the same time!")
    if args.iteration is not None and args.iterations is not None:
        raise ValueError("Use either --iteration or --iterations, not both!")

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


def build_prompters(args, limiter):
    if args.dataset == "norms":
        prompters = []
        for dataset, prompt_names in norms.PROMPTS_LIST.items():
            data = get_dataset(dataset, include_url=True, response_file=args.response_file)
            prompters.extend(make_prompters(args, dataset, prompt_names, *data, limiter))
        return prompters

    df, prompts, text_only, column_name = get_dataset(args.dataset, include_url=True, response_file=args.response_file)

    prompt_names = (prompts.PROMPTS_LIST if isinstance(prompts.PROMPTS_LIST, list) else prompts.PROMPTS_LIST[args.dataset])
    sys_prompts = prompts.SYSTEM_PROMPTS_LIST if args.dataset in SYSTEM_PROMPT_DATASETS else None

    return make_prompters(
        args, args.dataset, prompt_names, df, prompts, text_only, column_name, limiter,
        sys_prompts, DATASET_CRITERIONS.get(args.dataset),
    )


def main():
    load_dotenv(verbose=True)
    args = parse_args()

    describe_run(args)
    runner = ChatRunner(build_prompters(args, APIRateLimiter()))

    if args.command == "status":
        runner.status()
    elif args.command == "run":
        runner.run()

if __name__ == '__main__':
    main()