#!/bin/bash
# GPT-5.4 models evaluating HealthBench and Rubrics as Rewards, and generate responses for HealthBench
set -euo pipefail

# respond <model>: rerun the response prompter every 10 minutes until responses are saved
respond() {
    until uv run python prompt_openai.py health results/health batch/responses-$1 HEALTH_QUESTION --model $1 | grep "All evaluations have already run"; do
        sleep 600
    done
}

# Responses
respond gpt-5.4-nano &
respond gpt-5.4-mini &
respond gpt-5.4 &
wait

# run <arguments>: rerun the batch runner every 10 minutes until all batches are saved
run() {
    until uv run python runner_openai.py run "$@" | grep "All batches are completed and saved"; do
        sleep 600
    done
}

# Evaluation
run health results/health batch/health-gpt-5.4-nano --model gpt-5.4-nano &
run health results/health batch/health-gpt-5.4-mini --model gpt-5.4-mini &
run health results/health batch/health-gpt-5.4 --model gpt-5.4 &
run rarmed results/rar batch/rarmed-gpt-5.4-nano --model gpt-5.4-nano &
run rarmed results/rar batch/rarmed-gpt-5.4-mini --model gpt-5.4-mini &
run rarmed results/rar batch/rarmed-gpt-5.4 --model gpt-5.4 &
run rarsci results/rar batch/rarsci-gpt-5.4-nano --model gpt-5.4-nano &
run rarsci results/rar batch/rarsci-gpt-5.4-mini --model gpt-5.4-mini &
run rarsci results/rar batch/rarsci-gpt-5.4 --model gpt-5.4 &

# judge_responses <folder> <response file model>
judge_responses() {
    run health results/health/$1 batch/$1 --model gpt-5.4-mini --response_file results/health/health-HEALTH_QUESTION-$2.csv --response_model $1
}

judge_responses llama LlamaV3-8B &
judge_responses olmo OLMo-3-7B-Instruct &
judge_responses qwen3 Qwen3-14B &
judge_responses qwen3-6 Qwen3.6-27B &
judge_responses gemma3 Gemma-3-12B &
judge_responses gemma Gemma-4-31B &
judge_responses medgemma MedGemma-27B &
judge_responses nemotron Nemotron-3-Nano &
judge_responses gpt-oss gpt-oss-20B &
judge_responses gpt-nano gpt-5.4-nano-reasoning_none &
judge_responses gpt gpt-5.4-reasoning_none &
judge_responses gemini-flash google_gemini-3.5-flash-reasoning_none &
judge_responses gemini-pro google_gemini-3.1-pro-reasoning_none &
judge_responses haiku bedrock_claude-haiku-4-5-reasoning_none &
judge_responses sonnet bedrock_claude-sonnet-4-6-reasoning_none &
judge_responses opus bedrock_claude-opus-4-8-reasoning_none &
wait
