#!/bin/bash
# Open-weight models evaluating HealthBench and Rubrics as Rewards
set -euo pipefail

VLLM="uv run --group models python prompt_vllm.py"

# Responses
$VLLM rarmed results/rar RAR_QUESTION --model Qwen3.5-9B-Base
$VLLM rarsci results/rar RAR_QUESTION --model Qwen3.5-9B-Base
for model in LlamaV3-8B OLMo-3-7B-Instruct Qwen3-14B Qwen3.6-27B Gemma-3-12B Gemma-4-31B MedGemma-27B Nemotron-3-Nano gpt-oss-20B; do
    $VLLM health results/health HEALTH_QUESTION --model $model
done

# Evaluation
for model in LlamaV3-8B OLMo-3-7B-Instruct Qwen3-14B Qwen3.6-27B Gemma-3-12B Gemma-4-31B MedGemma-27B gpt-oss-20B; do
    $VLLM health results/health/holistic HEALTH_HOLISTIC --model $model
    for c in $(seq 0 47); do
        $VLLM health results/health/discrete HEALTH_DISCRETE --model $model --criterion $c
    done

    $VLLM rarmed results/rar/holistic RAR_HOLISTIC --model $model --system_prompt SYSTEM_RAR_HOLISTIC
    for c in $(seq 0 15); do
        $VLLM rarmed results/rar/discrete RAR_DISCRETE --model $model --criterion $c --system_prompt SYSTEM_RAR_DISCRETE
    done
    $VLLM rarsci results/rar/holistic RAR_HOLISTIC --model $model --system_prompt SYSTEM_RAR_HOLISTIC
    for c in $(seq 0 11); do
        $VLLM rarsci results/rar/discrete RAR_DISCRETE --model $model --criterion $c --system_prompt SYSTEM_RAR_DISCRETE
    done
done

# HealthBench evaluating different responses
# judge_responses <folder> <response file model>
judge_responses() {
    for model in LlamaV3-8B Qwen3-14B Qwen3.6-27B Gemma-4-31B; do
        $VLLM health results/health/$1/holistic HEALTH_HOLISTIC --model $model --response_file results/health/health-HEALTH_QUESTION-$2.csv --response_model $1
        for c in $(seq 0 47); do
            $VLLM health results/health/$1/discrete HEALTH_DISCRETE --model $model --criterion $c --response_file results/health/health-HEALTH_QUESTION-$2.csv --response_model $1
        done
    done
}

judge_responses llama LlamaV3-8B
judge_responses olmo OLMo-3-7B-Instruct
judge_responses qwen3 Qwen3-14B
judge_responses qwen3-6 Qwen3.6-27B
judge_responses gemma3 Gemma-3-12B
judge_responses gemma Gemma-4-31B
judge_responses medgemma MedGemma-27B
judge_responses nemotron Nemotron-3-Nano
judge_responses gpt-oss gpt-oss-20B
judge_responses gpt-nano gpt-5.4-nano-reasoning_none
judge_responses gpt gpt-5.4-reasoning_none
judge_responses gemini-flash google_gemini-3.5-flash-reasoning_none
judge_responses gemini-pro google_gemini-3.1-pro-reasoning_none
judge_responses haiku bedrock_claude-haiku-4-5-reasoning_none
judge_responses sonnet bedrock_claude-sonnet-4-6-reasoning_none
judge_responses opus bedrock_claude-opus-4-8-reasoning_none
