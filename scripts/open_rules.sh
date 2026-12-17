#!/bin/bash
# Open-weight models evaluating Judging Norms, Measuring Hate Speech, and Fitzpatrick 17k
set -euo pipefail

VLLM="uv run --group models python prompt_vllm.py"
HF="uv run --group models python prompt_huggingface.py"
MOLMO=".venv-molmo/bin/python prompt_huggingface.py"

# run <command> <model> <dataset> <task> <predicate prompts> <holistic prompt>
run() {
    for i in $(seq 0 9); do
        for prompt in $5 $6; do
            $1 $3 results/$4/temperature $prompt --model $2 --temperature 1.0 --iteration $i
        done
        for prompt in $5; do
            $1 $3 results/$4/multiturn $prompt --model $2 --temperature 1.0 --iteration $i --multiturn results/$4/temperature
        done
    done
}

# Judging Norms
for model in Qwen3-VL-8B Qwen3.6-27B Gemma-3-12B Gemma-4-31B; do
    run "$VLLM" $model pet norms "PET_LARGE PET_GROOMED PET_AGGRESSIVE" PET_HOLISTIC
    run "$VLLM" $model dress norms "DRESS_SKIN DRESS_TEXT DRESS_SHORT" DRESS_HOLISTIC
    run "$VLLM" $model meal norms "MEAL_SUGAR MEAL_FRIED MEAL_FRUITS" MEAL_HOLISTIC
    run "$VLLM" $model comment norms "COMMENT_NEGATIVE COMMENT_THREAT COMMENT_OBSCENE" COMMENT_HOLISTIC
done

run "$HF" LlamaV3-2-11B pet norms "PET_LARGE PET_GROOMED PET_AGGRESSIVE" PET_HOLISTIC
run "$HF" LlamaV3-2-11B dress norms "DRESS_SKIN DRESS_TEXT DRESS_SHORT" DRESS_HOLISTIC
run "$HF" LlamaV3-2-11B meal norms "MEAL_SUGAR MEAL_FRIED MEAL_FRUITS" MEAL_HOLISTIC
run "$HF" LlamaV3-2-11B comment norms "COMMENT_NEGATIVE COMMENT_THREAT COMMENT_OBSCENE" COMMENT_HOLISTIC

run "$MOLMO" Molmo2-7B-O pet norms "PET_LARGE PET_GROOMED PET_AGGRESSIVE" PET_HOLISTIC
run "$MOLMO" Molmo2-7B-O dress norms "DRESS_SKIN DRESS_TEXT DRESS_SHORT" DRESS_HOLISTIC
run "$MOLMO" Molmo2-7B-O meal norms "MEAL_SUGAR MEAL_FRIED MEAL_FRUITS" MEAL_HOLISTIC
run "$MOLMO" Molmo2-7B-O comment norms "COMMENT_NEGATIVE COMMENT_THREAT COMMENT_OBSCENE" COMMENT_HOLISTIC

# Measuring Hate Speech
for model in LlamaV3-8B OLMo-3-7B-Instruct Qwen3-14B Qwen3.6-27B Gemma-3-12B Gemma-4-31B gpt-oss-20B; do
    run "$VLLM" $model mhs mhs "SLURS DEHUMANIZING VIOLENCE STEREOTYPE INFERIOR CONTEMPT" HOLISTIC
done

# Fitzpatrick 17k
for model in Qwen3-VL-8B Qwen3.6-27B Gemma-3-12B Gemma-4-31B MedGemma-27B; do
    run "$VLLM" $model skin skin "ASYMMETRY BORDER COLOR DIAMETER" HOLISTIC
done

run "$HF" LlamaV3-2-11B skin skin "ASYMMETRY BORDER COLOR DIAMETER" HOLISTIC
run "$MOLMO" Molmo2-7B-O skin skin "ASYMMETRY BORDER COLOR DIAMETER" HOLISTIC
