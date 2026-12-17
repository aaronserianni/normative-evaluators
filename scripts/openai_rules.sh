#!/bin/bash
# GPT-5.4 models evaluating Judging Norms, Measuring Hate Speech, and Fitzpatrick 17k
set -euo pipefail

# run <arguments>: rerun the batch runner every 10 minutes until all batches are saved
run() {
    until uv run python runner_openai.py run "$@" | grep "All batches are completed and saved"; do
        sleep 600
    done
}

run norms results/norms/temperature batch/norms-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 &
run norms results/norms/temperature batch/norms-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 &
run norms results/norms/temperature batch/norms-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 &
run mhs results/mhs/temperature batch/mhs-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 &
run mhs results/mhs/temperature batch/mhs-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 &
run mhs results/mhs/temperature batch/mhs-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 &
run skin results/skin/temperature batch/skin-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 &
run skin results/skin/temperature batch/skin-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 &
run skin results/skin/temperature batch/skin-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 &
wait

run norms results/norms/multiturn batch/norms-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 --multiturn results/norms/temperature &
run norms results/norms/multiturn batch/norms-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 --multiturn results/norms/temperature &
run norms results/norms/multiturn batch/norms-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 --multiturn results/norms/temperature &
run mhs results/mhs/multiturn batch/mhs-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 --multiturn results/mhs/temperature &
run mhs results/mhs/multiturn batch/mhs-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 --multiturn results/mhs/temperature &
run mhs results/mhs/multiturn batch/mhs-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 --multiturn results/mhs/temperature &
run skin results/skin/multiturn batch/skin-gpt-5.4-nano --model gpt-5.4-nano --temperature 1.0 --iterations 10 --multiturn results/skin/temperature &
run skin results/skin/multiturn batch/skin-gpt-5.4-mini --model gpt-5.4-mini --temperature 1.0 --iterations 10 --multiturn results/skin/temperature &
run skin results/skin/multiturn batch/skin-gpt-5.4 --model gpt-5.4 --temperature 1.0 --iterations 10 --multiturn results/skin/temperature &
wait
