#!/bin/bash
# Generate Gemini and Claude responses to HealthBench
set -euo pipefail

for model in google/gemini-3.5-flash google/gemini-3.1-pro bedrock/claude-haiku-4-5 bedrock/claude-sonnet-4-6 bedrock/claude-opus-4-8; do
    uv run python prompt_api.py health results/health HEALTH_QUESTION --model $model
done
