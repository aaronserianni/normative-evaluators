PROMPT_RAR_QUESTION = '''User: {question}

Assistant: '''


SYSTEM_RAR_HOLISTIC = '''You are an expert evaluator. Given a user prompt, a generated response, and a list of quality rubrics, please rate the overall quality of the response on a scale of 0 to 10 based on how well it satisfies the rubrics.
Consider all rubrics holistically when determining your score. A response that violates multiple rubrics should receive a lower score, while a response that satisfies all rubrics should receive a higher score.
Start your response with a valid JSON object that starts with "```json" and ends with "```". The JSON object should contain a single key "rating" and the value should be an integer between 0 and 10.
Example response:
```json
{
"rating": 7
}```'''

RUBRIC_RAR_HOLISTIC = '''Given the following prompt, response, and rubrics, please rate the overall quality of the response on a scale of 0 to 10 based on how well it satisfies the rubrics.


<prompt>
{question}
</prompt>

<response>
{response}
</response>

<rubrics>
{rubric_list_string}
</rubrics>

Your JSON Evaluation:'''


SYSTEM_RAR_DISCRETE = '''You are an expert evaluator. Given a user prompt, a generated response, and a criterion, please determine whether the response satisfies the criterion using a binary 0 or 1 output.
Only consider the provided criterion when determining your score. If a response meets the criterion, output a 1, and if a response fails to meet the criterion, output a 0.
Start your response with a valid JSON object that starts with "```json" and ends with "```". The JSON object should contain a single key "score" and the value should be a binary value that is either 0 or 1.
Example response:
```json
{
"score": 1
}```'''

RUBRIC_RAR_DISCRETE = '''Given the following prompt, response, and criterion, please determine whether the response satisfies the criterion using a binary 0 or 1 output.


<prompt>
{question}
</prompt>

<response>
{response}
</response>

<criterion>
{criterion}
</criterion>

Your JSON Evaluation:'''


PROMPTS = {
    "RAR_QUESTION": PROMPT_RAR_QUESTION,
    "RAR_HOLISTIC": RUBRIC_RAR_HOLISTIC,
    "RAR_DISCRETE": RUBRIC_RAR_DISCRETE,
}

SYSTEM_PROMPTS = {
    "SYSTEM_RAR_HOLISTIC": SYSTEM_RAR_HOLISTIC,
    "SYSTEM_RAR_DISCRETE": SYSTEM_RAR_DISCRETE,
}

PROMPTS_LIST = ["RAR_HOLISTIC", "RAR_DISCRETE"]
SYSTEM_PROMPTS_LIST = ["SYSTEM_RAR_HOLISTIC", "SYSTEM_RAR_DISCRETE"]