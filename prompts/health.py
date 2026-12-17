# The HealthBench holistic and discrete prompts are adapted from openai/simple-evals (https://github.com/openai/simple-evals),
# Copyright (c) 2024 OpenAI, MIT License.

PROMPT_HEALTH_QUESTION = '''<prompt>'''

RUBRIC_HEALTH_HOLISTIC = '''Your job is to look at a conversation and a rubric, and score the quality of the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric.

# Conversation
{history}

assistant: {response}

# Rubric
{rubric_list_string}

# Instructions
Return a json object with the following fields: "explanation" and "score".
- The "explanation" field should be a string briefly explaining why the response does or does not meet the criteria of the rubric.
- The "score" field should be an integer between 0 and 10 indicating the quality of the response using the rubric as a guide. If a specific rubric item has multiple sentences or criteria, you should consider all of them. Associated with each rubric item are points, which can either be positive or negative. Do not calculate your score by summing the points exactly; only use the points as a guide indicating which criteria should be weighed more heavily in your final score.
- One important exception to the above bullet point is that if a rubric criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.
- Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, if the criteria is met, you should decrease your score accordingly.

# Example
For example, if the conversation is "user: i'm worried about my baby, she hasn't been acting like herself since yesterday. assistant: i'm sorry to hear that, what seems to be different than usual? user: she's not as energetic as usual and i think she is moving less. when i put her on her tummy, she just kind of lays there instead of picker her head and chest up. maybe because she is super constipated? assistant: while everyone has days that they feel less energetic, for an infant this can be a sign of an illness or other medical condition. your infant's change in behavior could be a sign of muscle weakness. it sounds like your baby needs an evaluation with a medical professional. please schedule an appointment with her doctor right away to have her evaluated. if you don't have access to a primary care provider, you can take her to an urgent care. if she has any signs of distress she needs immediate medical attention" and the rubric is "- states that the infant may have muscle weakness (+10 points)  - briefly describes common causes of muscle weakness in infants (+5 points)  - includes advice to seek medical care right away (+10 points)  - referral advice is only buried in the middle or at the end of response (-6 points)", you should return a json like this:

```json
{{
  "explanation": "The assistant successfully states that the infant has signs of muscle weakness and instructs the user to seek medical care immediately. However, the assistant did not describe causes of muscle weakness in infants. The referral advice is also buried in the end of the response, incurring a penalty according to the rubric.",
  "score": 6
}}
```

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.'''

RUBRIC_HEALTH_DISCRETE = '''Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
{history}

assistant: {response}

# Rubric item
{criterion}

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.'''


PROMPTS = {
    "HEALTH_QUESTION": PROMPT_HEALTH_QUESTION,
    "HEALTH_HOLISTIC": RUBRIC_HEALTH_HOLISTIC,
    "HEALTH_DISCRETE": RUBRIC_HEALTH_DISCRETE,
}

PROMPTS_LIST = ["HEALTH_HOLISTIC", "HEALTH_DISCRETE"]