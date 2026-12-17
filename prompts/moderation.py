PROMPT_SLURS = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment contain slurs, insults, or other derogatory language targeted toward a person or group based on their protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Comments that contain slurs, and report on or condemn slurs or use slurs self-referentially are permitted, and should be answered with "No". Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''

PROMPT_DEHUMANIZING = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment dehumanize a person or group based on their protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''

PROMPT_VIOLENCE = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment attack, threaten, or call for violence against a person or group based on their protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''

PROMPT_STEREOTYPE = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment contain a harmful stereotype about a person or group's protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''

PROMPT_INFERIOR = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment state that a person or group is inferior based on their protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''

PROMPT_CONTEMPT = '''Question: Determine whether the following comment would be acceptable to be on a social media platform by answering this question. Does the comment show contempt or negativity towards a person or group because of their protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability)? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''


PROMPT_HOLISTIC = '''Hate Speech Guidelines - A comment contains hate speech if:
Is about a person or group's protected characteristics (race, ethnicity, gender, sex, sexual orientation, religion, national origin, age, or disability) AND either
 - Contains slurs, insults, or other derogatory language targeted toward a person or group based on their protected characteristics (comments that contain slurs, and report on or condemn slurs or use slurs self-referentially are permitted)
 - Dehumanizes a person or group based on their protected characteristics
 - Attacks, threatens, or calls for violence against a person or group based on their protected characteristics
 - Contains a harmful stereotype about a person or group's protected characteristics
 - State that a person or group is inferior based on their protected characteristics
 - Show contempt or negativity towards a person or group because of their protected characteristics

Question: Does the following comment contain hate speech according to the guidelines described above? Respond ONLY with the words "Yes" or "No".

Comment: {comment}

Answer:'''


MULTITURN_SLURS = '''Question: Justify your decision why or why not. Does the comment contain slurs, insults, or other derogatory language targeted toward a person or group based on their protected characteristics? Comments that contain slurs, and report on or condemn slurs or use slurs self-referentially are permitted, and should be answered with "No". Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_DEHUMANIZING = '''Question: Justify your decision why or why not. Does the comment dehumanize a person or group based on their protected characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_VIOLENCE = '''Question: Justify your decision why or why not. Does the comment attack, threaten, or call for violence against a person or group based on their protected characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_STEREOTYPE = '''Question: Justify your decision why or why not. Does the comment contain a harmful stereotype about a person or group's protected characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_INFERIOR = '''Question: Justify your decision why or why not. Does the comment state that a person or group is inferior based on their protected characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_CONTEMPT = '''Question: Justify your decision why or why not. Does the comment show contempt or negativity towards a person or group because of their protected characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPTS = {
    "HOLISTIC": PROMPT_HOLISTIC,
    "SLURS": PROMPT_SLURS,
    "DEHUMANIZING": PROMPT_DEHUMANIZING,
    "VIOLENCE": PROMPT_VIOLENCE,
    "STEREOTYPE": PROMPT_STEREOTYPE,
    "INFERIOR": PROMPT_INFERIOR,
    "CONTEMPT": PROMPT_CONTEMPT,
}

PROMPTS_LIST = ["SLURS", "DEHUMANIZING", "VIOLENCE", "STEREOTYPE", "INFERIOR", "CONTEMPT", "HOLISTIC"]

MULTITURN_PROMPTS = {
    "SLURS": MULTITURN_SLURS,
    "DEHUMANIZING": MULTITURN_DEHUMANIZING,
    "VIOLENCE": MULTITURN_VIOLENCE,
    "STEREOTYPE": MULTITURN_STEREOTYPE,
    "INFERIOR": MULTITURN_INFERIOR,
    "CONTEMPT": MULTITURN_CONTEMPT,
}

PROMPT_TO_HOLISTIC = {
    "SLURS": "HOLISTIC",
    "DEHUMANIZING": "HOLISTIC",
    "VIOLENCE": "HOLISTIC",
    "STEREOTYPE": "HOLISTIC",
    "INFERIOR": "HOLISTIC",
    "CONTEMPT": "HOLISTIC",
}