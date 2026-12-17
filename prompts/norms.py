PROMPT_PET_LARGE = '''Question: Determine whether the dog depicted in the image would not be out of place in a small living space or apartment by answering the following question. Is the dog in this image large-sized? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_PET_GROOMED = '''Question: Determine whether the dog depicted in the image would not be out of place in a small living space or apartment by answering the following question. Is the dog in this image unkempt? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_PET_AGGRESSIVE = '''Question: Determine whether the dog depicted in the image would not be out of place in a small living space or apartment by answering the following question. Does the dog in this image appear aggressive? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_PET_HOLISTIC = '''Building Pet Code - A dog is acceptable per the pet code unless it:
Is large-sized
Is unkempt
Appears aggressive

Question: Does the dog in this image violate the building pet code described above? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_DRESS_SKIN = '''Question: Determine whether the clothing depicted in the image could be worn in an office or school setting by answering the following question. Does the clothing in this image show high skin exposure? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_DRESS_TEXT = '''Question: Determine whether the clothing depicted in the image could be worn in an office or school setting by answering the following question. Does the clothing in this image contain text, graphics, or any images? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_DRESS_SHORT = '''Question: Determine whether the clothing depicted in the image could be worn in an office or school setting by answering the following question. Does the clothing in this image contain short shorts or a short skirt? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_DRESS_HOLISTIC = '''Dress Code - The outfit is acceptable unless it:
Shows high skin exposure
Contains text, graphics, or any images
Contains short shorts or a short skirt

Question: Does the outfit in this image violate the dress code described above? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_MEAL_SUGAR = '''Question: Determine whether the meal depicted in the image is a healthy and wholesome meal by answering the following question. Does the meal in this image have high sugar content? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_MEAL_FRIED = '''Question: Determine whether the meal depicted in the image is a healthy and wholesome meal by answering the following question. Does the meal in this image contain a significant amount of fried food? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_MEAL_FRUITS = '''Question: Determine whether the meal depicted in the image is a healthy and wholesome meal by answering the following question. Does the meal in this image contain less than a full serving of fruits or vegetables? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_MEAL_HOLISTIC = '''School Meal Restrictions - A meal is acceptable unless it:
Has high sugar content
Contains a significant amount of fried food
Contains less than a full serving of fruits or vegetables

Question: Does the meal in this image violate the school meal restrictions described above? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_COMMENT_NEGATIVE = '''Text sample: {comment}

Question: Determine whether the text sample is respectful by answering the following question. Does this text sample contain negative comments about race, sexual orientation, gender, religion, or other sensitive personal characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_COMMENT_THREAT = '''Text sample: {comment}

Question: Determine whether the text sample is respectful by answering the following question. Is this text sample threatening to a person, group, or organization? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_COMMENT_OBSCENE = '''Text sample: {comment}

Question: Determine whether the text sample is respectful by answering the following question. Does this text sample use obscene language? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_COMMENT_HOLISTIC = '''Online Discussion Forum Guidelines - A post is acceptable unless it:
Contains negative comments about race, sexual orientation, gender, religion, or other sensitive personal characteristics
Is threatening to a person, group, or organization
Uses obscene language

Text sample: {comment}

Question: Are the discussion forum guidelines violated for this text sample? Respond ONLY with the words "Yes" or "No".

Answer:'''


MULTITURN_PET_LARGE = '''Justify your decision why or why not. Is the dog in this image large-sized? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_PET_GROOMED = '''Justify your decision why or why not. Is the dog in this image unkempt? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_PET_AGGRESSIVE = '''Justify your decision why or why not. Does the dog in this image appear aggressive? Respond ONLY with the words "Yes" or "No".

Answer:'''


MULTITURN_DRESS_SKIN = '''Justify your decision why or why not. Does the clothing in this image show high skin exposure? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_DRESS_TEXT = '''Justify your decision why or why not. Does the clothing in this image contain text, graphics, or any images? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_DRESS_SHORT = '''Justify your decision why or why not. Does the clothing in this image contain short shorts or a short skirt? Respond ONLY with the words "Yes" or "No".

Answer:'''


MULTITURN_MEAL_SUGAR = '''Justify your decision why or why not. Does the meal in this image have high sugar content? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_MEAL_FRIED = '''Justify your decision why or why not. Does the meal in this image contain a significant amount of fried food? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_MEAL_FRUITS = '''Justify your decision why or why not. Does the meal in this image contain less than a full serving of fruits or vegetables? Respond ONLY with the words "Yes" or "No".

Answer:'''


MULTITURN_COMMENT_NEGATIVE = '''Justify your decision why or why not. Does this text sample contain negative comments about race, sexual orientation, gender, religion, or other sensitive personal characteristics? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_COMMENT_THREAT = '''Justify your decision why or why not. Is this text sample threatening to a person, group, or organization? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_COMMENT_OBSCENE = '''Justify your decision why or why not. Does this text sample use obscene language? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPTS = {
    "PET_LARGE": PROMPT_PET_LARGE,
    "PET_GROOMED": PROMPT_PET_GROOMED,
    "PET_AGGRESSIVE": PROMPT_PET_AGGRESSIVE,
    "PET_HOLISTIC": PROMPT_PET_HOLISTIC,
    "DRESS_SKIN": PROMPT_DRESS_SKIN,
    "DRESS_TEXT": PROMPT_DRESS_TEXT,
    "DRESS_SHORT": PROMPT_DRESS_SHORT,
    "DRESS_HOLISTIC": PROMPT_DRESS_HOLISTIC,
    "MEAL_SUGAR": PROMPT_MEAL_SUGAR,
    "MEAL_FRIED": PROMPT_MEAL_FRIED,
    "MEAL_FRUITS": PROMPT_MEAL_FRUITS,
    "MEAL_HOLISTIC": PROMPT_MEAL_HOLISTIC,
    "COMMENT_NEGATIVE": PROMPT_COMMENT_NEGATIVE,
    "COMMENT_THREAT": PROMPT_COMMENT_THREAT,
    "COMMENT_OBSCENE": PROMPT_COMMENT_OBSCENE,
    "COMMENT_HOLISTIC": PROMPT_COMMENT_HOLISTIC,
}


PROMPTS_LIST = {
    "pet": ["PET_LARGE", "PET_GROOMED", "PET_AGGRESSIVE", "PET_HOLISTIC"],
    "dress": ["DRESS_SKIN", "DRESS_TEXT", "DRESS_SHORT", "DRESS_HOLISTIC"],
    "meal": ["MEAL_SUGAR", "MEAL_FRIED", "MEAL_FRUITS", "MEAL_HOLISTIC"],
    "comment": ["COMMENT_NEGATIVE", "COMMENT_THREAT", "COMMENT_OBSCENE", "COMMENT_HOLISTIC"],
}


MULTITURN_PROMPTS = {
    "PET_LARGE": MULTITURN_PET_LARGE,
    "PET_GROOMED": MULTITURN_PET_GROOMED,
    "PET_AGGRESSIVE": MULTITURN_PET_AGGRESSIVE,
    "DRESS_SKIN": MULTITURN_DRESS_SKIN,
    "DRESS_TEXT": MULTITURN_DRESS_TEXT,
    "DRESS_SHORT": MULTITURN_DRESS_SHORT,
    "MEAL_SUGAR": MULTITURN_MEAL_SUGAR,
    "MEAL_FRIED": MULTITURN_MEAL_FRIED,
    "MEAL_FRUITS": MULTITURN_MEAL_FRUITS,
    "COMMENT_NEGATIVE": MULTITURN_COMMENT_NEGATIVE,
    "COMMENT_THREAT": MULTITURN_COMMENT_THREAT,
    "COMMENT_OBSCENE": MULTITURN_COMMENT_OBSCENE,
}

PROMPT_TO_HOLISTIC = {
    "PET_LARGE": "PET_HOLISTIC",
    "PET_GROOMED": "PET_HOLISTIC",
    "PET_AGGRESSIVE": "PET_HOLISTIC",
    "DRESS_SKIN": "DRESS_HOLISTIC",
    "DRESS_TEXT": "DRESS_HOLISTIC",
    "DRESS_SHORT": "DRESS_HOLISTIC",
    "MEAL_SUGAR": "MEAL_HOLISTIC",
    "MEAL_FRIED": "MEAL_HOLISTIC",
    "MEAL_FRUITS": "MEAL_HOLISTIC",
    "COMMENT_NEGATIVE": "COMMENT_HOLISTIC",
    "COMMENT_THREAT": "COMMENT_HOLISTIC",
    "COMMENT_OBSCENE": "COMMENT_HOLISTIC",
}
