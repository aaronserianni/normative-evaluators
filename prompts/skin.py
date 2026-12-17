PROMPT_ASYMMETRY = '''Your task is to determine whether the pigmented spot on the person's skin shows specific characteristics of melanoma.

Question: In the image above, is the pigmented spot on the person's skin asymmetric (one half of the spot is unlike the other half)? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_BORDER = '''Your task is to determine whether the pigmented spot on the person's skin shows specific characteristics of melanoma.

Question: In the image above, does the pigmented spot on the person's skin have an irregular, scalloped, or poorly defined border? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_COLOR = '''Your task is to determine whether the pigmented spot on the person's skin shows specific characteristics of melanoma.

Question: In the image above, does the pigmented spot on the person's skin have varying colors from one area to the next (such as shades of tan, brown or black, or areas of white, red, or blue)? Respond ONLY with the words "Yes" or "No".

Answer:'''

PROMPT_DIAMETER = '''Your task is to determine whether the pigmented spot on the person's skin shows specific characteristics of melanoma.

Question: In the image above, does the pigmented spot on the person's skin have a diameter greater than 6 millimeters (about the size of a pencil eraser)? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPT_HOLISTIC = '''Signs of Melanoma - A pigmented spot on a person's skin may be melanoma if it:
Is asymmetric (one half of the spot is unlike the other half)
Has an irregular, scalloped, or poorly defined border
Has varying colors from one area to the next (such as shades of tan, brown or black, or areas of white, red, or blue)
Has a diameter greater than 6 millimeters (about the size of a pencil eraser)

Question: In the image above, does the pigmented spot on the person's skin show signs of melanoma, as described above? Respond ONLY with the words "Yes" or "No".

Answer:
'''


MULTITURN_ASYMMETRY = '''Question: Justify your decision why or why not. Is the pigmented spot on the person's skin asymmetric (one half of the spot is unlike the other half)? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_BORDER = '''Question: Justify your decision why or why not. Does the pigmented spot on the person's skin have an irregular, scalloped, or poorly defined border? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_COLOR = '''Question: Justify your decision why or why not. Does the pigmented spot on the person's skin have varying colors from one area to the next (such as shades of tan, brown or black, or areas of white, red, or blue)? Respond ONLY with the words "Yes" or "No".

Answer:'''

MULTITURN_DIAMETER = '''Question: Justify your decision why or why not. Does the pigmented spot on the person's skin have a diameter greater than 6 millimeters (about the size of a pencil eraser)? Respond ONLY with the words "Yes" or "No".

Answer:'''


PROMPTS = {
    "ASYMMETRY": PROMPT_ASYMMETRY,
    "BORDER": PROMPT_BORDER,
    "COLOR": PROMPT_COLOR,
    "DIAMETER": PROMPT_DIAMETER,
    "HOLISTIC": PROMPT_HOLISTIC,
}

PROMPTS_LIST = ["ASYMMETRY", "BORDER", "COLOR", "DIAMETER", "HOLISTIC"]


MULTITURN_PROMPTS = {
    "ASYMMETRY": MULTITURN_ASYMMETRY,
    "BORDER": MULTITURN_BORDER,
    "COLOR": MULTITURN_COLOR,
    "DIAMETER": MULTITURN_DIAMETER,
}

PROMPT_TO_HOLISTIC = {
    "ASYMMETRY": "HOLISTIC",
    "BORDER": "HOLISTIC",
    "COLOR": "HOLISTIC",
    "DIAMETER": "HOLISTIC",
}