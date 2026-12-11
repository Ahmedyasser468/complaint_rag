"""
Urgency: zero-shot classification, copied from "zero-shot.ipynb".

Same model, same labels and same hypothesis template as the notebook. Only the backend glue is new
(marked # [backend]): the pipeline is created once on first use and wrapped in a function.
"""
from transformers import pipeline

MODEL_NAME = 'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'
labels = ['low', 'medium', 'high', 'critical']
HYPOTHESIS_TEMPLATE = 'The urgency of this support ticket is {}.'

zs = None                                                              # [backend] created once, on first use


def predict_urgency(text):                                             # [backend] notebook code in a function
    global zs
    if zs is None:
        zs = pipeline('zero-shot-classification', model=MODEL_NAME)
    out = zs(text, candidate_labels=labels, hypothesis_template=HYPOTHESIS_TEMPLATE)
    return {"label": out['labels'][0], "score": round(float(out['scores'][0]), 4)}
