def hallucination_label(answer, context):
    if "Not found" in answer:
        return "grounded"
    if any(sentence in context for sentence in answer.split(".")):
        return "grounded"
    return "hallucinated"
