from pysad.models import RelativeEntropy


def score_streams(streams):
    results = []
    for name, values in streams:
        model = RelativeEntropy(float(values.min()), float(values.max()))
        scores = [float(model.fit_score_partial(value)) for value in values]
        results.append({"stream": name, "records": len(scores), "scores": scores})
    return results
