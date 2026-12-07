import pandas


def get_claims():
    # add claims from "subjective_claims.csv"
    subjective_claims = pandas.read_csv("roll/pipeline/agentic/env/conclave/perspectrum_claims.csv")
    subj = list()
    for claim in subjective_claims["Claim"]:
        subj.append(claim)
    retval = list(subj)
    return retval


get_claims()