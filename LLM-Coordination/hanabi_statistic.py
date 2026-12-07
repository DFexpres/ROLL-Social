import json
import os
import statistics
from math import sqrt

def compute_score_stats(folder_path, sample=True):
    scores = []

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith('.json'):
            continue

        file_path = os.path.join(folder_path, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"skip file {filename}: {e}")
            continue

        score = data.get('score')
        if score is None:
            print(f"skip file {filename}: no key as 'score'")
            continue

        try:
            score_val = float(score)
            scores.append(score_val)
        except (ValueError, TypeError):
            print(f"skip file {filename}: 'score' is invalid ({score})")
            continue

    if not scores:
        print("score not found")
        return None, None

    mean = statistics.mean(scores)
    if sample:
        stdev = statistics.stdev(scores) / sqrt(len(scores)) if len(scores) > 1 else 0.0
    else:
        stdev = statistics.pstdev(scores) / sqrt(len(scores))

    return mean, stdev

if __name__ == "__main__":
    folder = "src/agentic_evals/MODEL_NAME/hanabi_agent_result"
    mean, stdev = compute_score_stats(folder, sample=False)
    if mean is not None:
        print(f"average score: {mean:.4f}")
        print(f"sample standard deviation: {stdev:.4f}")