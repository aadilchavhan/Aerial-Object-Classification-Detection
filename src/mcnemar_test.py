"""
McNemar's test for comparing model predictions on the same test set.
Aligns predictions by normalized file path (last 3 parts: split/class/filename).
"""
import json
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple


def normalize_path(path: str) -> str:
    """Normalize path to last 3 parts (split/class/filename) as posix string."""
    p = Path(path)
    return '/'.join(p.parts[-3:])


def load_predictions(csv_path: str) -> Dict[str, Tuple[int, float, int]]:
    """
    Load predictions CSV and return dict mapping normalized_path -> (true_label, probability, predicted_label).
    """
    predictions = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            norm_path = normalize_path(row['path'])
            true_label = int(row['true_label'])
            probability = float(row['probability'])
            predicted_label = int(row['predicted_label'])
            predictions[norm_path] = (true_label, probability, predicted_label)
    return predictions


def mcnemar_test(preds1: Dict, preds2: Dict, model1_name: str, model2_name: str) -> Dict:
    """
    Perform McNemar's exact two-sided binomial test on aligned predictions.

    Returns:
        Dictionary with discordant counts b, c, p-value, and interpretation.
    """
    # Find common paths
    common_paths = set(preds1.keys()) & set(preds2.keys())
    print(f"  Common test images: {len(common_paths)}")

    # Count discordant pairs
    # b = model1 wrong, model2 right
    # c = model1 right, model2 wrong
    b = 0  # model1 wrong, model2 right
    c = 0  # model1 right, model2 wrong
    both_right = 0
    both_wrong = 0

    for path in common_paths:
        true_label1, _, pred1 = preds1[path]
        true_label2, _, pred2 = preds2[path]

        # Sanity check: true labels should match
        if true_label1 != true_label2:
            print(f"  WARNING: True label mismatch for {path}: {true_label1} vs {true_label2}")

        correct1 = (pred1 == true_label1)
        correct2 = (pred2 == true_label2)

        if correct1 and correct2:
            both_right += 1
        elif not correct1 and not correct2:
            both_wrong += 1
        elif not correct1 and correct2:
            b += 1
        elif correct1 and not correct2:
            c += 1

    n = b + c  # total discordant pairs

    # Exact two-sided binomial p-value
    # Under null hypothesis, b ~ Binomial(n, 0.5)
    # p-value = 2 * min(P(X <= b), P(X >= b)) where X ~ Binomial(n, 0.5)
    if n == 0:
        p_value = 1.0
    else:
        # Calculate exact binomial probabilities
        p_lower = 0.0
        p_upper = 0.0
        for k in range(n + 1):
            prob = math.comb(n, k) * (0.5 ** n)
            if k <= b:
                p_lower += prob
            if k >= b:
                p_upper += prob

        p_value = 2 * min(p_lower, p_upper)
        # Cap at 1.0
        p_value = min(p_value, 1.0)

    # Interpretation
    if p_value < 0.05:
        interpretation = f"Statistically significant difference (p={p_value:.6f}). Reject null hypothesis: models have different error rates."
    else:
        interpretation = f"No statistically significant difference (p={p_value:.6f}). Fail to reject null hypothesis: models have similar error rates."

    return {
        'model1': model1_name,
        'model2': model2_name,
        'common_images': len(common_paths),
        'both_correct': both_right,
        'both_wrong': both_wrong,
        'model1_wrong_model2_right': b,
        'model1_right_model2_wrong': c,
        'total_discordant': n,
        'p_value': p_value,
        'interpretation': interpretation,
    }


def main():
    models = [
        'custom_cnn',
        'mobilenetv2',
        'efficientnetb0',
    ]

    # Load all predictions
    all_preds = {}
    for model in models:
        csv_path = f'reports/predictions_{model}.csv'
        all_preds[model] = load_predictions(csv_path)
        print(f"Loaded {len(all_preds[model])} predictions for {model}")

    # Run McNemar's test for each pair
    results = []
    pairs = [
        ('custom_cnn', 'mobilenetv2'),
        ('custom_cnn', 'efficientnetb0'),
        ('mobilenetv2', 'efficientnetb0'),
    ]

    print("\n=== McNemar's Test Results ===\n")
    for m1, m2 in pairs:
        print(f"Comparing {m1} vs {m2}...")
        result = mcnemar_test(all_preds[m1], all_preds[m2], m1, m2)
        results.append(result)

        print(f"  Both correct: {result['both_correct']}")
        print(f"  Both wrong: {result['both_wrong']}")
        print(f"  {m1} wrong, {m2} right (b): {result['model1_wrong_model2_right']}")
        print(f"  {m1} right, {m2} wrong (c): {result['model1_right_model2_wrong']}")
        print(f"  Total discordant (b+c): {result['total_discordant']}")
        print(f"  p-value (exact two-sided): {result['p_value']:.6f}")
        print(f"  {result['interpretation']}")
        print()

    # Save to JSON
    output = {
        'test': 'mcnemar_exact_two_sided',
        'pairs': results,
    }
    with open('reports/mcnemar.json', 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Saved McNemar results to reports/mcnemar.json")


if __name__ == '__main__':
    main()