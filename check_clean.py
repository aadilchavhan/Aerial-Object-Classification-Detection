import json

with open('reports/metrics.json') as f:
    metrics = json.load(f)

print('=== CLEAN TEST SUBSET RESULTS (206 images) ===')
print()

for model in metrics['models']:
    name = model['model_name']
    clean = model['test'].get('clean_subset', {})
    test = model['test']
    cm = test['confusion_matrix']

    print(f'{name}:')
    print(f'  Clean subset size: {clean.get("n_images", "N/A")}')
    print(f'  Clean accuracy: {clean.get("accuracy", "N/A"):.4f}')
    print(f'  Clean drone_recall: {clean.get("drone_recall", "N/A"):.4f}')
    print(f'  Test confusion matrix: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}')
    print(f'  Test errors (FP+FN): {cm[0][1] + cm[1][0]}')
    print()

# Check leaked images - need to see how many of the 9 leaked each model got wrong
# Let's check the predictions CSVs
import pandas as pd

for name in ['custom_cnn', 'mobilenetv2']:
    df = pd.read_csv(f'reports/predictions_{name}.csv')
    print(f'{name} leaked images analysis:')
    # Check if there's a path column
    print(f'  Columns: {df.columns.tolist()}')
    print(f'  Shape: {df.shape}')
    print()