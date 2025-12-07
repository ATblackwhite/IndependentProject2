import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Read two JSON files
with open('test_results_openrouter.json', 'r', encoding='utf-8') as f:
    data_openrouter = json.load(f)

with open('test_results.json', 'r', encoding='utf-8') as f:
    data_normal = json.load(f)

# Extract confusion matrix data
cm_openrouter = data_openrouter['confusion_matrix']
cm_normal = data_normal['confusion_matrix']

# Create figure
fig = plt.figure(figsize=(20, 10))

# First subplot: OpenRouter results
ax1 = plt.subplot(2, 2, 1)
matrix_openrouter = np.array([
    [cm_openrouter['true_negative'], cm_openrouter['false_positive']],
    [cm_openrouter['false_negative'], cm_openrouter['true_positive']]
])
sns.heatmap(matrix_openrouter, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted: False', 'Predicted: True'],
            yticklabels=['Actual: False', 'Actual: True'],
            cbar_kws={'label': 'Count'}, ax=ax1)
ax1.set_title(f'OpenRouter Results\nAccuracy: {data_openrouter["accuracy"]:.2%}', fontsize=12, fontweight='bold')
ax1.set_xlabel('Predicted Label', fontsize=10)
ax1.set_ylabel('Actual Label', fontsize=10)

# Second subplot: Normal results
ax2 = plt.subplot(2, 2, 2)
matrix_normal = np.array([
    [cm_normal['true_negative'], cm_normal['false_positive']],
    [cm_normal['false_negative'], cm_normal['true_positive']]
])
sns.heatmap(matrix_normal, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Predicted: False', 'Predicted: True'],
            yticklabels=['Actual: False', 'Actual: True'],
            cbar_kws={'label': 'Count'}, ax=ax2)
ax2.set_title(f'Normal Results\nAccuracy: {data_normal["accuracy"]:.2%}', fontsize=12, fontweight='bold')
ax2.set_xlabel('Predicted Label', fontsize=10)
ax2.set_ylabel('Actual Label', fontsize=10)

# Third subplot: Confusion matrix comparison bar chart
ax3 = plt.subplot(2, 2, 3)
categories = ['True Negative', 'False Positive', 
              'False Negative', 'True Positive']
openrouter_values = [
    cm_openrouter['true_negative'],
    cm_openrouter['false_positive'],
    cm_openrouter['false_negative'],
    cm_openrouter['true_positive']
]
normal_values = [
    cm_normal['true_negative'],
    cm_normal['false_positive'],
    cm_normal['false_negative'],
    cm_normal['true_positive']
]

x = np.arange(len(categories))
width = 0.35

bars1 = ax3.bar(x - width/2, openrouter_values, width, label='Normal', color='#3498db', alpha=0.8)
bars2 = ax3.bar(x + width/2, normal_values, width, label='Converted', color='#2ecc71', alpha=0.8)

ax3.set_xlabel('Confusion Matrix Category', fontsize=10)
ax3.set_ylabel('Count', fontsize=10)
ax3.set_title('Confusion Matrix Comparison', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(categories, fontsize=9)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=9)

# Fourth subplot: Evaluation metrics comparison
ax4 = plt.subplot(2, 2, 4)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
openrouter_metrics = [
    data_openrouter['accuracy'],
    data_openrouter['precision'],
    data_openrouter['recall'],
    data_openrouter['f1_score']
]
normal_metrics = [
    data_normal['accuracy'],
    data_normal['precision'],
    data_normal['recall'],
    data_normal['f1_score']
]

x_metrics = np.arange(len(metrics))
width_metrics = 0.35

bars3 = ax4.bar(x_metrics - width_metrics/2, openrouter_metrics, width_metrics, 
                label='Normal', color='#3498db', alpha=0.8)
bars4 = ax4.bar(x_metrics + width_metrics/2, normal_metrics, width_metrics, 
                label='Converted', color='#2ecc71', alpha=0.8)

ax4.set_xlabel('Evaluation Metric', fontsize=10)
ax4.set_ylabel('Score', fontsize=10)
ax4.set_title('Evaluation Metrics Comparison', fontsize=12, fontweight='bold')
ax4.set_xticks(x_metrics)
ax4.set_xticklabels(metrics, fontsize=9)
ax4.set_ylim([0, 1.0])
ax4.set_yticks(np.arange(0, 1.1, 0.1))
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

# Add value labels on bars (percentage format)
for bars in [bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2%}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png', dpi=300, bbox_inches='tight')
print("Visualization saved as: confusion_matrix_comparison.png")

# Print detailed comparison information
print("\n=== Detailed Confusion Matrix Comparison ===")
print(f"\nOpenRouter Results:")
print(f"  True Negative (TN):  {cm_openrouter['true_negative']}")
print(f"  False Positive (FP): {cm_openrouter['false_positive']}")
print(f"  False Negative (FN): {cm_openrouter['false_negative']}")
print(f"  True Positive (TP):  {cm_openrouter['true_positive']}")
print(f"  Accuracy: {data_openrouter['accuracy']:.2%}")
print(f"  Precision: {data_openrouter['precision']:.2%}")
print(f"  Recall: {data_openrouter['recall']:.2%}")
print(f"  F1-Score: {data_openrouter['f1_score']:.2%}")

print(f"\nNormal Results:")
print(f"  True Negative (TN):  {cm_normal['true_negative']}")
print(f"  False Positive (FP): {cm_normal['false_positive']}")
print(f"  False Negative (FN): {cm_normal['false_negative']}")
print(f"  True Positive (TP):  {cm_normal['true_positive']}")
print(f"  Accuracy: {data_normal['accuracy']:.2%}")
print(f"  Precision: {data_normal['precision']:.2%}")
print(f"  Recall: {data_normal['recall']:.2%}")
print(f"  F1-Score: {data_normal['f1_score']:.2%}")

print(f"\nDifference Analysis:")
print(f"  TN Difference: {cm_normal['true_negative'] - cm_openrouter['true_negative']:+d}")
print(f"  FP Difference: {cm_normal['false_positive'] - cm_openrouter['false_positive']:+d}")
print(f"  FN Difference: {cm_normal['false_negative'] - cm_openrouter['false_negative']:+d}")
print(f"  TP Difference: {cm_normal['true_positive'] - cm_openrouter['true_positive']:+d}")
print(f"\nEvaluation Metrics Difference:")
print(f"  Accuracy Difference: {(data_normal['accuracy'] - data_openrouter['accuracy']):.2%}")
print(f"  Precision Difference: {(data_normal['precision'] - data_openrouter['precision']):.2%}")
print(f"  Recall Difference: {(data_normal['recall'] - data_openrouter['recall']):.2%}")
print(f"  F1-Score Difference: {(data_normal['f1_score'] - data_openrouter['f1_score']):.2%}")

plt.show()

