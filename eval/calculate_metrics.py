import json
import sys
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# 获取文件名（如果提供命令行参数则使用，否则使用默认值）
filename = sys.argv[1] if len(sys.argv) > 1 else 'test_results.json'

# 读取测试结果
with open(filename, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取标签
expected_binary = [1 if r['expected_label'] else 0 for r in data['results']]
predicted_binary = [1 if r['predicted_label'] else 0 for r in data['results']]

# 计算分类指标
precision = precision_score(expected_binary, predicted_binary)
recall = recall_score(expected_binary, predicted_binary)
f1 = f1_score(expected_binary, predicted_binary)
cm = confusion_matrix(expected_binary, predicted_binary)

# 提取混淆矩阵
tn, fp, fn, tp = cm.ravel()

# 更新指标字段（保持accuracy为数字，其他指标作为顶层字段）
data['precision'] = round(precision, 4)
data['recall'] = round(recall, 4)
data['f1_score'] = round(f1, 4)
data['confusion_matrix'] = {
    'true_negative': int(tn),
    'false_positive': int(fp),
    'false_negative': int(fn),
    'true_positive': int(tp)
}

# 保存更新后的文件
with open(filename, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print('指标已成功更新')
print(f'Accuracy: {data["accuracy"]:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1-Score: {f1:.4f}')
print(f'Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}')
