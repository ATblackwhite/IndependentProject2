# 评估测试脚本使用说明

## 功能说明

`eval_converter.py` 是一个测试脚本，用于评估 PDF 转 Markdown 的准确性。脚本会：

1. 读取 `dataset.json` 中的测试数据（包含测试语句和预期标签）
2. 读取 PDF 和 Markdown 文件内容
3. 对每条测试数据，调用 OpenAI API 判断测试语句是否正确
4. 将测试结果保存到 JSON 文件

## 环境要求

### 依赖包

确保已安装以下 Python 包：
- `openai` - OpenAI API 客户端
- `python-dotenv` - 环境变量管理

如果使用 marker 项目的环境，这些依赖通常已经包含。

### 环境变量

在项目根目录创建 `.env` 文件，或确保以下环境变量已设置：

```bash
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1  # 可选，默认为 OpenAI 官方 API
OPENAI_MODEL=gpt-4o-mini  # 可选，默认为 gpt-4o-mini
```

## 文件结构

确保以下文件存在：

```
eval/
  ├── dataset.json          # 测试数据集
  ├── 20231101-guide.pdf    # PDF 文件（可选）
  └── eval_converter.py     # 测试脚本

output/
  └── 20231101-guide.md     # Markdown 文件
```

## 使用方法

### 基本使用

在项目根目录运行：

```bash
python eval/eval_converter.py
```

### 自定义路径

如果需要使用不同的文件路径，可以修改脚本中的 `main()` 函数：

```python
evaluator = EvalConverter(
    dataset_path="eval/dataset.json",
    pdf_path="eval/20231101-guide.pdf",
    md_path="output/20231101-guide.md",
    output_path="eval/test_results.json"
)
```

## 输出结果

测试结果会保存到 `eval/test_results.json`，包含：

- `timestamp`: 测试时间戳
- `model`: 使用的模型名称
- `total_items`: 总测试项数
- `correct_count`: 正确预测数
- `error_count`: 错误/失败数
- `accuracy`: 准确率
- `results`: 详细的每项测试结果

### 结果示例

```json
{
  "timestamp": "2024-01-01T12:00:00",
  "model": "gpt-4o-mini",
  "total_items": 43,
  "correct_count": 38,
  "error_count": 0,
  "accuracy": 0.8837,
  "results": [
    {
      "test_text": "For Personal Customers, issue/repurchase a cashier's order need to pay HK$65",
      "expected_label": true,
      "predicted_label": true,
      "api_response": "true",
      "is_correct": true
    },
    ...
  ]
}
```

## 注意事项

1. **API 费用**: 每次运行会调用 OpenAI API，会产生费用。43 条测试数据大约需要 43 次 API 调用。

2. **Token 限制**: 脚本会截断过长的 Markdown 内容（默认前 10000 字符）以避免超出 token 限制。

3. **重试机制**: 脚本包含自动重试机制，如果 API 调用失败会自动重试最多 3 次。

4. **日志输出**: 脚本会输出详细的日志信息，包括每条测试的处理进度和结果。

## 故障排除

### 错误：OPENAI_API_KEY 环境变量未设置

确保已创建 `.env` 文件并设置了 `OPENAI_API_KEY`。

### 错误：文件不存在

检查以下文件是否存在：
- `eval/dataset.json`
- `output/20231101-guide.md`
- `eval/20231101-guide.pdf`（可选）

### API 调用失败

- 检查网络连接
- 确认 API Key 有效
- 检查 API 配额和限制
- 查看日志中的详细错误信息

