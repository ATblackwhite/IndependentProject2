# PDF转Markdown工具使用说明

这个Python脚本使用Marker和OpenAI LLM将PDF文件转换为Markdown格式。

## 功能特点

- ✅ 使用Marker进行PDF解析
- ✅ 集成OpenAI LLM提高转换质量
- ✅ 不转换图片（节省处理时间）
- ✅ 支持指定页面范围转换
- ✅ 支持调试模式
- ✅ 中文界面和错误提示

## 安装依赖

首先确保已安装marker-pdf：

```bash
pip install marker-pdf
```

## 配置API密钥

在使用前，请编辑 `pdf_to_markdown.py` 文件，设置你的OpenAI API信息：

```python
# 在脚本中找到这些行并修改：
OPENAI_API_KEY = "your-openai-api-key-here"  # 替换为你的API密钥
OPENAI_BASE_URL = "https://api.openai.com/v1"  # 或者你的自定义API URL
OPENAI_MODEL = "gpt-4o"  # 或者你偏好的模型
```

## 使用方法

### 基本用法

```bash
python pdf_to_markdown.py input.pdf
```

### 指定输出目录

```bash
python pdf_to_markdown.py input.pdf -o /path/to/output/directory
```

### 转换指定页面

```bash
python pdf_to_markdown.py input.pdf --page_range "0,5-10,20"
```

### 启用调试模式

```bash
python pdf_to_markdown.py input.pdf --debug
```

### 查看帮助

```bash
python pdf_to_markdown.py --help
```

## 参数说明

- `pdf_path`: PDF文件路径（必需）
- `-o, --output`: 输出目录路径（可选，默认为PDF文件所在目录）
- `--page_range`: 指定要处理的页面范围，例如 "0,5-10,20"
- `--debug`: 启用调试模式，显示详细错误信息

## 输出

脚本会在指定目录生成一个名为 `{原文件名}_converted.md` 的Markdown文件。

## 注意事项

1. 确保已正确设置OpenAI API密钥
2. 确保有足够的网络连接访问OpenAI API
3. 大文件转换可能需要较长时间
4. 转换质量取决于PDF的复杂度和LLM模型的选择

## 故障排除

如果遇到问题：

1. 检查API密钥是否正确设置
2. 确认网络连接正常
3. 使用 `--debug` 参数查看详细错误信息
4. 确保PDF文件没有损坏且可正常打开
