#!/usr/bin/env python3
"""
测试脚本：使用 OpenAI API 对 dataset.json 中的数据进行测试

该脚本会：
1. 读取 dataset.json 中的测试数据
2. 读取 PDF 和 MD 文件内容
3. 对每条测试数据，调用 OpenAI API 判断对错
4. 保存测试结果到 JSON 文件
"""

import json
import os
import base64
import random
import time
from pathlib import Path
from typing import List, Dict, Any
from openai import OpenAI
import dotenv
from datetime import datetime
import logging

# 加载环境变量
dotenv.load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EvalConverter:
    """评估转换器类"""
    
    def __init__(
        self,
        dataset_path: str = "eval/dataset.json",
        pdf_path: str = "eval/20231101-guide.pdf",
        md_path: str = "output/20231101-guide.md",
        output_path: str = "eval/test_results.json"
    ):
        """
        初始化评估转换器
        
        Args:
            dataset_path: 测试数据集路径
            pdf_path: PDF 文件路径
            md_path: Markdown 文件路径
            output_path: 输出结果路径
        """
        self.dataset_path = Path(dataset_path)
        self.pdf_path = Path(pdf_path)
        self.md_path = Path(md_path)
        self.output_path = Path(output_path)
        
        # 初始化 OpenAI 客户端
        api_key = os.getenv('OPENAI_API_KEY')
        base_url = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')
        model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
        
        if not api_key:
            raise ValueError("OPENAI_API_KEY 环境变量未设置")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        
        logger.info(f"使用模型: {model}")
        logger.info(f"API Base URL: {base_url}")
    
    def load_dataset(self) -> List[Dict[str, Any]]:
        """加载测试数据集"""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"数据集文件不存在: {self.dataset_path}")
        
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 打乱数据顺序
        random.shuffle(data)
        
        logger.info(f"加载了 {len(data)} 条测试数据（已打乱顺序）")
        return data
    
    def load_markdown(self) -> str:
        """加载 Markdown 文件内容"""
        if not self.md_path.exists():
            logger.warning(f"Markdown 文件不存在: {self.md_path}，将使用空字符串")
            return ""
        
        with open(self.md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        logger.info(f"加载了 Markdown 文件，长度: {len(content)} 字符")
        return content
    
    def load_pdf_base64(self) -> str:
        """将 PDF 文件转换为 base64 编码"""
        if not self.pdf_path.exists():
            logger.warning(f"PDF 文件不存在: {self.pdf_path}，将返回空字符串")
            return ""
        
        with open(self.pdf_path, 'rb') as f:
            pdf_bytes = f.read()
            pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')
        
        logger.info(f"加载了 PDF 文件，大小: {len(pdf_bytes)} 字节")
        return pdf_base64
    
    def create_evaluation_prompt(self, test_text: str, md_content: str, pdf_base64: str = None) -> List[Dict[str, Any]]:
        """
        创建评估 prompt
        
        Args:
            test_text: 测试文本
            md_content: Markdown 内容
            pdf_base64: PDF 的 base64 编码（可选）
        
        Returns:
            OpenAI API 消息列表
        """
        # 构建系统提示
        system_prompt = """你是一个专业的银行文档评估助手。你的任务是根据提供的银行服务费用指南文档内容，判断给定的陈述是否正确。

重要说明：
- 文档内容主要是以 Markdown 表格格式呈现的银行服务费用信息
- 表格中包含了详细的费用项目、金额、条件等重要信息
- 你需要仔细阅读表格的每一行、每一列，理解表格的结构和内容
- 特别注意表格中的数字、费用金额、服务名称等关键信息

判断规则：
- 仔细对比测试陈述与表格中的具体数据
- 如果陈述与表格中的信息一致（包括费用金额、服务名称、条件等），回答 "true"
- 如果陈述与表格信息不一致、存在偏差，或表格中没有相关信息，回答 "false"
- 请只回答 "true" 或 "false"，不要添加任何其他解释或说明"""
        
        # 限制 Markdown 内容长度以避免超出 token 限制
        # 保留前 10000 个字符（可以根据模型调整）
        # md_truncated = md_content[:10000] if len(md_content) > 10000 else md_content
        # if len(md_content) > 10000:
        #     md_truncated += "\n\n[文档内容已截断...]"
        
        # 构建用户提示
        user_prompt = f"""请根据以下银行服务费用指南文档内容，判断以下陈述是否正确：

=== 文档内容（Markdown 表格格式）===
注意：以下内容是 Markdown 格式的表格，包含了银行服务费用的详细信息。请仔细阅读表格的每一行和每一列，特别关注：
- 服务项目名称
- 费用金额
- 收费条件或说明
- 表格中的具体数值

{md_content}

=== 测试陈述 ===
{test_text}

请仔细对比测试陈述与上述表格中的具体信息，判断陈述是否与表格内容一致。只回答 "true" 或 "false"。"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return messages
    
    def call_openai_api(self, messages: List[Dict[str, Any]], retry_count: int = 3) -> Dict[str, Any]:
        """
        调用 OpenAI API
        
        Args:
            messages: 消息列表
            retry_count: 重试次数
        
        Returns:
            包含响应内容和 token 信息的字典
            {
                "content": "true" 或 "false" 或 "error",
                "prompt_tokens": int,
                "completion_tokens": int,
                "total_tokens": int
            }
        """
        
        for attempt in range(retry_count):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,  # 降低温度以获得更一致的结果
                    max_tokens=50  # 只需要返回 true/false
                )
                
                content = response.choices[0].message.content.strip().lower()
                
                # 提取 token 使用信息
                usage = response.usage
                prompt_tokens = usage.prompt_tokens if usage else 0
                completion_tokens = usage.completion_tokens if usage else 0
                total_tokens = usage.total_tokens if usage else 0
                
                # 解析返回内容，提取 true/false
                parsed_content = None
                if 'true' in content:
                    parsed_content = 'true'
                elif 'false' in content:
                    parsed_content = 'false'
                else:
                    logger.warning(f"无法解析 API 返回内容: {content}，尝试提取...")
                    # 尝试更宽松的匹配
                    if any(word in content for word in ['正确', '对', 'yes', 'correct']):
                        parsed_content = 'true'
                    elif any(word in content for word in ['错误', '错', 'no', 'incorrect', 'wrong']):
                        parsed_content = 'false'
                    else:
                        parsed_content = content
                
                return {
                    "content": parsed_content,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens
                }
                
            except Exception as e:
                if attempt < retry_count - 1:
                    wait_time = (attempt + 1) * 2  # 指数退避
                    logger.warning(f"调用 OpenAI API 时出错 (尝试 {attempt + 1}/{retry_count}): {e}，等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"调用 OpenAI API 失败，已重试 {retry_count} 次: {e}")
                    return {
                        "content": "error",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0
                    }
        
        return {
            "content": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }
    
    def evaluate_single_item(self, item: Dict[str, Any], md_content: str, pdf_base64: str = None) -> Dict[str, Any]:
        """
        评估单个测试项
        
        Args:
            item: 测试项，包含 text 和 label
            md_content: Markdown 内容
            pdf_base64: PDF 的 base64 编码（可选）
        
        Returns:
            评估结果
        """
        # 记录开始时间
        start_time = time.time()
        
        test_text = item['text']
        expected_label = item['label']
        
        # 创建 prompt
        messages = self.create_evaluation_prompt(test_text, md_content, pdf_base64)
        
        # 调用 API
        api_result = self.call_openai_api(messages)
        api_response = api_result["content"]
        prompt_tokens = api_result["prompt_tokens"]
        completion_tokens = api_result["completion_tokens"]
        total_tokens = api_result["total_tokens"]
        
        # 记录结束时间
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        # 判断预测结果
        predicted_label = api_response == 'true' or api_response.startswith('true')
        
        # 判断是否正确
        is_correct = predicted_label == expected_label
        
        result = {
            "test_text": test_text,
            "expected_label": expected_label,
            "predicted_label": predicted_label,
            "api_response": api_response,
            "is_correct": is_correct,
            "elapsed_time": round(elapsed_time, 3),  # 保留3位小数，单位：秒
            "start_time": datetime.fromtimestamp(start_time).isoformat(),
            "end_time": datetime.fromtimestamp(end_time).isoformat(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens
        }
        
        logger.info(f"测试项: {test_text[:50]}... | 预期: {expected_label} | 预测: {predicted_label} | 正确: {is_correct} | 耗时: {elapsed_time:.3f}秒 | Tokens: {total_tokens} (输入: {prompt_tokens}, 输出: {completion_tokens})")
        
        return result
    
    def run_evaluation(self) -> Dict[str, Any]:
        """运行完整评估"""
        # 记录整体评估开始时间
        evaluation_start_time = time.time()
        evaluation_start_datetime = datetime.now()
        
        logger.info("=" * 60)
        logger.info("开始评估")
        logger.info(f"开始时间: {evaluation_start_datetime.isoformat()}")
        logger.info("=" * 60)
        
        # 加载数据
        dataset = self.load_dataset()
        md_content = self.load_markdown()
        pdf_base64 = self.load_pdf_base64() if self.pdf_path.exists() else None
        
        # 评估每个测试项
        results = []
        correct_count = 0
        total_count = len(dataset)
        error_count = 0
        total_elapsed_time = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        
        for i, item in enumerate(dataset, 1):
            logger.info(f"\n处理第 {i}/{total_count} 项...")
            try:
                result = self.evaluate_single_item(item, md_content, pdf_base64)
                results.append(result)
                
                # 累计耗时
                if 'elapsed_time' in result:
                    total_elapsed_time += result['elapsed_time']
                
                # 累计 token 使用量
                if 'prompt_tokens' in result:
                    total_prompt_tokens += result['prompt_tokens']
                if 'completion_tokens' in result:
                    total_completion_tokens += result['completion_tokens']
                if 'total_tokens' in result:
                    total_tokens += result['total_tokens']
                
                if result['is_correct']:
                    correct_count += 1
                elif result['api_response'] == 'error':
                    error_count += 1
            except Exception as e:
                logger.error(f"处理第 {i} 项时出错: {e}")
                error_count += 1
                error_start_time = time.time()
                error_end_time = time.time()
                error_elapsed_time = error_end_time - error_start_time
                results.append({
                    "test_text": item['text'],
                    "expected_label": item['label'],
                    "predicted_label": None,
                    "api_response": "error",
                    "is_correct": False,
                    "error": str(e),
                    "elapsed_time": round(error_elapsed_time, 3),
                    "start_time": datetime.fromtimestamp(error_start_time).isoformat(),
                    "end_time": datetime.fromtimestamp(error_end_time).isoformat(),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                })
                total_elapsed_time += error_elapsed_time
        
        # 记录整体评估结束时间
        evaluation_end_time = time.time()
        evaluation_end_datetime = datetime.now()
        total_evaluation_time = evaluation_end_time - evaluation_start_time
        
        # 计算准确率
        accuracy = correct_count / total_count if total_count > 0 else 0
        avg_time_per_item = total_elapsed_time / total_count if total_count > 0 else 0
        avg_tokens_per_item = total_tokens / total_count if total_count > 0 else 0
        
        # 汇总结果
        summary = {
            "timestamp": evaluation_start_datetime.isoformat(),
            "start_time": evaluation_start_datetime.isoformat(),
            "end_time": evaluation_end_datetime.isoformat(),
            "total_evaluation_time": round(total_evaluation_time, 3),  # 总评估时间（秒）
            "total_items_elapsed_time": round(total_elapsed_time, 3),  # 所有测试项累计耗时（秒）
            "avg_time_per_item": round(avg_time_per_item, 3),  # 平均每个测试项耗时（秒）
            "total_prompt_tokens": total_prompt_tokens,  # 总输入 token 数
            "total_completion_tokens": total_completion_tokens,  # 总输出 token 数
            "total_tokens": total_tokens,  # 总 token 数
            "avg_tokens_per_item": round(avg_tokens_per_item, 1),  # 平均每个测试项 token 数
            "model": self.model,
            "total_items": total_count,
            "correct_count": correct_count,
            "error_count": error_count,
            "accuracy": accuracy,
            "results": results
        }
        
        logger.info("\n" + "=" * 60)
        logger.info("评估完成")
        logger.info(f"结束时间: {evaluation_end_datetime.isoformat()}")
        logger.info(f"总测试项: {total_count}")
        logger.info(f"正确数: {correct_count}")
        logger.info(f"报错数: {error_count}")
        logger.info(f"准确率: {accuracy:.2%}")
        logger.info(f"总评估时间: {total_evaluation_time:.3f}秒")
        logger.info(f"测试项累计耗时: {total_elapsed_time:.3f}秒")
        logger.info(f"平均每个测试项耗时: {avg_time_per_item:.3f}秒")
        logger.info(f"总 Token 使用量: {total_tokens} (输入: {total_prompt_tokens}, 输出: {total_completion_tokens})")
        logger.info(f"平均每个测试项 Token 数: {avg_tokens_per_item:.1f}")
        logger.info("=" * 60)
        
        return summary
    
    def save_results(self, summary: Dict[str, Any]):
        """保存测试结果"""
        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"结果已保存到: {self.output_path}")


def main():
    """主函数"""
    try:
        # 创建评估器
        evaluator = EvalConverter(
            dataset_path="eval/dataset.json",
            pdf_path="eval/20231101-guide.pdf",
            md_path="output/20231101-guide.md",
            output_path="eval/test_results_time.json"
        )
        
        # 运行评估
        summary = evaluator.run_evaluation()
        
        # 保存结果
        evaluator.save_results(summary)
        
        logger.info("✅ 测试脚本执行完成！")
        
    except Exception as e:
        logger.error(f"❌ 测试脚本执行失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

