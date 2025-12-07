#!/usr/bin/env python3
"""
测试脚本：使用 OpenRouter API 对 dataset.json 中的数据进行测试

该脚本会：
1. 读取 dataset.json 中的测试数据
2. 读取 PDF 文件并转换为 base64
3. 对每条测试数据，调用 OpenRouter API 判断对错（仅使用 PDF）
4. 保存测试结果到 JSON 文件
"""

import json
import os
import base64
import random
import time
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional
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


class EvalOpenRouter:
    """使用 OpenRouter API 的评估器类"""
    
    def __init__(
        self,
        dataset_path: str = "eval/dataset.json",
        pdf_path: str = "eval/20231101-guide.pdf",
        output_path: str = "eval/test_results_openrouter.json",
        model: Optional[str] = None,
        pdf_engine: str = "pdf-text"
    ):
        """
        初始化评估器
        
        Args:
            dataset_path: 测试数据集路径
            pdf_path: PDF 文件路径
            output_path: 输出结果路径
            model: OpenRouter 模型名称（如果为 None，从环境变量读取）
            pdf_engine: PDF 处理引擎 ('pdf-text', 'mistral-ocr', 'native')
        """
        self.dataset_path = Path(dataset_path)
        self.pdf_path = Path(pdf_path)
        self.output_path = Path(output_path)
        
        # 初始化 OpenRouter API 配置
        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 环境变量未设置")
        
        self.model = model or os.getenv('OPENAI_MODEL', 'google/gemini-2.0-flash-exp:free')
        self.pdf_engine = pdf_engine
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        
        logger.info(f"使用模型: {self.model}")
        logger.info(f"PDF 处理引擎: {self.pdf_engine}")
    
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
    
    def load_pdf_base64(self) -> str:
        """将 PDF 文件转换为 base64 编码的 data URL"""
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.pdf_path}")
        
        with open(self.pdf_path, 'rb') as f:
            pdf_bytes = f.read()
            pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')
        
        # 创建 data URL
        data_url = f"data:application/pdf;base64,{pdf_base64}"
        
        logger.info(f"加载了 PDF 文件，大小: {len(pdf_bytes)} 字节")
        return data_url
    
    def create_evaluation_prompt(self, test_text: str, pdf_data_url: str) -> Dict[str, Any]:
        """
        创建评估请求体
        
        Args:
            test_text: 测试文本
            pdf_data_url: PDF 的 base64 data URL
        
        Returns:
            OpenRouter API 请求体
        """
        # 构建系统提示
        system_prompt = """你是一个专业的银行文档评估助手。你的任务是根据提供的银行服务费用指南PDF文档内容，判断给定的陈述是否正确。

重要说明：
- 文档内容主要是银行服务费用信息，可能以表格格式呈现
- 表格中包含了详细的费用项目、金额、条件等重要信息
- 你需要仔细阅读文档的每一部分，理解表格的结构和内容
- 特别注意文档中的数字、费用金额、服务名称等关键信息

判断规则：
- 仔细对比测试陈述与文档中的具体数据
- 如果陈述与文档中的信息一致（包括费用金额、服务名称、条件等），回答 "true"
- 如果陈述与文档信息不一致、存在偏差，或文档中没有相关信息，回答 "false"
- 请只回答 "true" 或 "false"，不要添加任何其他解释或说明"""
        
        # 构建用户提示
        user_prompt = f"""请根据以下银行服务费用指南PDF文档内容，判断以下陈述是否正确：

=== 测试陈述 ===
{test_text}

请仔细对比测试陈述与PDF文档中的具体信息，判断陈述是否与文档内容一致。只回答 "true" 或 "false"。"""
        
        # 构建请求体
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_prompt
                        },
                        {
                            "type": "file",
                            "file": {
                                "filename": self.pdf_path.name,
                                "file_data": pdf_data_url
                            }
                        }
                    ]
                }
            ],
            "plugins": [
                {
                    "id": "file-parser",
                    "pdf": {
                        "engine": self.pdf_engine
                    }
                }
            ],
            "temperature": 0.1,  # 降低温度以获得更一致的结果
            "max_tokens": 50  # 只需要返回 true/false
        }
        
        return payload
    
    def call_openrouter_api(self, payload: Dict[str, Any], retry_count: int = 3) -> str:
        """
        调用 OpenRouter API
        
        Args:
            payload: 请求体
            retry_count: 重试次数
        
        Returns:
            API 返回的内容
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com",  # 可选：用于跟踪
            "X-Title": "PDF Evaluation"  # 可选：用于跟踪
        }
        
        for attempt in range(retry_count):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=120  # 设置超时时间
                )
                
                # 检查 HTTP 状态码
                if response.status_code != 200:
                    error_msg = f"HTTP {response.status_code}: {response.text}"
                    logger.warning(f"API 请求失败 (尝试 {attempt + 1}/{retry_count}): {error_msg}")
                    if attempt < retry_count - 1:
                        wait_time = (attempt + 1) * 2
                        time.sleep(wait_time)
                        continue
                    else:
                        return "error"
                
                # 解析响应
                response_data = response.json()
                
                if 'choices' not in response_data or len(response_data['choices']) == 0:
                    logger.warning(f"API 响应格式异常: {response_data}")
                    return "error"
                
                content = response_data['choices'][0]['message']['content'].strip().lower()
                
                # 解析返回内容，提取 true/false
                if 'true' in content:
                    return 'true'
                elif 'false' in content:
                    return 'false'
                else:
                    logger.warning(f"无法解析 API 返回内容: {content}，尝试提取...")
                    # 尝试更宽松的匹配
                    if any(word in content for word in ['正确', '对', 'yes', 'correct']):
                        return 'true'
                    elif any(word in content for word in ['错误', '错', 'no', 'incorrect', 'wrong']):
                        return 'false'
                    return content
                
            except requests.exceptions.Timeout:
                logger.warning(f"API 请求超时 (尝试 {attempt + 1}/{retry_count})")
                if attempt < retry_count - 1:
                    wait_time = (attempt + 1) * 2
                    time.sleep(wait_time)
                else:
                    return "error"
            except Exception as e:
                if attempt < retry_count - 1:
                    wait_time = (attempt + 1) * 2  # 指数退避
                    logger.warning(f"调用 OpenRouter API 时出错 (尝试 {attempt + 1}/{retry_count}): {e}，等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"调用 OpenRouter API 失败，已重试 {retry_count} 次: {e}")
                    return "error"
        
        return "error"
    
    def evaluate_single_item(self, item: Dict[str, Any], pdf_data_url: str) -> Dict[str, Any]:
        """
        评估单个测试项
        
        Args:
            item: 测试项，包含 text 和 label
            pdf_data_url: PDF 的 base64 data URL
        
        Returns:
            评估结果
        """
        # 记录开始时间
        start_time = time.time()
        
        test_text = item['text']
        expected_label = item['label']
        
        # 创建请求体
        payload = self.create_evaluation_prompt(test_text, pdf_data_url)
        
        # 调用 API
        api_response = self.call_openrouter_api(payload)
        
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
            "end_time": datetime.fromtimestamp(end_time).isoformat()
        }
        
        logger.info(f"测试项: {test_text[:50]}... | 预期: {expected_label} | 预测: {predicted_label} | 正确: {is_correct} | 耗时: {elapsed_time:.3f}秒")
        
        return result
    
    def run_evaluation(self) -> Dict[str, Any]:
        """运行完整评估"""
        # 记录整体评估开始时间
        evaluation_start_time = time.time()
        evaluation_start_datetime = datetime.now()
        
        logger.info("=" * 60)
        logger.info("开始评估（使用 OpenRouter API，仅 PDF）")
        logger.info(f"开始时间: {evaluation_start_datetime.isoformat()}")
        logger.info("=" * 60)
        
        # 加载数据
        dataset = self.load_dataset()
        pdf_data_url = self.load_pdf_base64()
        
        # 评估每个测试项
        results = []
        correct_count = 0
        total_count = len(dataset)
        error_count = 0
        total_elapsed_time = 0.0
        
        for i, item in enumerate(dataset, 1):
            logger.info(f"\n处理第 {i}/{total_count} 项...")
            try:
                result = self.evaluate_single_item(item, pdf_data_url)
                results.append(result)
                
                # 累计耗时
                if 'elapsed_time' in result:
                    total_elapsed_time += result['elapsed_time']
                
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
                    "end_time": datetime.fromtimestamp(error_end_time).isoformat()
                })
                total_elapsed_time += error_elapsed_time
        
        # 记录整体评估结束时间
        evaluation_end_time = time.time()
        evaluation_end_datetime = datetime.now()
        total_evaluation_time = evaluation_end_time - evaluation_start_time
        
        # 计算准确率
        accuracy = correct_count / total_count if total_count > 0 else 0
        avg_time_per_item = total_elapsed_time / total_count if total_count > 0 else 0
        
        # 汇总结果
        summary = {
            "timestamp": evaluation_start_datetime.isoformat(),
            "start_time": evaluation_start_datetime.isoformat(),
            "end_time": evaluation_end_datetime.isoformat(),
            "total_evaluation_time": round(total_evaluation_time, 3),  # 总评估时间（秒）
            "total_items_elapsed_time": round(total_elapsed_time, 3),  # 所有测试项累计耗时（秒）
            "avg_time_per_item": round(avg_time_per_item, 3),  # 平均每个测试项耗时（秒）
            "model": self.model,
            "pdf_engine": self.pdf_engine,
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
        evaluator = EvalOpenRouter(
            dataset_path="eval/dataset.json",
            pdf_path="eval/20231101-guide.pdf",
            output_path="eval/test_results_openrouter_time.json",
            model=None,  # 从环境变量读取，或使用默认值
            pdf_engine="native"  # 可选: "pdf-text" (免费), "mistral-ocr" (付费), "native"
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

