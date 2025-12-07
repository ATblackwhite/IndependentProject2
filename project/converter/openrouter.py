import json
import os
import time
from typing import Annotated, List
from dotenv import load_dotenv
import openai
import PIL
from marker.logger import get_logger
from openai import APITimeoutError, RateLimitError
from PIL import Image
from pydantic import BaseModel

from marker.schema.blocks import Block
from marker.services import BaseService

logger = get_logger()

load_dotenv()


class OpenRouterService(BaseService):
    """
    OpenRouter 服务类，用于通过 OpenRouter API 访问各种 LLM 模型。
    OpenRouter 是一个统一的 API 接口，可以访问多种不同的 LLM 模型。
    """
    
    openrouter_base_url: Annotated[
        str, "OpenRouter API 的基础 URL，不要包含尾部斜杠"
    ] = os.getenv("OPENAI_BASE_URL")
    
    openrouter_model: Annotated[
        str, "要使用的模型名称，例如 'anthropic/claude-3.5-sonnet' 或 'openai/gpt-4o'"
    ] = os.getenv("OPENAI_MODEL")
    
    openrouter_api_key: Annotated[
        str, "OpenRouter API 密钥"
    ] = os.getenv("OPENAI_API_KEY")
    
    openrouter_image_format: Annotated[
        str, "图像格式，使用 'png' 以获得更好的兼容性"
    ] = "webp"
    
    # OpenRouter 特定的头部信息
    openrouter_app_name: Annotated[
        str, "应用程序名称，用于 OpenRouter 的 X-Title 头部"
    ] = "Marker"
    
    openrouter_website: Annotated[
        str, "网站 URL，用于 OpenRouter 的 HTTP-Referer 头部"
    ] = "https://github.com/datalab-to/marker"

    def process_images(self, images: List[Image.Image]) -> List[dict]:
        """
        生成发送到 OpenRouter 兼容多模态模型的 base64 编码消息。
        
        Args:
            images: 要包含的 PIL 图像或图像列表
            format: 图像格式；使用 "png" 以获得更好的兼容性
            
        Returns:
            包含 base64 编码图像的 OpenRouter 兼容多模态消息列表
        """
        if isinstance(images, Image.Image):
            images = [images]

        img_fmt = self.openrouter_image_format
        return [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/{};base64,{}".format(
                        img_fmt, self.img_to_base64(img, format=img_fmt)
                    ),
                },
            }
            for img in images
        ]

    def __call__(
        self,
        prompt: str,
        image: PIL.Image.Image | List[PIL.Image.Image] | None,
        block: Block | None,
        response_schema: type[BaseModel],
        max_retries: int | None = None,
        timeout: int | None = None,
    ):
        """
        调用 OpenRouter API 进行推理
        
        Args:
            prompt: 提示文本
            image: 图像或图像列表
            block: 块对象（用于更新元数据）
            response_schema: 响应模式
            max_retries: 最大重试次数
            timeout: 超时时间
            
        Returns:
            解析后的 JSON 响应
        """
        if max_retries is None:
            max_retries = self.max_retries

        if timeout is None:
            timeout = self.timeout

        client = self.get_client()
        image_data = self.format_image_for_llm(image)

        messages = [
            {
                "role": "user",
                "content": [
                    *image_data,
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # print("Calling OpenRouter API...")
        logger.log(0, f"Calling OpenRouter API... {self.openrouter_model}")

        total_tries = max_retries + 1
        for tries in range(1, total_tries + 1):
            try:
                response = client.beta.chat.completions.parse(
                    extra_headers={
                        "X-Title": self.openrouter_app_name,
                        "HTTP-Referer": self.openrouter_website,
                    },
                    model=self.openrouter_model,
                    messages=messages,
                    timeout=timeout,
                    response_format=response_schema,
                )
                response_text = response.choices[0].message.content
                total_tokens = response.usage.total_tokens
                if block:
                    block.update_metadata(
                        llm_tokens_used=total_tokens, llm_request_count=1
                    )
                return json.loads(response_text)
            except (APITimeoutError, RateLimitError) as e:
                # 速率限制超出
                if tries == total_tries:
                    # 最后一次尝试失败，放弃
                    logger.error(
                        f"OpenRouter 速率限制错误: {e}. 达到最大重试次数，放弃。 (尝试 {tries}/{total_tries})",
                    )
                    break
                else:
                    wait_time = tries * self.retry_wait_time
                    logger.warning(
                        f"OpenRouter 速率限制错误: {e}. {wait_time} 秒后重试... (尝试 {tries}/{total_tries})",
                    )
                    time.sleep(wait_time)
            except Exception as e:
                logger.error(f"OpenRouter 推理失败: {e}")
                break

        return {}

    def get_client(self) -> openai.OpenAI:
        """
        获取 OpenRouter 客户端
        
        Returns:
            配置好的 OpenAI 客户端实例
        """
        return openai.OpenAI(
            api_key=self.openrouter_api_key, 
            base_url=self.openrouter_base_url
        )
