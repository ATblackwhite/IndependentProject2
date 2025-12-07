import json
import os
from typing import Dict

import click

from marker.converters.pdf import PdfConverter
from marker.logger import get_logger
from marker.renderers.chunk import ChunkRenderer
from marker.renderers.html import HTMLRenderer
from marker.renderers.json import JSONRenderer
from marker.renderers.markdown import MarkdownRenderer
from marker.settings import settings
from marker.util import classes_to_strings, strings_to_classes

from converter import PDFConverter

logger = get_logger()


class ConfigParser:
    def __init__(self, cli_options: dict):
        self.cli_options = cli_options

    @staticmethod
    def common_options(fn):
        """为PDFConverter添加通用配置选项"""
        fn = click.option(
            "--output_dir",
            type=click.Path(exists=False),
            required=False,
            default=settings.OUTPUT_DIR,
            help="输出目录",
        )(fn)
        fn = click.option("--debug", "-d", is_flag=True, help="启用调试模式")(fn)
        fn = click.option(
            "--config_json",
            type=str,
            default=None,
            help="包含额外配置的JSON文件路径",
        )(fn)
        fn = click.option(
            "--llm_service",
            type=str,
            default=None,
            help="要使用的LLM服务，应该是完整的导入路径，如marker.services.gemini.GoogleGeminiService",
        )(fn)
        return fn

    def generate_config_dict(self) -> Dict[str, any]:
        """生成配置字典，只包含PDFConverter需要的配置"""
        config = {}
        output_dir = self.cli_options.get("output_dir", settings.OUTPUT_DIR)
        
        for k, v in self.cli_options.items():
            if not v:
                continue

            match k:
                case "debug":
                    config["debug_pdf_images"] = True
                    config["debug_layout_images"] = True
                    config["debug_json"] = True
                    config["debug_data_folder"] = output_dir
                case "config_json":
                    with open(v, "r", encoding="utf-8") as f:
                        config.update(json.load(f))
                case _:
                    config[k] = v

        return config

    def get_llm_service(self):
        """获取LLM服务，仅在use_llm启用时返回"""

        service_cls = self.cli_options.get("llm_service", None)
        if service_cls is None:
            service_cls = "converter.openrouter.OpenRouterService"
        return service_cls

    def get_renderer(self):
        """获取渲染器类"""
        return classes_to_strings([MarkdownRenderer])[0]


    def get_converter_cls(self):
        """获取转换器类"""
        return PDFConverter

    def get_output_folder(self, filepath: str):
        """获取输出文件夹路径"""
        output_dir = self.cli_options.get("output_dir", settings.OUTPUT_DIR)
        fname_base = os.path.splitext(os.path.basename(filepath))[0]
        output_dir = os.path.join(output_dir, fname_base)
        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    def get_base_filename(self, filepath: str):
        """获取基础文件名（不含扩展名）"""
        basename = os.path.basename(filepath)
        return os.path.splitext(basename)[0]
