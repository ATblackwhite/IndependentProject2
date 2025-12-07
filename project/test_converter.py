import time
import json
import os
from marker.models import create_model_dict
from marker.output import text_from_rendered, convert_if_not_rgb
from marker.settings import settings
from marker.converters.pdf import PdfConverter
from converter.PDFConverter import PDFConverter
from marker.util import classes_to_strings
from marker.renderers.markdown import MarkdownRenderer

# os.environ["HTTP_PROXY"] = "http://127.0.0.1:10808"
# os.environ["HTTPS_PROXY"] = "http://127.0.0.1:10808"


def save_output_with_dir_check(rendered, output_dir: str, fname_base: str):
    """
    重写的保存函数，确保输出目录存在
    参考 marker.output.save_output 函数实现
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取文本内容和扩展名
    text, ext, images = text_from_rendered(rendered)
    text = text.encode(settings.OUTPUT_ENCODING, errors="replace").decode(
        settings.OUTPUT_ENCODING
    )

    # 保存主文件
    with open(
        os.path.join(output_dir, f"{fname_base}.{ext}"),
        "w+",
        encoding=settings.OUTPUT_ENCODING,
    ) as f:
        f.write(text)
    
    # 保存元数据文件
    with open(
        os.path.join(output_dir, f"{fname_base}_meta.json"),
        "w+",
        encoding=settings.OUTPUT_ENCODING,
    ) as f:
        f.write(json.dumps(rendered.metadata, indent=2))

    # 保存图片文件
    for img_name, img in images.items():
        img = convert_if_not_rgb(img)  # RGBA images can't save as JPG
        img.save(os.path.join(output_dir, img_name), settings.OUTPUT_IMAGE_FORMAT)


def test_converter(filepath: str, output_dir: str):
    models = create_model_dict()

    convert_config = {
        "use_llm": True,
        "llm_service": "marker.services.openai.OpenAIService",
        "openai_api_key": os.getenv('OPENAI_API_KEY'),
        "openai_model": os.getenv('OPENAI_MODEL'),
        "openai_base_url": os.getenv('OPENAI_BASE_URL'),
        # "azure_endpoint": os.getenv('AZURE_OPENAI_ENDPOINT'),
        # "azure_api_key": os.getenv('AZURE_OPENAI_API_KEY'),
        # "azure_api_version": os.getenv('AZURE_OPENAI_API_VERSION'),
        # "deployment_name": os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'),
        "extract_images": False,
        "output_format": "markdown",
        "output_dir": output_dir
    } 


    # converter = PdfConverter(
    #     artifact_dict=models,
    #     config=convert_config,
    #     renderer=classes_to_strings([MarkdownRenderer])[0],
    #     llm_service=convert_config["llm_service"]
    # )

    converter = PDFConverter(
        artifact_dict=models,
        config=convert_config,
    )

    rendered = converter(filepath)

    basename = os.path.basename(filepath)
    base_name = os.path.splitext(basename)[0]
    save_output_with_dir_check(rendered, output_dir, base_name)
    return rendered

if __name__ == "__main__":
    test_converter("20231101-guide.pdf", "output")