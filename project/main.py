"""
FastMCP quickstart example.

cd to the `examples/snippets/clients` directory and run:
    uv run server fastmcp_quickstart stdio
"""

from pathlib import Path
from mcp.server.fastmcp import FastMCP
import os

from marker.models import create_model_dict
from marker.converters.pdf import PdfConverter
from marker.util import classes_to_strings
from marker.renderers.markdown import MarkdownRenderer
from converter.PDFConverter import PDFConverter


# Create an MCP server
mcp = FastMCP("Demo")


# Add an addition tool
@mcp.tool(
        name='ConvertPDFToMarkdown',
        description='Used to convert PDF files into Markdown format, focusing on extracting and preserving table structures. The input filepath must be a complete absolute file path. If the PDF contains table data, this tool should be invoked to convert it, and the table information should then be read and parsed from the generated Markdown content.'
        )
def ConvertPDFToMarkdown(filepath: str) -> str:
    """
    filepath: PDF file path(should be a full path)
    """
    
    if not filepath:
        raise ValueError("filepath is empty")
    p = Path(filepath)
    if not p.is_absolute():
        raise ValueError(f"filepath must be absolute: {filepath}")
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {filepath}")
    if p.suffix.lower() != ".pdf":
        raise ValueError(f"file not a PDF: {filepath}")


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

    return converter(filepath).markdown


# @mcp.tool()
# def add(a: int, b: int) -> int:
#     """Add two numbers"""
#     return a + b


# # Add a dynamic greeting resource
# @mcp.resource("greeting://{name}")
# def get_greeting(name: str) -> str:
#     """Get a personalized greeting"""
#     return f"Hello, {name}!"


# # Add a prompt
# @mcp.prompt()
# def greet_user(name: str, style: str = "friendly") -> str:
#     """Generate a greeting prompt"""
#     styles = {
#         "friendly": "Please write a warm, friendly greeting",
#         "formal": "Please write a formal, professional greeting",
#         "casual": "Please write a casual, relaxed greeting",
#     }

#     return f"{styles.get(style, styles['friendly'])} for someone named {name}."

if __name__ == "__main__":
    mcp.run(transport='sse')