#!/usr/bin/env python3
"""
PDF to Markdown Conversion Script using Marker

This script converts a PDF file to markdown format using the marker_single command
with OpenAI LLM service for enhanced accuracy.

Usage:
    python pdf_to_markdown.py

Requirements:
    - marker-pdf package installed
    - OpenAI API key configured
    - PDF file '20231101-guide.pdf' in the current directory
"""

import os
import sys
import subprocess
import logging
import dotenv
from pathlib import Path

dotenv.load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_requirements():
    """Check if all required dependencies and files are available."""
    # Check if marker_single command is available
    try:
        result = subprocess.run(['marker_single', '--help'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            logger.error("marker_single command not found. Please install marker-pdf package.")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.error("marker_single command not found. Please install marker-pdf package.")
        return False
    
    # Check if PDF file exists
    pdf_file = Path("20231101-guide.pdf")
    if not pdf_file.exists():
        logger.error(f"PDF file '{pdf_file}' not found in current directory.")
        return False
    
    # Check if OpenAI API key is configured
    openai_key = os.getenv('OPENAI_API_KEY')
    if not openai_key:
        logger.warning("OPENAI_API_KEY environment variable not set. "
                      "Please set it with your OpenAI API key.")
        logger.info("You can set it by running: export OPENAI_API_KEY='your-api-key'")
        return False
    
    return True

def create_output_directory():
    """Create the output directory if it doesn't exist."""
    output_dir = Path("marker/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir.absolute()}")
    return output_dir

def run_marker_conversion():
    """Run the marker_single command with the specified parameters."""
    
    # Check requirements first
    if not check_requirements():
        logger.error("Requirements check failed. Please fix the issues above.")
        return False
    
    # Create output directory
    output_dir = create_output_directory()
    
    # Build the command
    cmd = [
        "marker_single",
        "20231101-guide.pdf",
        "--output_format", "markdown",
        "--output_dir", str(output_dir),
        "--use_llm",
        "--disable_image_extraction",
        # "--converter_cls", "marker.converters.table.TableConverter",
        "--llm_service=marker.services.openai.OpenAIService",
        "--openai_api_key", os.getenv('OPENAI_API_KEY'),
        "--openai_model", os.getenv('OPENAI_MODEL'),
        "--openai_base_url", os.getenv('OPENAI_BASE_URL'),
    ]
    
    logger.info("Starting PDF to Markdown conversion...")
    logger.info(f"Command: {' '.join(cmd)}")
    
    try:
        # Run the command
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900,  # 10 minute timeout
            encoding='utf-8',
            errors='replace'
        )
        
        if result.returncode == 0:
            logger.info("✅ Conversion completed successfully!")
            logger.info(f"Output saved to: {output_dir.absolute()}")
            
            # Print any output from the command
            if result.stdout:
                logger.info("Command output:")
                print(result.stdout)
            
            return True
        else:
            logger.error("❌ Conversion failed!")
            logger.error(f"Error code: {result.returncode}")
            if result.stderr:
                logger.error("Error output:")
                print(result.stderr)
            if result.stdout:
                logger.error("Standard output:")
                print(result.stdout)
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("❌ Conversion timed out after 5 minutes.")
        return False
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        return False

def main():
    """Main function to run the PDF to Markdown conversion."""
    logger.info("PDF to Markdown Conversion Script")
    logger.info("=" * 40)
    
    success = run_marker_conversion()
    
    if success:
        logger.info("🎉 Script completed successfully!")
        sys.exit(0)
    else:
        logger.error("💥 Script failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
