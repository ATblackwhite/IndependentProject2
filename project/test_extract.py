import extractable as ex
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:10808"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:10808"



input_file = "20231101-guide.pdf"
output_dir = "./outpus"

# Extract tables from a PDF file
ex.extract(input_file=input_file, output_dir=output_dir)