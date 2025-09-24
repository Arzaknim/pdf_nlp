import os
import re
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# ---------------------------
# 1. Cleaning function
# ---------------------------
def clean_text(text: str) -> str:
    """Clean noisy PDF text."""
    text = re.sub(r'\s+', ' ', text)                   # collapse whitespace
    text = re.sub(r'-\s+', '', text)                   # fix hyphenated breaks
    text = re.sub(r'[^\x20-\x7E\n]', '', text)         # remove weird chars
    text = text.replace("\n", " ")                     # normalize newlines
    return text.strip()

# ---------------------------
# 2. Load and split PDFs
# ---------------------------
def load_and_split_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Clean each page
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=500)
    split_docs = splitter.split_documents(docs)
    return split_docs

# ---------------------------
# 3. Local summarizer setup
# ---------------------------
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
llm = HuggingFacePipeline(pipeline=summarizer)

def summarize_pdf(docs):
    chain = load_summarize_chain(llm, chain_type="refine")
    summary = chain.run(docs)
    return summary

# ---------------------------
# 4. Batch process PDFs
# ---------------------------
def process_pdfs(input_folder: str, output_file: str = "pdf_analysis_v2.json"):
    results = []

    for file in os.listdir(input_folder):
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(input_folder, file)
            print(f"Processing {file}...")

            try:
                docs = load_and_split_pdf(pdf_path)
                summary = summarize_pdf(docs)

                results.append({
                    "file": file,
                    "pages": len(docs),
                    "summary": summary
                })
            except Exception as e:
                results.append({
                    "file": file,
                    "error": str(e)
                })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"✅ Analysis saved to {output_file}")


# ---------------------------
# 5. Run it
# ---------------------------
if __name__ == "__main__":
    input_folder = "docs/cde/Crowley-Saul"   # put your PDFs in a folder called "pdfs"
    process_pdfs(input_folder)
