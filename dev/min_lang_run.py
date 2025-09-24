from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

import os, json

# ---- Summarizer (local HF model) ----
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
llm = HuggingFacePipeline(pipeline=summarizer)

# ---- Splitter ----
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,   # safe for BART (≈1024 tokens max)
    chunk_overlap=100
)

def process_pdf(path):
    loader = PyPDFLoader(path)
    docs = loader.load()
    split_docs = splitter.split_documents(docs)
    chain = load_summarize_chain(llm, chain_type="map_reduce")
    return chain.run(split_docs)

def batch_process(folder="pdfs", output="summaries.json"):
    results = []
    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            path = os.path.join(folder, file)
            summary = process_pdf(path)
            results.append({"file": file, "summary": summary})
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved results to {output}")


if __name__ == "__main__":
    batch_process("docs/cde/Crowley-Saul")
