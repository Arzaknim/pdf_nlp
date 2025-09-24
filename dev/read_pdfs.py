import os
import pdfplumber
import json
from transformers import pipeline
import yake

# --- Summarizer model (can be swapped with GPT/OpenAI API if you prefer) ---
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# --- Keyword extractor ---
kw_extractor = yake.KeywordExtractor(top=10, stopwords=None)

def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    return text.strip()

def analyze_pdf(pdf_path):
    text = extract_text_from_pdf(pdf_path)

    # Summarize (truncate if too long)
    chunk = text[:3000]  # transformers have token limits
    summary = summarizer(chunk, max_length=120, min_length=40, do_sample=False)[0]["summary_text"]

    # Keywords
    keywords = [kw for kw, score in kw_extractor.extract_keywords(text)]

    return {
        "file": os.path.basename(pdf_path),
        "summary": summary,
        "keywords": keywords
    }

# --- Batch process all PDFs in folder ---
input_folder = "docs/cde/Crowley-Saul"
output_file = "pdf_analysis.json"

results = []
for file in os.listdir(input_folder):
    if file.lower().endswith(".pdf"):
        pdf_path = os.path.join(input_folder, file)
        print(f"Processing {file}...")
        results.append(analyze_pdf(pdf_path))

# Save results
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print(f"Analysis saved to {output_file}")