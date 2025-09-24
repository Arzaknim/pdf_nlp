import os
import re
import json
import fitz                # PyMuPDF
import torch
from transformers import pipeline, AutoTokenizer
from pdf2image import convert_from_path
import pytesseract
import spacy
nlp = spacy.load("en_core_web_lg")


#TODO: factorize into llm and pdf service, maybe even further

# ---------- CONFIG ----------
# pytesseract didnt work for me any other way, need to swap to linux asap honestly
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
MODEL_NAME = "facebook/bart-large-cnn"
DEVICE = 0 if torch.cuda.is_available() else -1

# Conservative safety margins
TOKEN_MARGIN = 128   # reserve tokens for generation/special tokens
BATCH_REDUCE_MAX = 4 # how many partial summaries to combine per reduction step

# ---------- UTILITIES ----------
# simple text cleaning, could be more robust if needed
def clean_text(text: str) -> str:
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'-\n+', '', text)
    text = re.sub(r'[^\x09\x0A\x0D\x20-\x7E]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def extract_text_from_pdf(path: str):
    doc = fitz.open(path)
    pages_text = []

    # TODO: text read what you can and then OCR the rest (this is probably the main issue here)
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        if txt:
            pages_text.append(txt)
        else:
            # OCR case
            images = convert_from_path(path, first_page=i + 1, last_page=i + 1)
            ocr_text = pytesseract.image_to_string(images[0])
            pages_text.append(ocr_text)
    num_pages = doc.page_count
    doc.close()
    return "\n".join(pages_text), num_pages

def sentence_split(text: str):
    # simple sentence-ish splitter; good enough for chunking
    sents = re.split(r'(?<=[\.\?\!\n])\s+', text)
    return [s.strip() for s in sents if s.strip()]

def chunk_text_by_tokens(text: str, tokenizer, max_tokens: int):
    """
    Token-aware chunker:
    - Splits into sentence-like pieces, accumulates until token budget reached.
    - If a single sentence is longer than max_tokens, forcibly split it by characters.
    """
    sents = sentence_split(text)
    chunks = []
    current = []
    current_tokens = 0

    for sent in sents:
        sent_tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        if sent_tokens >= max_tokens:
            # flush current chunk
            if current:
                chunks.append(" ".join(current).strip())
                current, current_tokens = [], 0
            # force-split the long sentence by characters (heuristic)
            approx_chars = max_tokens * 4
            for i in range(0, len(sent), approx_chars):
                piece = sent[i:i+approx_chars]
                if piece.strip():
                    chunks.append(piece.strip())
            continue

        if current_tokens + sent_tokens <= max_tokens:
            current.append(sent)
            current_tokens += sent_tokens
        else:
            if current:
                chunks.append(" ".join(current).strip())
            current = [sent]
            current_tokens = sent_tokens

    if current:
        chunks.append(" ".join(current).strip())

    return chunks

def summarize_text_chunks(chunks, summarizer,file_name, max_summary_len=150, min_summary_len=40):
    partials = []
    for i, c in enumerate(chunks, 1):
        prompt = f"Summarize the following content from the document '{file_name}':\n\n{c}"
        out = summarizer(prompt,
                         max_length=max_summary_len,
                         min_length=min_summary_len,
                         do_sample=False,
                         truncation=True)[0]["summary_text"]
        partials.append(out.strip())
    return partials

def recursive_reduce(partials, summarizer, tokenizer, max_input_tokens,
                     max_summary_len=200, min_summary_len=60):
    """
    Repeatedly combine partial summaries into batches, summarize each batch,
    and iterate until the combined text is under token limit (or only one summary remains).
    """
    round_num = 1
    while True:
        combined = " ".join(partials)
        comb_tokens = len(tokenizer.encode(combined, add_special_tokens=False))
        # If combined fits, produce final summary (one last summarization) and return
        if comb_tokens <= max_input_tokens - TOKEN_MARGIN:
            final = summarizer(combined,
                               max_length=max_summary_len,
                               min_length=min_summary_len,
                               do_sample=False,
                               truncation=True)[0]["summary_text"]
            return final.strip()

        # Otherwise, we need to reduce in batches
        print(f"  [reduce] Round {round_num}: {len(partials)} partials; combined tokens {comb_tokens} > {max_input_tokens-TOKEN_MARGIN}")
        new_partials = []
        i = 0
        while i < len(partials):
            batch = partials[i:i+BATCH_REDUCE_MAX]
            batch_text = " ".join(batch)
            batch_tok = len(tokenizer.encode(batch_text, add_special_tokens=False))
            # If even a batch is too big, reduce BATCH_REDUCE_MAX until it fits
            if batch_tok > max_input_tokens - TOKEN_MARGIN and len(batch) > 1:
                # try half size
                sub_max = max(1, len(batch)//2)
                batch = partials[i:i+sub_max]
                batch_text = " ".join(batch)
                batch_tok = len(tokenizer.encode(batch_text, add_special_tokens=False))
                # if still too big, we will summarizer forcefully with truncation
            print(f"    -> Summarizing batch {i}..{i+len(batch)-1} tokens={batch_tok}")
            reduced = summarizer(batch_text,
                                 max_length=max_summary_len,
                                 min_length=min_summary_len,
                                 do_sample=False,
                                 truncation=True)[0]["summary_text"]
            new_partials.append(reduced.strip())
            i += len(batch)
        partials = new_partials
        round_num += 1
        # safety: if too many rounds, break to avoid infinite loop
        if round_num > 10:
            # final fallback: return concatenation of partials (trimmed)
            return " ".join(partials)


# this seems good enough, but it could definitely be replaced with something more accurate
def ner_entities(text):
    doc = nlp(text)
    entities = {"dates": [], "people": [], "organizations": [], "countries": []}
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            entities["people"].append(ent.text)
        elif ent.label_ == "ORG":
            entities["organizations"].append(ent.text)
        elif ent.label_ == "GPE":
            entities["countries"].append(ent.text)
        elif ent.label_ == "DATE":
            entities["dates"].append(ent.text)
    return entities


# ---------- MAIN ----------
def summarize_docs(PDF_FOLDER, OUTPUT_FILE):
    print(f"Loading model {MODEL_NAME} on device {DEVICE}...")
    summarizer = pipeline("summarization", model=MODEL_NAME, device=DEVICE)
    classifier = pipeline("text2text-generation", model="google/flan-t5-large", device=DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # Determine a reliable model token limit
    model_max = getattr(tokenizer, "model_max_length", None)
    if model_max is None or model_max <= 0 or model_max > 100000:
        model_max = 1024  # safe default for many summarizers (e.g., BART)
    max_input_tokens = int(model_max * 0.9)  # be conservative
    chunk_token_limit = max(64, max_input_tokens - TOKEN_MARGIN)  # how many tokens we allow per chunk
    print(f"  model_max={model_max}, using max_input_tokens={max_input_tokens}, chunk_token_limit={chunk_token_limit}")

    results = []

    for root, dirs, files in sorted(os.walk(PDF_FOLDER)):
        for fname in files:
            if not fname.lower().endswith(".pdf"):
                continue
            path = os.path.join(root, fname)

            print(f"\nProcessing: {fname}")
            raw, num_pages = extract_text_from_pdf(path)
            if not raw.strip():
                results.append({"file": fname, "summary": "no text extracted"})
                continue

            # count paragraphs \n\n
            num_paragraphs = raw.count("\n\n")
            cleaned = clean_text(raw)

            num_words = cleaned.split()

            # 0) Named entity extraction
            entities = ner_entities(cleaned)
            print(f" - Found {len(entities['people'])} people, {len(entities['organizations'])} organizations, {len(entities['countries'])} countries, {len(entities['dates'])} dates")
            # 1) Token-aware chunking
            chunks = chunk_text_by_tokens(cleaned, tokenizer, max_tokens=chunk_token_limit)
            print(f" - Created {len(chunks)} token-safe chunks")

            # 2) Summarize chunks
            partials = summarize_text_chunks(chunks, summarizer, file_name=fname, max_summary_len=150, min_summary_len=50)
            print(f" - Got {len(partials)} partial summaries")

            # 3) Recursively reduce partials to final summary
            final_summary = recursive_reduce(partials, summarizer, tokenizer, max_input_tokens,
                                             max_summary_len=250, min_summary_len=200)

            # 4) Classify
            result = classifier(f"What type of document is this, with name {fname}?\n\n{final_summary}", max_length=50)

            results.append({
                "file": os.path.join(root, fname),
                "type": result[0]["generated_text"].strip(),
                "pages": num_pages,
                "paragraphs": num_paragraphs,
                "words": len(num_words),
                "entities": entities,
                "summary": final_summary
            })

    # Save
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=4, ensure_ascii=False)

    print(f"\nDone. Results -> {OUTPUT_FILE}")


if __name__ == "__main__":
    PDF_FOLDER = "../docs/cde/"
    OUTPUT_FILE = "../docs_sums.json"
    summarize_docs(PDF_FOLDER, OUTPUT_FILE)
