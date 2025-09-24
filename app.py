from fastapi import FastAPI
from fastapi.responses import JSONResponse
import sqlite3
import json

app = FastAPI()

DB_FILE = "docs.db"

def fetch_all_documents():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT * FROM documents")
    rows = c.fetchall()
    conn.close()

    docs = []
    for row in rows:
        docs.append({
            "id": row[0],
            "file": row[1],
            "num_pages": row[2],
            "num_paragraphs": row[3],
            "num_words": row[4],
            "summary": row[5],
            "dates": json.loads(row[6]) if row[6] else [],
            "people": json.loads(row[7]) if row[7] else [],
            "organizations": json.loads(row[8]) if row[8] else [],
            "countries": json.loads(row[9]) if row[9] else []
        })
    return docs


@app.get("/documents")
def get_documents():
    return JSONResponse(content=fetch_all_documents())


@app.get("/documents/{doc_id}")
def get_document(doc_id: int):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT * FROM documents WHERE id=?", (doc_id,))
    row = c.fetchone()
    conn.close()

    if not row:
        return JSONResponse(content={"error": "Document not found"}, status_code=404)

    return JSONResponse(content={
        "id": row[0],
        "file": row[1],
        "num_pages": row[2],
        "num_paragraphs": row[3],
        "num_words": row[4],
        "summary": row[5],
        "dates": json.loads(row[6]) if row[6] else [],
        "people": json.loads(row[7]) if row[7] else [],
        "organizations": json.loads(row[8]) if row[8] else [],
        "countries": json.loads(row[9]) if row[9] else []
    })
