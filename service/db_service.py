import sqlite3
import json

def init_db(db_file="documents.db"):
    conn = sqlite3.connect(db_file)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file TEXT,
        num_pages INTEGER,
        num_paragraphs INTEGER,
        num_words INTEGER,
        summary TEXT not null,
        dates TEXT,
        people TEXT,
        organizations TEXT,
        countries TEXT
    )
    """)
    conn.commit()
    conn.close()

def load_json_into_db(json_file, db_file="documents.db"):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    conn = sqlite3.connect(db_file)
    c = conn.cursor()

    for doc in data:
        entities = doc.get("entities", {})
        c.execute("""
            INSERT INTO documents
            (file, num_pages, num_paragraphs, num_words, summary, dates, people, organizations, countries)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc.get("file"),
            doc.get("num_pages"),
            doc.get("num_paragraphs"),
            doc.get("num_words"),
            doc.get("summary"),
            json.dumps(entities.get("dates", [])),
            json.dumps(entities.get("people", [])),
            json.dumps(entities.get("organizations", [])),
            json.dumps(entities.get("countries", []))
        ))

    conn.commit()
    conn.close()
    print(f"✅ Imported {len(data)} documents into {db_file}")


if __name__ == "__main__":
    init_db("../docs.db")
    load_json_into_db("../docs_sums.json", "docs.db")
