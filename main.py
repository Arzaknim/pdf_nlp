from service.pdf_nlp_service import summarize_docs
from service import db_service

if __name__ == "__main__":
    summarize_docs("docs/cde", 'docs_sums.json')
    db_service.init_db('docs.db')
    db_service.load_json_into_db('docs_sums.json')
    print('Please run the following command to access the endpoint at address: http://localhost:8000/documents')
    print('uvicorn app:app --reload --port 8000')

