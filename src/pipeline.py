from retrieval import retrieve_documents
from generation import generate_report

def run_pipeline(query):
    docs = retrieve_documents(query)
    report = generate_report(query, docs)
    print(report)
