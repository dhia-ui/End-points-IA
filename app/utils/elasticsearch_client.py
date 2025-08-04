# app/utils/elasticsearch_client.py
from elasticsearch import Elasticsearch
import os

ELASTIC_HOST = os.getenv("ELASTIC_HOST", "http://localhost:9200")
es = Elasticsearch([ELASTIC_HOST])

def index_invoice(invoice_id: str, invoice_data: dict):
    es.index(index="invoices", id=invoice_id, body=invoice_data)
