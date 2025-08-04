from fastapi import APIRouter, UploadFile, File
from app.services.extractor import process_invoice
from app.utils.elasticsearch_client import index_invoice
from app.services.odoo_client import sync_invoice_to_odoo
import uuid
import os
import json

router = APIRouter()

@router.post("/upload")
async def upload_invoice(file: UploadFile = File(...)):
    invoice_data = await process_invoice(file)
    invoice_id = invoice_data.get("invoice_number", str(uuid.uuid4()))
    path = f"./invoices/{invoice_id}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(invoice_data, f, indent=2)
    index_invoice(invoice_id, invoice_data)
    sync_invoice_to_odoo(invoice_data)
    return {"invoice_id": invoice_id, "message": "Invoice processed successfully"}
