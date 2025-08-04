from pydantic import BaseModel
from typing import List, Optional

class LineItem(BaseModel):
    product_reference: Optional[str] = None
    product_description: Optional[str] = None
    qte: Optional[int] = None
    price: Optional[float] = None
    remise: Optional[float] = None
    price_net: Optional[float] = None
    total: Optional[float] = None
    tax: Optional[float] = None

class InvoiceData(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    partner_code: Optional[str] = None
    partner_name: Optional[str] = None
    partner_address: Optional[str] = None
    currency: Optional[str] = None
    terms: Optional[str] = None
    line_items: List[LineItem] = []
    amount_untaxed: Optional[float] = None
    amount_tax: Optional[float] = None
    amount_total: Optional[float] = None
