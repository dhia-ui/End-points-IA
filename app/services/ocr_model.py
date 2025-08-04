def extract_from_image(images):
    return {
        "invoice_number": "INV-001",
        "invoice_date": "2025-07-09",
        "partner_name": "Test Corp",
        "partner_address": "123 Rue de Paris",
        "currency": "EUR",
        "line_items": [
            {"description": "Web Hosting", "qte": 1, "unit_price": 100.0, "total": 100.0}
        ],
        "amount_untaxed": 100.0,
        "amount_tax": 20.0,
        "amount_total": 120.0
    }
