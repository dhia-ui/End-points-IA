import xmlrpc.client
import os

ODOO_URL = os.getenv("ODOO_URL", "http://localhost:8069")
DB = os.getenv("ODOO_DB", "odoo")
USER = os.getenv("ODOO_USER", "admin")
PASSWORD = os.getenv("ODOO_PASSWORD", "admin")

def sync_invoice_to_odoo(invoice_data: dict):
    common = xmlrpc.client.ServerProxy(f'{ODOO_URL}/xmlrpc/2/common')
    uid = common.authenticate(DB, USER, PASSWORD, {})
    models = xmlrpc.client.ServerProxy(f'{ODOO_URL}/xmlrpc/2/object')

    partner_name = invoice_data["partner_name"]
    partner_id = models.execute_kw(DB, uid, PASSWORD, 'res.partner', 'search', [[['name', '=', partner_name]]])
    if not partner_id:
        partner_id = models.execute_kw(DB, uid, PASSWORD, 'res.partner', 'create', [{
            'name': partner_name,
            'street': invoice_data["partner_address"]
        }])
    else:
        partner_id = partner_id[0]

    models.execute_kw(DB, uid, PASSWORD, 'account.move', 'create', [{
        'move_type': 'out_invoice',
        'partner_id': partner_id,
        'invoice_date': invoice_data["invoice_date"],
        'invoice_line_ids': [
            (0, 0, {
                'name': item["description"],
                'quantity': item["qte"],
                'price_unit': item["unit_price"]
            }) for item in invoice_data["line_items"]
        ]
    }])

