"""imowledge --schema examples.invoice_schema:Invoice add ./invoices"""

from imowledge import Extraction


class Invoice(Extraction):
    vendor: str = ""
    total: float | None = None
    currency: str = ""
    date: str = ""
