import fitz
import tempfile
from app.services.ocr_model import extract_from_image

async def process_invoice(file):
    contents = await file.read()
    suffix = ".pdf" if file.filename.endswith(".pdf") else ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    images = []
    if tmp_path.endswith(".pdf"):
        doc = fitz.open(tmp_path)
        images = [doc[i].get_pixmap().pil_tobytes(format="PNG") for i in range(len(doc))]
    else:
        images = [contents]

    extracted_data = extract_from_image(images)
    return extracted_data