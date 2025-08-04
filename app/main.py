import os
import shutil
from uuid import uuid4
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import easyocr
from routes.ImageProcessing import router as yolo_router

app = FastAPI()

# Include the YOLO router
app.include_router(yolo_router, prefix="/api/yolo", tags=["YOLO Detection"])

# Directory to save uploaded files temporarily
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize EasyOCR reader once (English language)
reader = easyocr.Reader(['en'], gpu=False)

@app.get("/", response_class=HTMLResponse)
async def main():
    return """
    <html>
        <head>
            <title>Upload Invoice</title>
        </head>
        <body>
            <h1>Upload an invoice</h1>
            <form action="/upload/" enctype="multipart/form-data" method="post">
                <input name="file" type="file">
                <input type="submit" value="Upload">
            </form>
        </body>
    </html>
    """

@app.post("/upload/")
async def upload_invoice(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")
    
    # Save the uploaded file temporarily
    file_id = str(uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run OCR using EasyOCR
    try:
        result = reader.readtext(file_path)
        ocr_output = [{"text": text, "confidence": float(confidence), "bbox": box} 
                      for (box, text, confidence) in result]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {str(e)}")
    finally:
        # Clean up the temporary file
        os.remove(file_path)

    return JSONResponse(content={"ocr_result": ocr_output})
