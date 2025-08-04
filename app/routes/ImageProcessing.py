from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import numpy as np
import io
from PIL import Image
from ultralytics import YOLO
import easyocr
import re
from typing import List, Dict, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Load your custom trained YOLO model
try:
    model = YOLO('../models/TrainFact.pt')  # Your custom trained model
    logger.info("YOLO model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    model = None

# Initialize OCR reader with both English and French
try:
    reader = easyocr.Reader(['en', 'fr'])  # Fixed: proper list format for multiple languages
    logger.info("EasyOCR reader initialized for English and French")
except Exception as e:
    logger.error(f"Failed to initialize OCR reader: {e}")
    reader = None

# Keep original class names as requested
class_names = [
    'invoice_number',
    'invoice_date',
    'partner_code',
    'partner_name',
    'partner_address',
    'product_reference',
    'product_description',
    'qte',
    'price',
    'remise',
    'price_net',
    'total',
    'tax',
    'amount_untaxed',
    'amount_tax',
    'amount_total',
    'currency',
    'terms'
]

# Color mapping for different field types
FIELD_COLORS = {
    'invoice_number': (255, 0, 0),      # Red
    'invoice_date': (0, 255, 0),        # Green
    'partner_code': (0, 0, 255),        # Blue
    'partner_name': (255, 255, 0),      # Cyan
    'partner_address': (255, 0, 255),   # Magenta
    'product_reference': (0, 255, 255), # Yellow
    'product_description': (128, 0, 128), # Purple
    'qte': (255, 165, 0),               # Orange
    'price': (0, 128, 128),             # Teal
    'remise': (128, 128, 0),            # Olive
    'price_net': (255, 192, 203),       # Pink
    'total': (255, 20, 147),            # Deep Pink
    'tax': (0, 191, 255),               # Deep Sky Blue
    'amount_untaxed': (50, 205, 50),    # Lime Green
    'amount_tax': (139, 69, 19),        # Saddle Brown
    'amount_total': (255, 140, 0),      # Dark Orange
    'currency': (75, 0, 130),           # Indigo
    'terms': (220, 20, 60)              # Crimson
}

def preprocess_image_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image to improve OCR accuracy for French text
    """
    try:
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (1, 1), 0)
        
        # Apply adaptive thresholding for better text contrast
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up the image
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return processed
        
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        return image

def extract_text_from_bbox(image: np.ndarray, bbox: Dict[str, int], padding: int = 8) -> str:
    """
    Extract text from a specific bounding box region using OCR with French support
    """
    try:
        if reader is None:
            logger.error("OCR reader not initialized")
            return ""
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Extract coordinates with padding
        x1 = max(0, bbox['x1'] - padding)
        y1 = max(0, bbox['y1'] - padding)
        x2 = min(width, bbox['x2'] + padding)
        y2 = min(height, bbox['y2'] + padding)
        
        # Crop the region
        cropped = image[y1:y2, x1:x2]
        
        # Skip if cropped region is too small
        if cropped.shape[0] < 5 or cropped.shape[1] < 5:
            return ""
        
        # Preprocess the cropped image for better OCR
        processed_crop = preprocess_image_for_ocr(cropped)
        
        # Run OCR on the cropped region with optimized parameters for French
        try:
            ocr_results = reader.readtext(
                processed_crop,
                paragraph=False,
                width_ths=0.7,
                height_ths=0.7,
                detail=1,
                batch_size=1
            )
            
            # Extract and clean text
            texts = []
            for item in ocr_results:
                try:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        # Get confidence score and text
                        bbox_coords, text, confidence = item[0], item[1], item[2] if len(item) > 2 else 1.0
                        
                        # Only include text with reasonable confidence
                        if confidence > 0.3 and text and text.strip():
                            cleaned_text = clean_extracted_text(text.strip())
                            if cleaned_text:
                                texts.append(cleaned_text)
                except Exception as e:
                    logger.debug(f"Error processing OCR item: {e}")
                    continue
            
            return ' '.join(texts) if texts else ""
            
        except Exception as e:
            logger.error(f"OCR processing failed: {e}")
            return ""
        
    except Exception as e:
        logger.error(f"Error extracting text from bbox: {e}")
        return ""

def clean_extracted_text(text: str) -> str:
    """
    Clean and normalize extracted text, handling French characters properly
    """
    try:
        # Remove excessive whitespace
        cleaned = re.sub(r'\s+', ' ', text).strip()
        
        # Handle common OCR errors for French characters
        replacements = {
            'à': 'à', 'â': 'â', 'ä': 'ä',
            'é': 'é', 'è': 'è', 'ê': 'ê', 'ë': 'ë',
            'î': 'î', 'ï': 'ï',
            'ô': 'ô', 'ö': 'ö',
            'ù': 'ù', 'û': 'û', 'ü': 'ü',
            'ç': 'ç',
            'ÿ': 'ÿ'
        }
        
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        return cleaned
        
    except Exception as e:
        logger.error(f"Error cleaning text: {e}")
        return text

def extract_numerical_value(text: str) -> float:
    """
    Extract numerical value from text, handling French number formats
    """
    try:
        if not text:
            return 0.0
        
        # Handle French number format (space as thousand separator, comma as decimal)
        # Example: "1 234,56" or "1234,56" or "1234.56"
        cleaned = text.strip()
        
        # Remove currency symbols and common prefixes/suffixes
        cleaned = re.sub(r'[€$£¥₹]', '', cleaned)
        cleaned = re.sub(r'[^\d\s,.-]', '', cleaned)
        
        # Handle French format: replace comma with dot for decimal
        if ',' in cleaned and '.' not in cleaned:
            # If only comma, it's likely decimal separator
            cleaned = cleaned.replace(',', '.')
        elif ',' in cleaned and '.' in cleaned:
            # Both present - determine which is decimal separator
            comma_pos = cleaned.rfind(',')
            dot_pos = cleaned.rfind('.')
            if comma_pos > dot_pos:
                # Comma is decimal, dot is thousand separator
                cleaned = cleaned.replace('.', '').replace(',', '.')
            else:
                # Dot is decimal, comma is thousand separator
                cleaned = cleaned.replace(',', '')
        
        # Remove spaces (thousand separators)
        cleaned = cleaned.replace(' ', '')
        
        # Extract the number
        number_match = re.search(r'-?\d+\.?\d*', cleaned)
        if number_match:
            return float(number_match.group())
        
        return 0.0
        
    except Exception as e:
        logger.error(f"Error extracting number from '{text}': {e}")
        return 0.0

def group_invoice_lines(detections: List[Dict]) -> List[Dict]:
    """
    Group detections into invoice lines based on vertical proximity
    Enhanced for French invoice formats
    """
    try:
        lines = []
        current_line = {}
        last_y = -1000
        line_threshold = 25  # Increased threshold for French invoices
        
        # Sort detections by y-coordinate (top to bottom)
        sorted_detections = sorted(detections, key=lambda x: x['bbox']['y1'])
        
        for detection in sorted_detections:
            y1 = detection['bbox']['y1']
            class_name = detection['class']
            text = detection['text']
            
            # Check if this detection belongs to a new line
            if y1 - last_y > line_threshold and current_line:
                lines.append(current_line.copy())
                current_line = {}
            
            # Map detection to appropriate field
            if class_name == 'product_description':
                current_line['produit'] = text
            elif class_name == 'qte':
                qty = extract_numerical_value(text)
                current_line['quantite'] = int(qty) if qty else 1
            elif class_name == 'price':
                current_line['prix_unitaire_ht'] = extract_numerical_value(text)
            elif class_name == 'total':
                current_line['total_ligne_ht'] = extract_numerical_value(text)
            elif class_name == 'remise':
                current_line['remise'] = extract_numerical_value(text)
            elif class_name == 'product_reference':
                current_line['reference'] = text
            elif class_name == 'price_net':
                current_line['prix_net'] = extract_numerical_value(text)
            
            last_y = y1
        
        # Append last line if exists
        if current_line:
            lines.append(current_line)
        
        # Calculate missing values and apply French tax rates
        for line in lines:
            # Set default values
            if 'quantite' not in line:
                line['quantite'] = 1
            if 'tva_pourcentage' not in line:
                line['tva_pourcentage'] = 20  # Standard French VAT rate
            
            # Calculate totals if missing
            if 'prix_unitaire_ht' in line and 'quantite' in line:
                if 'total_ligne_ht' not in line:
                    line['total_ligne_ht'] = line['prix_unitaire_ht'] * line['quantite']
                
                # Apply discount if present
                if 'remise' in line and line['remise'] > 0:
                    line['total_ligne_ht'] = line['total_ligne_ht'] * (1 - line['remise'] / 100)
                
                # Calculate TTC
                tva_rate = line.get('tva_pourcentage', 20) / 100
                line['total_ligne_ttc'] = round(line['total_ligne_ht'] * (1 + tva_rate), 2)
        
        return lines
        
    except Exception as e:
        logger.error(f"Error grouping invoice lines: {e}")
        return []

def draw_bounding_boxes(image: np.ndarray, results) -> np.ndarray:
    """
    Draw bounding boxes and labels on the image with improved French text handling
    """
    try:
        processed_image = image.copy()
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Get confidence and class
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Only draw if confidence is above threshold
                    if confidence > 0.4:
                        # Get class name
                        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                        
                        # Get color for this class
                        color = FIELD_COLORS.get(class_name, (128, 128, 128))
                        
                        # Draw bounding box
                        cv2.rectangle(processed_image, (x1, y1), (x2, y2), color, 2)
                        
                        # Prepare label
                        label = f"{class_name}: {confidence:.2f}"
                        
                        # Calculate label size
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.5
                        thickness = 1
                        (label_width, label_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                        
                        # Draw label background
                        cv2.rectangle(processed_image, 
                                    (x1, y1 - label_height - baseline - 5), 
                                    (x1 + label_width, y1), 
                                    color, -1)
                        
                        # Draw label text
                        cv2.putText(processed_image, label, (x1, y1 - 5), 
                                  font, font_scale, (255, 255, 255), thickness)
        
        return processed_image
        
    except Exception as e:
        logger.error(f"Error drawing bounding boxes: {e}")
        return image

@router.post("/process_image")
async def process_image(image: UploadFile = File(...)):
    """
    Process uploaded invoice image with YOLO model and return image with bounding boxes
    Enhanced for French invoice processing
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Le fichier doit être une image")
        
        if model is None:
            raise HTTPException(status_code=500, detail="Modèle YOLO non chargé")
        
        # Read image file
        contents = await image.read()
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(contents))
        
        # Convert PIL to OpenCV format (RGB to BGR)
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Run YOLO inference with lower confidence for French invoices
        results = model(cv_image, conf=0.4, iou=0.5)
        
        # Draw bounding boxes on the image
        processed_image = draw_bounding_boxes(cv_image, results)
        
        # Convert back to PIL Image
        processed_pil = Image.fromarray(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB))
        
        # Save to buffer
        img_buffer = io.BytesIO()
        processed_pil.save(img_buffer, format='JPEG', quality=95)
        img_buffer.seek(0)
        
        return StreamingResponse(
            io.BytesIO(img_buffer.read()),
            media_type="image/jpeg",
            headers={
                "Content-Disposition": "inline; filename=facture_traitee.jpg",
                "Cache-Control": "no-cache"
            }
        )
        
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement de l'image: {str(e)}")

@router.post("/detect_objects")
async def detect_objects(image: UploadFile = File(...)):
    """
    Detect objects in invoice image and return results as JSON with extracted French text
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Le fichier doit être une image")
        
        if model is None or reader is None:
            raise HTTPException(status_code=500, detail="Services non initialisés")
        
        # Read image file
        contents = await image.read()
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(contents))
        
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Run YOLO inference
        results = model(cv_image, conf=0.4, iou=0.5)
        
        # Extract detection results with OCR text
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                    
                    # Create bbox dictionary
                    bbox = {
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2)
                    }
                    
                    # Extract text from this bounding box
                    extracted_text = extract_text_from_bbox(cv_image, bbox)
                    
                    detections.append({
                        "classe": class_name,
                        "confiance": float(confidence),
                        "bbox": bbox,
                        "texte": extracted_text,
                        "longueur_texte": len(extracted_text)
                    })
        
        return {
            "detections": detections,
            "total_objets": len(detections),
            "statut": "succès",
            "langues_supportees": ["français", "anglais"]
        }
        
    except Exception as e:
        logger.error(f"Error detecting objects: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la détection d'objets: {str(e)}")

@router.post("/extract_data")
async def extract_invoice_data(image: UploadFile = File(...)):
    """
    Extract structured invoice data from YOLO detections and OCR
    Enhanced for French invoice formats
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Le fichier doit être une image")
        
        if model is None or reader is None:
            raise HTTPException(status_code=500, detail="Services non initialisés")
        
        # Read image file
        contents = await image.read()
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(contents))
        
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Run YOLO inference
        results = model(cv_image, conf=0.4, iou=0.5)
        
        # Initialize structured data with French field names
        invoice_data = {
            "numero_facture": "",
            "date_facture": "",
            "code_partenaire": "",
            "nom_client": "",
            "adresse_client": "",
            "montant_ht": "",
            "montant_tva": "",
            "montant_ttc": "",
            "devise": "",
            "conditions": "",
            "lignes_facture": [],
            "langue_detectee": "français"
        }
        
        # Collect detections for processing
        detections = []
        header_detections = {}
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                    
                    # Only process high confidence detections
                    if confidence > 0.4:
                        # Create bbox dictionary
                        bbox = {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2)
                        }
                        
                        # Extract text from this bounding box
                        extracted_text = extract_text_from_bbox(cv_image, bbox)
                        
                        # Separate header fields from line items
                        if class_name in ['product_description', 'qte', 'price', 'total', 'remise', 'price_net']:
                            detections.append({
                                "class": class_name,
                                "text": extracted_text,
                                "bbox": bbox,
                                "confidence": confidence
                            })
                        else:
                            # Store header information
                            header_detections[class_name] = extracted_text
        
        # Map header fields to structured data
        field_mapping = {
            'invoice_number': 'numero_facture',
            'invoice_date': 'date_facture',
            'partner_code': 'code_partenaire',
            'partner_name': 'nom_client',
            'partner_address': 'adresse_client',
            'amount_untaxed': 'montant_ht',
            'amount_tax': 'montant_tva',
            'amount_total': 'montant_ttc',
            'currency': 'devise',
            'terms': 'conditions'
        }
        
        for yolo_field, french_field in field_mapping.items():
            if yolo_field in header_detections:
                invoice_data[french_field] = header_detections[yolo_field]
        
        # Group detections into invoice lines
        invoice_data["lignes_facture"] = group_invoice_lines(detections)
        
        # Add summary information
        invoice_data["resume"] = {
            "nombre_lignes": len(invoice_data["lignes_facture"]),
            "champs_detectes": len([v for v in invoice_data.values() if v and isinstance(v, str)]),
            "confiance_moyenne": sum(d.get('confidence', 0) for d in detections) / len(detections) if detections else 0
        }
        
        return invoice_data
        
    except Exception as e:
        logger.error(f"Error extracting invoice data: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'extraction des données: {str(e)}")

@router.post("/extract_all_text")
async def extract_all_text(image: UploadFile = File(...)):
    """
    Extract all text from image using OCR without YOLO detection
    Optimized for French text recognition
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Le fichier doit être une image")
        
        if reader is None:
            raise HTTPException(status_code=500, detail="OCR non initialisé")
        
        # Read image file
        contents = await image.read()
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(contents))
        
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Preprocess image for better OCR
        processed_image = preprocess_image_for_ocr(cv_image)
        
        # Run OCR on the entire image with French optimization
        ocr_results = reader.readtext(
            processed_image,
            paragraph=True,
            width_ths=0.7,
            height_ths=0.7,
            detail=1
        )
        
        # Extract and organize text
        extracted_texts = []
        for item in ocr_results:
            try:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    bbox, text, confidence = item[0], item[1], item[2] if len(item) > 2 else 1.0
                    
                    if confidence > 0.3 and text and text.strip():
                        cleaned_text = clean_extracted_text(text.strip())
                        if cleaned_text:
                            extracted_texts.append({
                                "texte": cleaned_text,
                                "confiance": float(confidence),
                                "position": {
                                    "x1": int(min(point[0] for point in bbox)),
                                    "y1": int(min(point[1] for point in bbox)),
                                    "x2": int(max(point[0] for point in bbox)),
                                    "y2": int(max(point[1] for point in bbox))
                                }
                            })
            except Exception as e:
                logger.debug(f"Error processing OCR item: {e}")
                continue
        
        return {
            "textes_extraits": extracted_texts,
            "nombre_elements": len(extracted_texts),
            "statut": "succès",
            "langues_detectees": ["français", "anglais"]
        }
        
    except Exception as e:
        logger.error(f"Error extracting all text: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'extraction du texte: {str(e)}")

@router.get("/health")
async def health_check():
    """
    Health check endpoint to verify the service is running
    Enhanced with French language support status
    """
    return {
        "statut": "ok",
        "modele_yolo_charge": model is not None,
        "ocr_pret": reader is not None,
        "langues_supportees": ["français", "anglais"] if reader else [],
        "version_api": "2.0",
        "message": "Service prêt pour l'extraction de factures françaises"
    }

@router.get("/supported_classes")
async def get_supported_classes():
    """
    Return the list of supported class names for invoice processing
    """
    return {
        "classes_supportees": class_names,
        "nombre_classes": len(class_names),
        "description": "Classes détectables pour le traitement de factures"
    }