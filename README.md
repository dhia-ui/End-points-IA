# AI Backend - End Points IA

A FastAPI-based backend service for AI-powered document processing and invoice analysis.

## Features

- **Document Processing**: Upload and process various document formats
- **OCR Integration**: Optical Character Recognition for text extraction
- **Invoice Analysis**: Automated invoice data extraction and processing
- **Elasticsearch Integration**: Advanced search and indexing capabilities
- **Odoo Integration**: ERP system connectivity for data synchronization
- **Image Processing**: AI-powered image analysis and processing

## Project Structure

```
backend ia/
├── app/
│   ├── main.py              # FastAPI application entry point
│   ├── models/              # AI models and model files
│   ├── routes/              # API route handlers
│   │   ├── ImageProcessing.py
│   │   └── invoice.py
│   ├── services/            # Business logic services
│   │   ├── extractor.py
│   │   ├── ocr_model.py
│   │   └── odoo_client.py
│   ├── utils/               # Utility functions
│   │   ├── elasticsearch_client.py
│   │   └── file_handler.py
│   ├── temp_uploads/        # Temporary file storage
│   └── uploads/             # Permanent file storage
├── invoices/                # Invoice processing directory
├── requirements.txt         # Python dependencies
├── dockerfile              # Docker configuration
└── README.md              # This file
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/dhia-ui/End-points-IA.git
   cd End-points-IA
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file with your configuration:
   ```env
   ELASTICSEARCH_URL=your_elasticsearch_url
   ODOO_URL=your_odoo_url
   ODOO_USERNAME=your_odoo_username
   ODOO_PASSWORD=your_odoo_password
   ```

## Usage

1. **Start the FastAPI server**
   ```bash
   uvicorn app.main:app --reload
   ```

2. **Access the API documentation**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

## API Endpoints

- `POST /upload/` - Upload documents for processing
- `POST /process-image/` - Process images with AI
- `GET /invoices/` - Retrieve processed invoices
- `POST /extract/` - Extract data from documents

## Docker Deployment

Build and run with Docker:

```bash
docker build -t ai-backend .
docker run -p 8000:8000 ai-backend
```

## Technologies Used

- **FastAPI**: Modern, fast web framework for building APIs
- **OpenCV**: Computer vision and image processing
- **EasyOCR**: Optical Character Recognition
- **Elasticsearch**: Search and analytics engine
- **PyMuPDF**: PDF processing
- **Pillow**: Image processing
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

- GitHub: [@dhia-ui](https://github.com/dhia-ui)
- Project Link: https://github.com/dhia-ui/End-points-IA 