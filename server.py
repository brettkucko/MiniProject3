# Server
from fastapi import FastAPI, HTTPException, status, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
# Python
from pydantic import BaseModel
from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract
# On Windows, uncomment this if Tesseract is installed but isn't on PATH.
# Adjust the path if you installed it somewhere else.
# pytesseract.pytesseract.tesseract_cmd = (
#     r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# )

# time
from time import perf_counter


# Mongo
# from bson import ObjectId
#from pymongo import MongoClient
#from pymongo.errors import PyMongoError, DuplicateKeyError

# Security
#import os
#from dotenv import load_dotenv

# --- Load variables from .env ---
#load_dotenv()

# --- Read variables from .env ---
# MONGODB_URI = os.getenv("MONGODB_URI")
# MONGODB_DB = os.getenv("MONGODB_DB", "cs3720db")
# PORT = int(os.getenv("PORT", "8000"))

# if not MONGODB_URI:
#     raise ValueError("MONGODB_URI is missing. Check your .env file.")

# Connect to MongoDB
# client = MongoClient(MONGODB_URI)
# db = client[MONGODB_DB]

# collectionOCR = db["ocr"]

# --- FastAPI app setup ---
app = FastAPI()

# Optional: enable CORS if you’ll connect from React/React Native
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Root endpoint ---
@app.get("/")
def read_health():
    return {"message": "FastAPI OCR backend is running!"}


@app.post("/ocr")
def read_photo(file: UploadFile = File(...)):
    try:
        with Image.open(file.file, formats=["JPEG", "PNG"]) as image:
            print(f"OCR input: {image.width}x{image.height}", flush=True)
            # Some phone photos store their orientation in EXIF metadata.
            photo = ImageOps.exif_transpose(image)
            photo.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            photo = photo.convert("RGB")
            # photo = ImageOps.autocontrast(photo.convert("L"))
            print(f"Tesseract input: {photo.width}x{photo.height}", flush=True)
            
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Upload a valid JPEG or PNG image.")

    started = perf_counter()
    try:
        # With the next text, the Walmart ticket missed price
        text = pytesseract.image_to_string(photo, lang="eng", timeout=15)
        # With the next text, the ticket is read complete
        # text = pytesseract.image_to_string(photo, lang="eng", config="--psm 6", timeout=15)
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(status_code=500, detail="Tesseract is not configured on the server.")
    except pytesseract.TesseractError:
        raise HTTPException(status_code=500, detail="Tesseract could not process the image.")
    except RuntimeError:
        raise HTTPException(status_code=504, detail="OCR timed out.")
    finally:
        print(f"Tesseract elapsed: {perf_counter() - started:.2f}s", flush=True)

    return {"text": text.strip()}