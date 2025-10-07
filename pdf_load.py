import fitz
from PIL import Image
import pytesseract
import io

# PDF Path
pdf_path = r"C:\Users\Admin\PycharmProjects\pythonProject\Assignment_project\bajaj_finserv_amc_factsheet_september_2025.pdf"

# Tesseract OCR Path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
print("Tesseract run succesfully")


def extract_text(pdf_path):
    text = ""
    try:
        doc = fitz.open(pdf_path)

        # All processing for a single page MUST be indented inside the loop
        for i, page in enumerate(doc):

            # 1. Try to extract digital text
            page_text = page.get_text()

            if page_text.strip():
                # If digital text exists, append it
                text += page_text + "\n"
            else:
                # 2. Fallback to OCR if no digital text
                print(f"Page {i + 1} has no digital text. Using OCR..")

                # Render the page to an image
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes()))

                # Run Tesseract OCR
                text += pytesseract.image_to_string(img)
                print(f"OCR processed page {i + 1}/{len(doc)}")

    except Exception as e:
        print("Failed to extract text:", e)

    return text

def chunk_text(text,chunk_size=1000,overlap=200):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    while start < len(text):
        end = start +chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


