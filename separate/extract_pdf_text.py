# test_extract_function.py
import PyPDF2
from pathlib import Path

def extract_pdf_text(pdf_path: str) -> str:
    """
    Extrait le texte d'un PDF
    
    Args:
        pdf_path: Chemin vers le fichier PDF
        
    Returns:
        Texte extrait du PDF
    """
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Erreur lors de l'extraction du PDF {pdf_path}: {e}")
    return text
