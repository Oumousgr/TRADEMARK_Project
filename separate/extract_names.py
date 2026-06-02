# test_applicant_opponent.py

import PyPDF2
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class ApplicantOpponentExtractor:
    """
    Extracteur spécialisé pour identifier l'applicant et l'opposant dans les oppositions UK IPO
    """
    
    def __init__(self, model_name: str = "microsoft/phi-2"):
        """Initialise le modèle"""
        print(f"Chargement du modèle {model_name}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True
        ).to(self.device)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Modèle chargé!")
    
    def extract_pdf_text(self, pdf_path: str) -> str:
        """Extrait le texte du PDF"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Erreur: {e}")
        return text
    
    def create_applicant_prompt(self, text: str) -> str:
        """
        Crée le prompt pour extraire applicant et opposant
        
        Dans une opposition de marque:
        - L'APPLICANT est celui qui dépose la plainte (qui s'oppose à une nouvelle marque)
        - L'OPPOSANT est celui qui défend sa demande de marque (contre qui la plainte est déposée)
        """
        # Limiter le texte aux parties pertinentes (début du document généralement)
        if len(text) > 3000:
            text = text[:3000]  # Les parties sont généralement mentionnées au début
        
        prompt = f"""You are analyzing a UK IPO trademark opposition document.

In trademark oppositions:
- The APPLICANT (or OPPONENT) is the party who filed the opposition (the one complaining about trademark similarity)
- The OPPOSED PARTY (or APPLICANT FOR TRADEMARK) is the one who applied for the new trademark

Extract from this text:

{text}

Identify:
1. Who filed the opposition (the complainant)
2. Who is being opposed (the trademark applicant)

Answer in JSON format:
{{"applicant_opposing": "", "party_being_opposed": ""}}

Be precise with company names, including suffixes like LLC, Ltd, etc."""

        return prompt
    
    def extract_parties(self, text: str) -> dict:
        """Extrait les parties en utilisant le LLM"""
        prompt = self.create_applicant_prompt(text)
        
        # Tokeniser
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Générer
        with torch.no_grad():
            outputs = self.model.generate(
                inputs['input_ids'],
                max_new_tokens=150,
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Décoder
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extraire le JSON
        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                return json.loads(json_str)
        except:
            pass
        
        return {"applicant_opposing": "Non trouvé", "party_being_opposed": "Non trouvé"}
    
    def analyze_document(self, pdf_path: str):
        """Analyse complète d'un document"""
        print(f"\n{'='*60}")
        print(f"Analyse de: {pdf_path}")
        print('='*60)
        
        # Extraire le texte
        text = self.extract_pdf_text(pdf_path)
        
        if not text:
            print("Erreur: Impossible d'extraire le texte")
            return
        
        print(f"Texte extrait: {len(text)} caractères")
        
        # Chercher des indices manuellement d'abord (pour vérifier)
        print("\n--- Recherche manuelle d'indices ---")
        
        # Patterns courants dans les oppositions UK IPO
        patterns = [
            "opposed by", "opposition by", "opponent:", "opposer:",
            "in the name of", "applicant:", "holder:", "proprietor:",
            "opposition thereto", "matter of opposition"
        ]
        
        for pattern in patterns:
            if pattern.lower() in text.lower():
                idx = text.lower().find(pattern.lower())
                context = text[max(0, idx-50):min(len(text), idx+200)]
                print(f"\n'{pattern}' trouvé:")
                print(f"  Context: ...{context}...")
        
        # Extraction avec LLM
        print("\n--- Extraction avec LLM ---")
        result = self.extract_parties(text)
        
        print(f"\nRésultat de l'extraction:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        
        # Afficher la partie pertinente du texte pour vérification
        print("\n--- Début du document (pour vérification) ---")
        print(text[:1000])
        
        return result


def test_multiple_prompts(extractor, text):
    """Teste différentes variantes de prompts pour trouver la meilleure"""
    
    prompts_variants = [
        # Prompt 1: Simple et direct
        """Extract who filed the opposition and who is being opposed.
Text: {text}
Answer: {{"applicant_opposing": "", "party_being_opposed": ""}}""",
        
        # Prompt 2: Avec plus de contexte
        """In this UK IPO trademark opposition:
- Find who is opposing (the complainant)
- Find who is being opposed (trademark applicant)

Text: {text}

Look for phrases like "opposed by", "opposition by", "in the matter of".
Answer: {{"applicant_opposing": "", "party_being_opposed": ""}}""",
        
        # Prompt 3: Avec exemples
        """Extract parties from this trademark opposition.

Examples of what to look for:
- "opposed by [COMPANY NAME]" → applicant_opposing
- "trade mark application by [COMPANY NAME]" → party_being_opposed
- "X opposes Y's trademark" → X is applicant_opposing, Y is party_being_opposed

Text: {text}

Answer: {{"applicant_opposing": "", "party_being_opposed": ""}}"""
    ]
    
    print("\n--- Test de différents prompts ---")
    for i, prompt_template in enumerate(prompts_variants, 1):
        print(f"\nPrompt variant {i}:")
        # Ici on pourrait tester chaque variante
        # Pour l'instant on affiche juste le prompt
        print(prompt_template[:200] + "...")


def main():
    """Fonction principale"""
    
    # Trouver un PDF à tester
    decisions_path = Path("decisions")
    if decisions_path.exists():
        pdf_files = list(decisions_path.glob("*.pdf"))
    else:
        pdf_files = list(Path(".").glob("*.pdf"))
    
    if not pdf_files:
        print("Aucun fichier PDF trouvé!")
        return
    
    print(f"Fichiers PDF disponibles:")
    for i, pdf in enumerate(pdf_files[:10], 1):
        print(f"  {i}. {pdf.name}")
    
    # Choix du fichier
    choice = input("\nNuméro du fichier à analyser (ou Entrée pour le premier): ").strip()
    
    if choice and choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(pdf_files):
            selected_pdf = pdf_files[idx]
        else:
            selected_pdf = pdf_files[0]
    else:
        selected_pdf = pdf_files[0]
    
    # Initialiser l'extracteur
    try:
        extractor = ApplicantOpponentExtractor()
        
        # Analyser le document
        result = extractor.analyze_document(str(selected_pdf))
        
        # Option pour tester d'autres fichiers
        while True:
            another = input("\nTester un autre fichier? (o/n): ").lower()
            if another != 'o':
                break
            
            for i, pdf in enumerate(pdf_files[:10], 1):
                print(f"  {i}. {pdf.name}")
            
            choice = input("Numéro: ").strip()
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(pdf_files):
                    extractor.analyze_document(str(pdf_files[idx]))
    
    except Exception as e:
        print(f"Erreur: {e}")
        
        # Test sans LLM (juste extraction manuelle)
        print("\nTest d'extraction manuelle uniquement...")
        test_manual_extraction(str(selected_pdf))


def test_manual_extraction(pdf_path):
    """Extraction manuelle sans LLM pour debug"""
    print("\n--- Extraction manuelle ---")
    
    text = ""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages[:2]:  # Juste les 2 premières pages
            text += page.extract_text()
    
    # Chercher les patterns de parties
    lines = text.split('\n')
    for i, line in enumerate(lines[:100]):  # Premières 100 lignes
        line_lower = line.lower()
        if any(word in line_lower for word in ['opposed', 'opposition', 'applicant', 'holder', 'matter of']):
            print(f"\nLigne {i}: {line}")
            if i > 0:
                print(f"  Avant: {lines[i-1]}")
            if i < len(lines) - 1:
                print(f"  Après: {lines[i+1]}")


if __name__ == "__main__":
    main()