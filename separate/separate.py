import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import PyPDF2
from tqdm import tqdm

from extract_pdf_text import extract_pdf_text

class UKIPODecisionExtractor:
    """
    Extracteur d'informations des décisions UK IPO utilisant un LLM open-source
    """
    
    def __init__(self, model_name: str = "microsoft/phi-2", use_gpu: bool = None):
        """
        Initialise l'extracteur avec un modèle LLM léger
        
        Args:
            model_name: Nom du modèle HuggingFace à utiliser
            use_gpu: Forcer l'utilisation du GPU (None = auto-détection)
        """
        print(f"Chargement du modèle {model_name}...")
        
        # Détection automatique du device
        if use_gpu is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        
        print(f"Utilisation du device: {self.device}")
        
        # Charger le tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Charger le modèle sans device_map
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True
        )
        
        # Déplacer le modèle sur le bon device
        self.model = self.model.to(self.device)
        
        # Définir le token de padding si nécessaire
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Modèle chargé avec succès!")
    
    
    def create_extraction_prompt(self, text: str, field: str) -> str:
        """
        Crée un prompt spécifique pour extraire un champ donné
        """
        field_prompts = {
            "case_info": """Extract from this UK IPO decision:
- Case number (O/XXX/XX format)
- Whether it's consolidated proceedings
- Type of proceeding (opposition/revocation)

Text: {text}

Answer in JSON format: {{"case_number": "", "consolidated": "", "proceeding_type": ""}}""",
            
            "parties": """Extract from this UK IPO decision:
- Trade mark details (number, mark text)
- Applicant/Holder name
- Opponent/Applicant for revocation name
- Classes involved

Text: {text}

Answer in JSON format: {{"tm_number": "", "mark": "", "holder": "", "opponent": "", "classes": []}}""",
            
            "key_dates": """Extract from this UK IPO decision:
- Filing/Registration dates
- Publication date
- Opposition/Revocation filing date
- Designation date (if international)

Text: {text}

Answer in JSON format: {{"filing_date": "", "publication_date": "", "opposition_date": "", "designation_date": ""}}""",
            
            "legal_basis": """Extract from this UK IPO decision:
- Legal grounds cited (section numbers)
- Whether post-Brexit EU law is mentioned
- Key EU case law cited

Text: {text}

Answer in JSON format: {{"grounds": [], "post_brexit_mentioned": false, "eu_cases": []}}""",
            
            "evidence": """Extract from this UK IPO decision:
- Witness names and their affiliations
- Exhibit references (letters/numbers)
- Key evidence types mentioned

Text: {text}

Answer in JSON format: {{"witnesses": [], "exhibits": [], "evidence_types": []}}""",
            
            "decision": """Extract from this UK IPO decision:
- Main legal sections analyzed
- Decision outcome (allowed/refused/partially allowed)
- Key reasoning points

Text: {text}

Answer in JSON format: {{"sections_analyzed": [], "outcome": "", "key_reasoning": []}}""",
            
            "costs_appeal": """Extract from this UK IPO decision:
- Appeal deadline mentioned
- Costs amount awarded
- Party ordered to pay costs

Text: {text}

Answer in JSON format: {{"appeal_deadline": "", "costs_amount": "", "costs_payer": ""}}""",
            
            "signature": """Extract from this UK IPO decision:
- Decision maker name
- Decision date
- Title/position

Text: {text}

Answer in JSON format: {{"decision_maker": "", "decision_date": "", "position": ""}}"""
        }
        
        # Limiter la longueur du texte pour le contexte
        #max_length = 2000
        #if len(text) > max_length:
        #    text = text[:max_length//2] + "\n...\n" + text[-max_length//2:]
        
        return field_prompts.get(field, "").format(text=text)
    
    def extract_field(self, text: str, field: str) -> Dict[str, Any]:
        """
        Extrait un champ spécifique du texte en utilisant le LLM
        """
        prompt = self.create_extraction_prompt(text, field)
        
        # Tokeniser le prompt et déplacer sur le bon device
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Générer la réponse
        with torch.no_grad():
            outputs = self.model.generate(
                inputs['input_ids'],
                max_new_tokens=256,
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Décoder la réponse
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extraire le JSON de la réponse
        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                return json.loads(json_str)
        except:
            pass
        
        return {}
    
    def process_document(self, pdf_path: str) -> Dict[str, Any]:
        """
        Traite un document PDF complet
        """
        print(f"Traitement de {pdf_path}...")
        
        # Extraire le texte du PDF
        text = self.extract_pdf_text(pdf_path)
        
        if not text:
            return {"filename": os.path.basename(pdf_path), "error": "Impossible d'extraire le texte du PDF"}
        
        # Extraire chaque champ
        fields = [
            "case_info", "parties", "key_dates", "legal_basis",
            "evidence", "decision", "costs_appeal", "signature"
        ]
        
        result = {"filename": os.path.basename(pdf_path)}
        
        for field in fields:
            try:
                field_data = self.extract_field(text, field)
                result.update(field_data)
            except Exception as e:
                print(f"Erreur lors de l'extraction du champ {field}: {e}")
        
        return result
    
    def process_directory(self, directory_path: str = None, output_path: str = None, output_format: str = "csv") -> pd.DataFrame:
        """
        Traite tous les PDFs d'un répertoire
        
        Args:
            directory_path: Chemin vers le répertoire contenant les PDFs (défaut: répertoire courant)
            output_path: Chemin de sortie personnalisé (défaut: dans le même répertoire)
            output_format: Format de sortie ('csv' ou 'json')
            
        Returns:
            DataFrame contenant toutes les données extraites
        """
        # Utiliser le répertoire courant par défaut
        if directory_path is None:
            directory_path = os.getcwd()
        
        # Convertir en Path et vérifier l'existence
        dir_path = Path(directory_path)
        if not dir_path.exists():
            print(f"Erreur: Le répertoire {directory_path} n'existe pas!")
            print(f"Utilisation du répertoire courant: {os.getcwd()}")
            dir_path = Path(os.getcwd())
        
        # Trouver tous les PDFs
        pdf_files = list(dir_path.glob("*.pdf"))
        
        if not pdf_files:
            print(f"Aucun fichier PDF trouvé dans {dir_path}")
            return pd.DataFrame()
        
        print(f"Trouvé {len(pdf_files)} fichiers PDF à traiter dans {dir_path}")
        
        results = []
        for pdf_file in tqdm(pdf_files, desc="Traitement des PDFs"):
            try:
                result = self.process_document(str(pdf_file))
                results.append(result)
            except Exception as e:
                print(f"Erreur lors du traitement de {pdf_file}: {e}")
                results.append({"filename": pdf_file.name, "error": str(e)})
        
        # Créer le DataFrame
        df = pd.DataFrame(results)
        
        # Déterminer le chemin de sortie
        if output_path is None:
            # Sauvegarder dans le même répertoire que les PDFs
            output_file = dir_path / f"ukipo_decisions_extracted.{output_format}"
        else:
            output_file = Path(output_path)
            # S'assurer que le répertoire de sortie existe
            output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarder selon le format demandé
        try:
            if output_format == "csv":
                df.to_csv(output_file, index=False, encoding='utf-8')
            elif output_format == "json":
                df.to_json(output_file, orient='records', indent=2)
            
            print(f"\nRésultats sauvegardés dans: {output_file.absolute()}")
        except Exception as e:
            print(f"Erreur lors de la sauvegarde: {e}")
            # Essayer de sauvegarder dans le répertoire courant en cas d'erreur
            fallback_path = Path.cwd() / f"ukipo_decisions_extracted.{output_format}"
            if output_format == "csv":
                df.to_csv(fallback_path, index=False, encoding='utf-8')
            else:
                df.to_json(fallback_path, orient='records', indent=2)
            print(f"Fichier sauvegardé dans: {fallback_path.absolute()}")
        
        return df


def main():
    """
    Fonction principale pour exécuter l'extracteur
    """
    import sys
    
    # Vérifier les arguments de ligne de commande
    pdf_directory = 'decisions'  # Répertoire par défaut pour les PDFs

    
    # Format de sortie
    output_format = "csv"  # ou "json"
    
    try:
        # Charger le modèle
        print("Initialisation de l'extracteur...")
        extractor = UKIPODecisionExtractor(model_name="microsoft/phi-2")
        
        # Traiter les PDFs
        df = extractor.process_directory(
            directory_path=pdf_directory,
            output_format=output_format
        )
        
        # Afficher un résumé
        if not df.empty:
            print("\n=== Résumé de l'extraction ===")
            print(f"Nombre de documents traités: {len(df)}")
            print(f"Colonnes extraites: {', '.join(df.columns)}")
            
            # Afficher les premiers résultats
            print("\nAperçu des données extraites:")
            print(df[['filename', 'case_number', 'mark', 'outcome']].head() if 'outcome' in df.columns else df.head())
        
    except Exception as e:
        print(f"Erreur lors de l'exécution: {e}")
        import traceback
        traceback.print_exc()


# Fonction utilitaire pour tester
def test_extraction(pdf_path: str = None):
    """
    Teste l'extraction sur un seul PDF
    """
    if pdf_path is None:
        # Chercher un PDF dans le répertoire courant
        pdfs = list(Path.cwd().glob("*.pdf"))
        if pdfs:
            pdf_path = str(pdfs[0])
            print(f"Test sur: {pdf_path}")
        else:
            print("Aucun PDF trouvé dans le répertoire courant")
            return
    
    extractor = UKIPODecisionExtractor()
    result = extractor.process_document(pdf_path)
    
    print("\nRésultat de l'extraction:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    return result


if __name__ == "__main__":
    main()