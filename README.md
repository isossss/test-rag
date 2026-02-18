# Démo `langextract` (style Google) pour RAG sur PDF

Cette démo fournit une implémentation **simple et locale** d'un pipeline RAG pour PDF, avec une étape d'**extraction structurée** inspirée de LangExtract.

## Ce que fait la démo

1. Lit un PDF (`pypdf`).
2. Découpe le contenu en chunks.
3. Fait une extraction structurée (`entities`, `concepts`, `summary`) via Gemini si `GOOGLE_API_KEY` est configurée, sinon fallback heuristique local.
4. Construit un index TF-IDF local.
5. Répond aux questions en mode RAG (Gemini si clé disponible, sinon réponse fallback locale).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1) Indexer un PDF

```bash
python src/demo_langextract_rag_pdf.py index --pdf /chemin/document.pdf --index-dir .rag_index
```

### 2) Poser une question

```bash
python src/demo_langextract_rag_pdf.py ask --index-dir .rag_index --query "Quels sont les risques principaux ?"
```

## Variables d'environnement

- `GOOGLE_API_KEY` : active Gemini pour l'extraction structurée et la génération de réponse.
- Sans clé API, la démo fonctionne quand même, avec une extraction/réponse locale simplifiée.

## Notes

- Cette implémentation est orientée **demo** (lisible et modifiable rapidement).
- Pour un usage production, remplacer TF-IDF par un vrai vector store + embeddings, ajouter persistance robuste, evals, guardrails, etc.
