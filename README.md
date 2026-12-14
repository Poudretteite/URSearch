# RAG nad regulaminami i procedurami Uniwersytetu Rzeszowskiego

Projekt semestralny, Wybrane zagadnienia współczesnej informatyki, Wykład 1
(Generative AI from an Engineer's Perspective), przykładowy projekt 1.

## Instalacja

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Model lokalny: zainstaluj [Ollama](https://ollama.com), potem `ollama pull qwen2.5:7b`.
Model komercyjny (darmowy tier Gemini API): wygeneruj klucz w
[Google AI Studio](https://aistudio.google.com/apikey) i ustaw zmienną `GEMINI_API_KEY`
(patrz `.env.example`). Darmowy tier ma limit zapytań na minutę i na dzień, dlatego klient
robi odstęp między zapytaniami (`min_interval_s` w `config.yaml`).

Cały projekt jest bezpłatny: model lokalny przez Ollamę, model komercyjny w darmowym tierze.

## Dane

Dokumenty nie są dołączone. Korpus (23 publiczne dokumenty ze strony www.ur.edu.pl,
stan na dzień podany w `manifest.yaml`) pobiera komenda:

```powershell
python -m rag.cli download
```

Pliki trafiają do `data/raw/`. Strona uczelni może z czasem zmienić adresy lub wersje
dokumentów - wtedy trzeba zaktualizować `manifest.yaml`.

## Użycie

```powershell
python -m rag.cli build-index --all              # indeksy 128/256/512 (lub --chunk-size 256)
python -m rag.cli ask "Jak złożyć wniosek o egzamin poprawkowy?" --method hybrid --k 5
python -m rag.cli evaluate --experiment E1
pytest
```

Pierwsze `build-index` pobiera model embeddingów `intfloat/multilingual-e5-base`
(ok. 1,1 GB) z Hugging Face do lokalnej pamięci podręcznej. Indeks każdego rozmiaru
to katalog `indexes/chunk_<rozmiar>/` z plikami `faiss.index`, `bm25.pkl`,
`chunks.jsonl` i `meta.json` (parametry budowy).

## Struktura

- `rag/` - loader, chunker, indexer, retriever (keyword/semantic/hybrid RRF), generator, klienci LLM, CLI
- `eval/` - metryki, eksperymenty E1-E3, wykresy
- `data/questions.yaml` - zbiór pytań referencyjnych
- `indexes/`, `results/` - pliki generowane
