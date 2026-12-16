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

Eksperymenty uruchamia się po kolei (E2 bierze najlepszą konfigurację z E1, E3 - z E1 i E2;
można ją też wpisać ręcznie w `config.yaml`, sekcja `experiments`):

```powershell
python -m eval.check_questions                   # kontrola zbioru pytań przed eksperymentami
python -m rag.cli evaluate --experiment E1       # ~30-45 min na modelu lokalnym
python -m rag.cli evaluate --experiment E2
python -m rag.cli evaluate --experiment E3       # wymaga GEMINI_API_KEY
python -m rag.cli evaluate --experiment E4       # po ręcznej ocenie E3_answers.csv
python -m eval.threshold_check                   # recall przy ostrzejszym progu trafności
python -m rag.cli evaluate --experiment E1 --limit 2   # szybka próba na 2 pytaniach
```

Odpowiedzi zapisują się po każdym pytaniu w `results/answers.csv`, więc przerwany
eksperyment wznawia się od miejsca przerwania, a ponowne uruchomienie tylko przelicza
metryki i wykresy. Wyniki: `results/E*_summary.csv`, wykresy `results/E1.png`, `E2.png`,
odpowiedzi do oceny ręcznej `results/E3_answers.csv` (kolumny score, citation_ok,
error_cause, notes - zachowywane przy ponownym uruchomieniu). Wartości: score =
correct / partial / incorrect, citation_ok = yes / no (puste przy odmowie), error_cause
(dla partial/incorrect) = retrieval / generation / missing_refusal / wrong_refusal /
extraction. E4 liczy z nich `results/E4_summary.csv` i `E4_agreement.csv` (średnie pokrycie
kluczowych faktów dla każdej oceny ręcznej).

Pierwsze `build-index` pobiera model embeddingów `intfloat/multilingual-e5-base`
(ok. 1,1 GB) z Hugging Face do lokalnej pamięci podręcznej. Indeks każdego rozmiaru
to katalog `indexes/chunk_<rozmiar>/` z plikami `faiss.index`, `bm25.pkl`,
`chunks.jsonl` i `meta.json` (parametry budowy).

## Dokumentacja i paczka do oddania

```powershell
python scripts/md_to_pdf.py docs/dokumentacja.md docs/dokumentacja.pdf
python scripts/make_zip.py        # -> dist/projekt_wzwi.zip
```

Paczka zawiera kod, testy, pytania, wyniki i dokumentację; pomija dokumenty źródłowe
i indeksy (odtwarzane komendami `download` i `build-index --all`), `.venv`, logi i `.env`.
Przed zapisem skrypt sprawdza, czy w żadnym pliku nie ma klucza API.

## Struktura

- `rag/` - loader, chunker, indexer, retriever (keyword/semantic/hybrid RRF), generator, klienci LLM, CLI
- `eval/` - metryki, eksperymenty E1-E4, wykresy
- `scripts/` - konwersja dokumentacji do PDF, diagram architektury, paczka .zip
- `data/questions.yaml` - zbiór pytań referencyjnych
- `indexes/`, `results/` - pliki generowane
