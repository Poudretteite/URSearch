# System odpowiadania na pytania o regulaminy i procedury Uniwersytetu Rzeszowskiego (RAG)

Projekt semestralny, *Wybrane zagadnienia współczesnej informatyki*, Etap 3.
Wykład 1: *Generative AI from an Engineer's Perspective*, przykładowy projekt 1.

---

## 1. Cel, zakres i związek z Wykładem 1

**Cel.** Student szuka odpowiedzi na pytania typu „do kiedy złożyć wniosek o stypendium?”
w kilkudziesięciu dokumentach rozproszonych po stronie uczelni (regulaminy, zarządzenia,
strony informacyjne). Celem projektu jest system, który odpowiada na takie pytania po polsku,
**wyłącznie na podstawie dokumentów UR**, z cytowaniem źródła (tytuł, strona, adres URL),
a gdy dokumenty nie zawierają odpowiedzi - odmawia zamiast zgadywać.

**Zakres.**
- korpus: 23 publiczne dokumenty ze strony www.ur.edu.pl (12 PDF, 8 HTML, 3 DOCX), stan na 12.12.2026,
- trzy metody wyszukiwania (słownikowa BM25, semantyczna, hybrydowa) i dwa modele językowe
  (lokalny qwen2.5:7b przez Ollamę oraz komercyjny Gemini 3.8 Flash w darmowym tierze),
- ewaluacja na 30 pytaniach referencyjnych w czterech eksperymentach (E1-E4),
- interfejs: wiersz poleceń (CLI). Interfejs WWW był poza zakresem specyfikacji.

**Związek z Wykładem 1.** Wykład przedstawia model językowy jako *komponent* systemu, którego
ograniczenia (halucynacje, brak wiedzy o lokalnych dokumentach, koszt, opóźnienie) inżynier
musi obejść architekturą. Projekt realizuje dokładnie ten wzorzec: wiedzę dostarcza
wyszukiwanie (retrieval), a model tylko formułuje odpowiedź z dostarczonych fragmentów
(Retrieval-Augmented Generation). Eksperymenty mierzą kompromisy omawiane na wykładzie:
jakość a koszt i czas, model lokalny a komercyjny, wpływ parametrów wyszukiwania.

## 2. Zrealizowana funkcjonalność

| Komenda | Działanie |
|---|---|
| `python -m rag.cli download` | pobiera 23 dokumenty z manifestu do `data/raw/` |
| `python -m rag.cli build-index --all` | ekstrakcja, czyszczenie, podział na chunki, indeksy dla 128/256/512 tokenów |
| `python -m rag.cli ask "pytanie" [--method] [--k] [--llm] [--show-chunks]` | odpowiedź z cytowaniami `[n]` i listą źródeł |
| `python -m rag.cli evaluate --experiment E1/E2/E3 [--limit N]` | eksperymenty, tabele CSV i wykresy |
| `python -m eval.check_questions` | kontrola zbioru pytań referencyjnych |

Przykłady (rzeczywiste odpowiedzi z eksperymentu E2: hybryda, chunk 512, k=5, qwen2.5:7b):

```
> python -m rag.cli ask "W jakim terminie i gdzie składa się wniosek o egzamin komisyjny?"
Student powinien złożyć wniosek o egzamin komisyjny w dziekanacie w ciągu 7 dni od daty
ogłoszenia wyniku egzaminu poprawkowego lub odmowy udzielenia zaliczenia [1].

Źródła:
  [1] Regulamin Studiów na Uniwersytecie Rzeszowskim (od 01.10.2026), s. 24 - https://www.ur.edu.pl/...
[ollama:qwen2.5:7b | hybrid, k=5, chunk=512 | 17.9 s | tokeny: 3991 wej. / 56 wyj.]

> python -m rag.cli ask "Ile kosztuje miejsce parkingowe dla studenta na kampusie?"
Dokumenty nie zawierają odpowiedzi na to pytanie.
[ollama:qwen2.5:7b | hybrid, k=5, chunk=512 | 10.9 s | tokeny: 3523 wej. / 16 wyj.]
```

Zrealizowano wszystkie funkcje ze specyfikacji Etapu 2. **Zmiany zakresu** względem specyfikacji:
- **dodano obsługę DOCX** - trzy kluczowe dokumenty (Regulamin świadczeń, zasady stypendium
  Rektora, zasady obliczania dochodu) uczelnia publikuje tylko w tym formacie,
- **model komercyjny: Gemini zamiast OpenAI/Anthropic** - jako jedyny z rozważanych ma darmowy
  tier bez karty płatniczej, co pozwoliło zrealizować cały projekt bez kosztów. Koszt w E3
  podano według cennika płatnego tieru, żeby porównanie kosztów pozostało miarodajne.

## 3. Koncepcje z wykładu wykorzystane w projekcie

- **RAG** - odpowiedź generowana z fragmentów znalezionych w korpusie, z cytowaniami.
- **Embeddingi** - `intfloat/multilingual-e5-base` (768 wymiarów, wielojęzyczny, działa na CPU);
  model wymaga prefiksów `query: ` / `passage: `, wektory są normalizowane, więc iloczyn
  skalarny w FAISS to podobieństwo kosinusowe.
- **Wyszukiwanie słownikowe BM25** - punkt odniesienia; dobrze radzi sobie z dokładnymi słowami
  z dokumentu (np. „akademik” w tabeli DS), słabo z parafrazą i polską fleksją.
- **Wyszukiwanie hybrydowe, Reciprocal Rank Fusion** - łączenie rankingów wzorem
  `1/(60 + pozycja)`; łączy pozycje, nie wyniki, więc nie wymaga normalizacji skal.
- **LLM jako komponent** - wspólny interfejs dla modelu lokalnego i API, deterministyczne
  ustawienia (temperatura 0, stały seed), kontrola formatu wyjścia (cytowania, zdanie odmowy).
- **Okno kontekstu i tokeny** - chunki liczone tokenizerem modelu embeddingów, okno Ollamy
  zwiększone do 8192 tokenów.
- **Koszt i opóźnienie** - pomiar czasu i tokenów każdej odpowiedzi, koszt według cennika.
- **Halucynacje i odmowa** - instrukcja odmowy i pytania bez odpowiedzi w zbiorze testowym.
- **Ewaluacja** - zbiór referencyjny, metryki automatyczne (recall@k, MRR, pokrycie faktów)
  i ocena ręczna.

## 4. Architektura, decyzje projektowe i technologie

### 4.1 Moduły

```
rag/download.py    pobieranie korpusu wg manifest.yaml
rag/loader.py      ekstrakcja PDF/HTML/DOCX + czyszczenie tekstu
rag/chunker.py     podział na chunki tokenowe z zakładką
rag/indexer.py     embeddingi, FAISS, BM25, chunks.jsonl, meta.json
rag/retriever.py   keyword / semantic / hybrid (RRF)
rag/generator.py   prompt, wywołanie LLM, cytowania, wykrywanie odmowy
rag/llm/           OllamaClient, ApiClient (Gemini), wspólny interfejs LLMClient
rag/cli.py         wiersz poleceń
eval/              metryki, eksperymenty E1-E4, wykresy, kontrola pytań
scripts/           dokumentacja Markdown -> PDF, paczka .zip
tests/             61 testów jednostkowych (pytest), bez sieci i bez pobierania modeli
```

[UZUPEŁNIĆ: diagram architektury z Etapu 2]

### 4.2 Technologie

| Warstwa | Narzędzie |
|---|---|
| Język | Python 3.12 |
| Ekstrakcja | pdfplumber (tekst i tabele), BeautifulSoup4, python-docx |
| Embeddingi | sentence-transformers, `intfloat/multilingual-e5-base`, CPU |
| Indeks wektorowy | faiss-cpu, `IndexFlatIP` (wyszukiwanie dokładne) |
| Wyszukiwanie słownikowe | rank-bm25 (BM25 Okapi) |
| Model lokalny | Ollama, qwen2.5:7b (Q4_K_M) |
| Model komercyjny | google-genai, Gemini 3.8 Flash (darmowy tier) |
| Pozostałe | PyYAML, requests, matplotlib, reportlab (PDF dokumentacji), pytest, Git |

Sprzęt: Intel i5-10500H, 24 GB RAM, RTX 3050 4 GB. Model 7B nie mieści się w całości w 4 GB
VRAM, więc Ollama dzieli go między CPU i GPU (ok. 55/45); generacja ok. 9 tokenów/s.

### 4.3 Najważniejsze decyzje

**Ekstrakcja i czyszczenie**
- Tabele z PDF (harmonogram roku, opłaty) są zamieniane na wiersze `kolumna | kolumna`
  z uzupełnieniem pustych komórek wartością z wiersza powyżej i wydzieleniem wierszy-sekcji -
  bez tego kwota oderwana od nazwy kierunku byłaby bezużyteczna.
- Tekst strony PDF składany jest w kolejności: tekst - tabela - tekst (nie tabele na końcu).
- Nagłówki i stopki usuwane są tylko z pierwszych/ostatnich 2 linii strony i tylko, gdy
  powtarzają się na co najmniej połowie stron i co najmniej 3 razy. Linie porównywane są
  dokładnie: wersja z maskowaniem cyfr usuwała wiersze harmonogramu różniące się tylko datą.
  Efekt na korpusie: 63 usunięte linie (34 numery stron Regulaminu studiów, 7 nagłówków
  i 7 numerów stron Regulaminu DS, nagłówki załączników).
- Reguła łączenia wyrazów przeniesionych z dywizem jest zaimplementowana i przetestowana,
  ale w korpusie nie wystąpił ani jeden taki przypadek.

**Chunking**
- Długość liczona tokenizerem e5 (ten sam, którego używa model), z rezerwą 4 tokenów na
  prefiks `passage: ` i tokeny specjalne - chunk 512 mieści się w limicie 512 tokenów modelu.
- Linie PDF są sklejane w akapity/punkty (złamanie wiersza w PDF to nie koniec zdania),
  akapity dzielone na zdania z listą skrótów (`ust.`, `pkt`, `r.`...). Pierwsza wersja dzieliła
  po liniach PDF i chunki zaczynały się w połowie zdania.
- Krótkie nagłówki („§ 12”, „Rozdział 1”) są doklejane do następnego tekstu.
- Zakładka ok. 15% z całych zdań; gdy ostatnie zdanie jest dłuższe - jego końcówka w słowach.
- Wynik: 1219 / 565 / 276 chunków dla 128 / 256 / 512 tokenów (korpus: 106 897 tokenów).

**Wyszukiwanie**
- `IndexFlatIP` zamiast indeksów przybliżonych: przy ~1200 wektorach nie ma czego przyspieszać,
  a przybliżenie zaburzyłoby porównanie metod.
- BM25 zwraca tylko chunki z dodatnim wynikiem; bez stemmingu (świadome ograniczenie).
- Hybryda: po 50 kandydatów z każdej metody, RRF z k=60.

**Generacja**
- Instrukcje jako wiadomość systemowa, fragmenty `[n] (tytuł, s. X)` i pytanie jako wiadomość
  użytkownika. Wybrane po porównaniu trzech wariantów promptu: wariant z pytaniem przed
  fragmentami skłaniał model do dopisywania rad spoza dokumentów.
- Odmowa = odpowiedź zawierająca ustalone zdanie odmowy; cytowania przy odmowie są pomijane.
- Ollama: okno 8192 tokenów (domyślne 4096 obcinałoby początek promptu, czyli instrukcje),
  limit 512 tokenów odpowiedzi, sekwencje stopu na znaczniki tury czatu - qwen2.5 przy
  tabelach potrafił nie zakończyć odpowiedzi i generować do limitu (ponad 200 s).
- Gemini: odstęp 7 s między zapytaniami i ponawianie po błędach 429/5xx (limity darmowego tieru).

**Ewaluacja**
- Trafność chunka ustalana z cytatu-dowodu (≥50% słów cytatu w tej samej kolejności,
  z tego samego dokumentu), a nie z id chunka - jeden zbiór pytań działa dla każdego rozmiaru.
- Wszystkie odpowiedzi zapisywane po każdym pytaniu w jednym pliku cache; metryki liczone
  z surowych danych przy każdym podsumowaniu.

## 5. Przepływ danych

**Indeksowanie (jednorazowo, ok. 5 min na CPU dla trzech rozmiarów):**
manifest.yaml → pobranie plików → ekstrakcja (PDF strona po stronie, HTML, DOCX) →
czyszczenie → podział na chunki z numerem strony i offsetami → embeddingi e5 →
`faiss.index` + `bm25.pkl` + `chunks.jsonl` + `meta.json` w `indexes/chunk_<rozmiar>/`.

**Pytanie:**
pytanie → (BM25 i/lub embedding `query: ...` → FAISS) → top k chunków (RRF dla hybrydy) →
prompt z ponumerowanymi fragmentami → LLM (Ollama lub Gemini) → odpowiedź z `[n]` →
mapowanie numerów na chunki → lista źródeł: tytuł, strona, URL.

## 6. Instrukcja uruchomienia

Wymagania: Windows/Linux/macOS, Python 3.12, ok. 8 GB RAM (16 GB zalecane dla modelu 7B),
ok. 7 GB miejsca (model językowy 4,7 GB, model embeddingów 1,1 GB).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:7b                      # https://ollama.com
python -m rag.cli download                  # dokumenty nie są dołączone do archiwum
python -m rag.cli build-index --all
python -m rag.cli ask "Ile razy można wziąć urlop krótkoterminowy?" --method hybrid
```

Model komercyjny: darmowy klucz z https://aistudio.google.com/apikey w zmiennej
`GEMINI_API_KEY` lub w pliku `.env` (wzór: `.env.example`), potem `--llm api`.

Testy: `pytest` (61 testów, bez sieci i bez pobierania modeli).

## 7. Wyniki eksperymentów

### 7.1 Zbiór pytań referencyjnych

30 pytań: 20 *single* (odpowiedź w jednym fragmencie), 5 *multi* (wymaga kilku fragmentów,
zwykle z różnych dokumentów), 5 *unanswerable* (korpus nie zawiera odpowiedzi; dwa celowo
bliskie tematycznie treściom korpusu: opłata za legitymację wspomniana bez kwoty,
„stypendium ministra” wymienione tylko jako dochód wyłączony). Pytania obejmują 15 z 23
dokumentów i mieszają język urzędowy z potocznym. Każde pytanie z odpowiedzią ma cytat-dowód
(dokument, strona) i listę kluczowych faktów; kontrola automatyczna potwierdziła, że każdy
cytat występuje na podanej stronie i w indeksie każdego rozmiaru.

Po E1 poprawiono kluczowe fakty dwóch pytań (q24, q25): jeden wariant nie mógł pasować jako całe
słowo („urlopie krótko”), drugi pasował do niemal każdej odpowiedzi („nie”). Odpowiedzi modelu
nie były generowane ponownie - metryki przeliczono z zapisanych odpowiedzi.

### 7.2 Metryki

- **recall@k** - odsetek pytań z odpowiedzią, dla których trafny chunk jest w top k,
- **MRR** - średnia odwrotność pozycji pierwszego trafnego chunka,
- **pokrycie dowodów** (pytania multi) - odsetek wymaganych fragmentów obecnych w top k,
- **pokrycie kluczowych faktów** - odsetek faktów obecnych w odpowiedzi (całe słowa, warianty),
- **poprawne odmowy** (pytania bez odpowiedzi) i **fałszywe odmowy** (pytania z odpowiedzią),
- **cytowania** - odsetek odpowiedzi z cytowaniem i odsetek, w którym cytowany fragment jest trafny,
- czas odpowiedzi (średnia, mediana), tokeny, koszt.

### 7.3 E1: rozmiar chunka i k

Wyszukiwanie semantyczne, model lokalny qwen2.5:7b, 30 pytań na konfigurację (180 odpowiedzi).
Recall, MRR i pokrycie faktów liczone na 25 pytaniach z odpowiedzią, poprawne odmowy na 5 bez odpowiedzi.

| Chunk | k | Recall@k | MRR | Pokrycie dowodów (multi) | Pokrycie faktów | Fałszywe odmowy | Poprawne odmowy | Tokeny wejścia (śr.) | Czas: średnia / mediana |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 3 | 0.76 (19/25) | 0.70 | 0.40 | 0.55 | 16% (4/25) | 100% (5/5) | 781 | 12.6 s / 11.3 s |
| 128 | 5 | 0.80 (20/25) | 0.71 | 0.50 | 0.61 | 12% (3/25) | 100% | 1149 | 13.3 s / 12.4 s |
| 256 | 3 | 0.76 (19/25) | 0.67 | 0.40 | 0.57 | 24% (6/25) | 100% | 1301 | 11.7 s / 9.9 s |
| 256 | 5 | 0.84 (21/25) | 0.69 | 0.40 | 0.69 | 8% (2/25) | 100% | 2010 | 18.0 s / 12.1 s |
| 512 | 3 | 0.92 (23/25) | 0.81 | 0.70 | 0.68 | 16% (4/25) | 100% | 2271 | 18.5 s / 12.2 s |
| **512** | **5** | **0.92 (23/25)** | **0.81** | **0.70** | **0.71** | 12% (3/25) | 100% | 3575 | 14.9 s / 14.4 s |

![E1](../results/E1.png)

**Wnioski.**
- Większy chunk wyraźnie poprawia wyszukiwanie: recall rośnie z 0.76-0.84 do 0.92, a pokrycie
  dowodów dla pytań multi z 0.40 do 0.70. Regulaminy mają długie paragrafy z wyliczeniami;
  mały chunk rozcina odpowiedź, a pytanie i odpowiedź trafiają do różnych fragmentów.
- Większe k pomaga głównie przy małych chunkach (128: 0.76 → 0.80, 256: 0.76 → 0.84);
  przy 512 recall się nie zmienia, ale pokrycie faktów rośnie (0.68 → 0.71).
- Ceną jest kontekst: konfiguracja 512/k=5 wysyła do modelu 4,6 razy więcej tokenów niż 128/k=3.
  Czas rośnie umiarkowanie (mediana 11 → 14 s), bo przy modelu lokalnym dominuje generowanie
  odpowiedzi, a nie przetwarzanie promptu; przy płatnym API różnica tokenów byłaby kosztem.
- Model odmawia w 100% pytań bez odpowiedzi, ale też w 8-24% pytań z odpowiedzią (fałszywe odmowy).
- Do E2 i E3 wybrano 512 tokenów i k=5 (najwyższe pokrycie faktów, przy remisie - recall).
- Różnice rzędu 1 pytania (0.04 w recall) nie są istotne przy 25 pytaniach.

### 7.4 E2: metody wyszukiwania

Chunk 512, k=5, model lokalny. Odpowiedzi dla metody semantycznej pochodzą z E1 (ta sama konfiguracja).

| Metoda | Recall@5 | MRR | Pokrycie dowodów (multi) | Pokrycie faktów: wszystkie / single / multi | Fałszywe odmowy | Poprawne odmowy | Czas (śr.) |
|---|---|---|---|---|---|---|---|
| słownikowa (BM25) | 0.92 | 0.82 | 0.60 | 0.69 / 0.70 / 0.63 | 8% (2/25) | 100% | 19.8 s |
| semantyczna (e5) | 0.92 | 0.81 | 0.70 | 0.71 / 0.75 / 0.53 | 12% (3/25) | 100% | 14.9 s |
| **hybrydowa (RRF)** | **0.92** | 0.81 | **0.80** | **0.82 / 0.87 / 0.63** | 12% (3/25) | 100% | 18.8 s |

![E2](../results/E2.png)

**Wnioski.**
- Identyczny recall@5 (0.92) jest zbiegiem okoliczności: każda metoda chybia przy innych pytaniach.
  BM25 i hybryda nie znajdują q14 (stawka w tabeli opłat) i q15 (terminy rat), semantyczna - q14
  i q16 (termin opłaty za akademik), które BM25 znajduje na 1. pozycji. Metody są komplementarne,
  co uzasadnia ich łączenie.
- Hybryda daje najwyższe pokrycie faktów (0.82 wobec 0.69-0.71) i najwyższe pokrycie dowodów
  dla pytań multi (0.80) - łączenie rankingów dostarcza modelowi więcej różnych trafnych fragmentów.
- BM25 przy chunkach 512 radzi sobie lepiej, niż sugerował podgląd na chunkach 128 (recall 0.64):
  długi fragment zawiera więcej słów pytania, co częściowo kompensuje brak stemmingu.
- Poprawne odmowy: 100% dla każdej metody.
- Do E3 wybrano metodę hybrydową.

### 7.5 E3: model lokalny a komercyjny

[UZUPEŁNIĆ: ocena ręczna, trafność cytowań, czas średni i mediana, koszt na pytanie]

### 7.6 E4: analiza błędów

[UZUPEŁNIĆ: przyczyny błędów (retrieval / generacja / brak odmowy / zbędna odmowa / ekstrakcja),
porównanie oceny ręcznej z pokryciem faktów]

Obserwacje zebrane w trakcie pracy, do uwzględnienia w analizie:
- pytanie z nazwą potoczną („urlop dziekański” zamiast „urlop krótkoterminowy”): wyszukiwanie
  zwraca właściwy paragraf, a qwen2.5:7b odmawia - błąd generacji, nie wyszukiwania,
- wiersz tabeli opłat (stawka za godzinę na kierunku) nie trafia do top 5 w żadnej metodzie -
  jeden wiersz wśród ok. 100 podobnych,
- qwen2.5:7b przy fragmentach z tabelami bywa, że przechodzi na język chiński i nie kończy
  odpowiedzi.

## 8. Ograniczenia i możliwy rozwój

**Ograniczenia**
- Ekstrakcja: wielopoziomowe nagłówki tabel mogą zostać źle przypisane do wartości;
  python-docx pomija automatyczną numerację list w DOCX; HTML i DOCX nie mają numerów stron.
- BM25 bez stemmingu - polska fleksja obniża skuteczność wyszukiwania słownikowego.
- Model lokalny 7B: wrażliwy na nazwy potoczne, czasem nie kończy odpowiedzi; Ollama nie jest
  w pełni powtarzalna mimo temperatury 0 i stałego seeda (cache kontekstu zmienia obliczenia
  przy decyzjach „na granicy”).
- Zbiór 30 pytań przygotowała jedna osoba - wyniki są orientacyjne, różnice rzędu
  jednego-dwóch pytań (3-7 punktów procentowych) nie są istotne.
- Korpus to stan z 12.12.2026; strona uczelni zmienia adresy i wersje dokumentów.
- Darmowy tier Gemini: limity zapytań; treści zapytań mogą być wykorzystane przez Google
  (tu bez znaczenia - dokumenty są publiczne).

**Możliwy rozwój**
- lematyzacja dla BM25 (np. Morfeusz/spaCy dla polskiego),
- reranker (cross-encoder) na kandydatach z hybrydy,
- większy polski model lokalny (np. Bielik) lub kwantyzacja mieszcząca się w VRAM,
- automatyczna aktualizacja korpusu ze strony uczelni,
- interfejs WWW lub czat na stronie uczelni.
