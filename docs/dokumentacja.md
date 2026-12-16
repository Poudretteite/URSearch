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
| `python -m rag.cli evaluate --experiment E1/E2/E3/E4 [--limit N]` | eksperymenty, tabele CSV i wykresy (E4: analiza ocen) |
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
  i ocena treści odpowiedzi.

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
eval/              metryki, eksperymenty E1-E4, wykresy, kontrola pytań i progu trafności
scripts/           dokumentacja Markdown -> PDF, diagram, paczka .zip
tests/             62 testy jednostkowe (pytest), bez sieci i bez pobierania modeli
```

![Architektura](architektura.png)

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
  Po wyczerpaniu limitu dziennego program kończy pracę od razu, a przy następnym uruchomieniu
  wznawia od brakujących odpowiedzi.

**Ewaluacja**
- Trafność chunka ustalana z cytatu-dowodu (≥50% słów cytatu w tej samej kolejności,
  z tego samego dokumentu), a nie z id chunka - jeden zbiór pytań działa dla każdego rozmiaru.
- Wszystkie odpowiedzi zapisywane po każdym pytaniu w jednym pliku cache; metryki liczone
  z surowych danych przy każdym podsumowaniu.
- W E3 drugi model dostaje zapisane wyniki wyszukiwania pierwszego, więc oba odpowiadają na
  podstawie identycznych fragmentów.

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

Testy: `pytest` (62 testy, bez sieci i bez pobierania modeli).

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
- Przy progu trafności z eksperymentu (50% słów cytatu) większy chunk daje wyższy recall
  (0.92 wobec 0.76-0.84), ale część tej przewagi to skutek łagodnego progu - patrz tabela niżej.
  Przy progu 90% konfiguracje 256/k=5 i 512/k=5 mają ten sam recall (0.84). Chunk 512 zachowuje
  wyższy MRR (0.72 wobec 0.64) i pokrycie dowodów multi (0.50 wobec 0.40).
- Większe k pomaga głównie przy małych chunkach (128: 0.76 → 0.80, 256: 0.76 → 0.84);
  przy 512 recall się nie zmienia, ale pokrycie faktów rośnie (0.68 → 0.71).
- Ceną jest kontekst: konfiguracja 512/k=5 wysyła do modelu 4,6 razy więcej tokenów niż 128/k=3.
  Czas rośnie umiarkowanie (mediana 11 → 14 s), bo przy modelu lokalnym dominuje generowanie
  odpowiedzi, a nie przetwarzanie promptu; przy płatnym API różnica tokenów byłaby kosztem.
- Model odmawia w 100% pytań bez odpowiedzi, ale też w 8-24% pytań z odpowiedzią (fałszywe odmowy).
- Do E2 i E3 wybrano 512 tokenów i k=5 (najwyższe pokrycie faktów, przy remisie - recall).
- Przewaga 512/k=5 nad 256/k=5 w pokryciu faktów (0.71 wobec 0.69) to mniej niż jedno pytanie.
  Przy płatnym API rozsądnym wyborem byłoby 256/k=5: podobna jakość, o 44% mniej tokenów wejścia.
- Różnice rzędu 1 pytania (0.04 w recall) nie są istotne przy 25 pytaniach.

**Czułość na próg trafności.** Długi chunk łatwiej przekracza próg 50%, bo zawiera więcej
przypadkowo pasujących słów (np. w q13 i q25 za trafny uznano fragment bez właściwej odpowiedzi).
Dlatego te same zapisane wyniki przeliczono dla ostrzejszego progu (`python -m eval.threshold_check`):

| Chunk | k | Metoda | Recall, próg 50% | Recall, próg 90% | MRR, próg 90% | Pokrycie multi, próg 90% |
|---|---|---|---|---|---|---|
| 128 | 3 | semantyczna | 0.76 | 0.72 | 0.61 | 0.40 |
| 128 | 5 | semantyczna | 0.80 | 0.76 | 0.62 | 0.50 |
| 256 | 3 | semantyczna | 0.76 | 0.72 | 0.61 | 0.40 |
| 256 | 5 | semantyczna | 0.84 | 0.84 | 0.64 | 0.40 |
| 512 | 3 | semantyczna | 0.92 | 0.76 | 0.70 | 0.50 |
| 512 | 5 | semantyczna | 0.92 | 0.84 | 0.72 | 0.50 |
| 512 | 5 | słownikowa | 0.92 | 0.84 | 0.72 | 0.60 |
| 512 | 5 | hybrydowa | 0.92 | 0.84 | 0.67 | 0.60 |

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
- Hybryda daje najwyższe pokrycie faktów (0.82 wobec 0.69-0.71, czyli równowartość ok. 3 pytań
  z 25). Przewaga nie wynika z samego recall, który jest równy przy obu progach; przy progu 90%
  hybryda i BM25 mają też równe pokrycie dowodów multi (0.60). Część różnicy to zachowanie modelu
  na tych samych dowodach (np. q01 i q04: fragment na 1. pozycji, a odpowiedzi różne).
- BM25 przy chunkach 512 radzi sobie lepiej, niż sugerował podgląd na chunkach 128 (recall 0.64):
  długi fragment zawiera więcej słów pytania, co częściowo kompensuje brak stemmingu.
- Poprawne odmowy: 100% dla każdej metody.
- Do E3 wybrano metodę hybrydową.

### 7.5 E3: model lokalny a komercyjny

Chunk 512, k=5, wyszukiwanie hybrydowe, 30 pytań na model. Oba modele dostały identyczne fragmenty
(30/30 pytań), więc różnice wynikają z generacji, a nie z wyszukiwania.

| Miara | qwen2.5:7b (lokalny) | Gemini 3.8 Flash (API) |
|---|---|---|
| Odpowiedzi poprawne | 23/30 (77%) | 24/30 (80%) |
| Częściowo poprawne | 5/30 (17%) | 4/30 (13%) |
| Błędne | 2/30 (7%) | 2/30 (7%) |
| Poprawne: single / multi / bez odpowiedzi | 16/20, 2/5, 5/5 | 17/20, 2/5, 5/5 |
| Pokrycie faktów (automatyczne) | 0.82 | 0.83 |
| Poprawne cytowania (ocena treści) | 16/21 (76%) | 23/23 (100%) |
| Fałszywe odmowy | 3/25 (12%) | 2/25 (8%) |
| Czas: średnia / mediana | 18.8 s / 16.9 s | 59.4 s / 43.6 s |
| Czas: najkrótszy / najdłuższy | 9.0 s / 62.3 s | 2.6 s / 223.1 s |
| Tokeny wejścia / wyjścia (śr.) | 3649 / 57 | 3168 / 513 (z tokenami „thinking”) |
| Koszt faktyczny | 0 USD | 0 USD (darmowy tier) |
| Koszt według cennika | nie dotyczy | 0.129 USD za 30 pytań, ok. 0.0043 USD za pytanie |

Cennik płatnego tieru: 0.75 USD za 1 mln tokenów wejścia i 3.75 USD za 1 mln tokenów wyjścia.

**Sposób oceny.** Oceny (poprawna / częściowa / błędna), poprawność cytowań i przyczyny błędów
przygotował asystent AI (Claude), porównując każdą odpowiedź z odpowiedzią wzorcową i z treścią
cytowanych fragmentów. Ocena nie była ślepa: model, który udzielił odpowiedzi, był znany.
Uzasadnienia są w kolumnie `notes` pliku `results/E3_answers.csv`.

**Wnioski.**
- Jakość treści jest praktycznie taka sama: różnica to jedno pytanie (q08) na 30. Przy tych samych
  fragmentach mały model lokalny wystarcza do większości pytań o regulaminy.
- Wyraźna różnica dotyczy cytowań. Model lokalny w 5 z 21 ocenionych odpowiedzi wskazał fragment,
  który nie potwierdza treści (np. q04: poprawna kwota, zły numer źródła). W Gemini takich
  przypadków nie było. W systemie, w którym użytkownik ma sprawdzać źródło, to istotna wada.
- Modele inaczej zachowują się przy niepełnych dowodach. W q23 brakowało fragmentu z datą graniczną
  egzaminów komisyjnych: qwen podał błędną datę, a Gemini napisał, że dokumenty jej nie określają.
- Gemini był w tym pomiarze wolniejszy i bardzo nierówny (2.6-223 s). Czas nie zależał wyraźnie od
  długości odpowiedzi, a serwer często zwracał błąd 503 (przeciążenie), więc prawdopodobną
  przyczyną jest obciążenie darmowego tieru. Wyniku nie należy przenosić na płatne API.
- Oba modele odmówiły we wszystkich 5 pytaniach bez odpowiedzi.
- Odpowiedź Gemini na q25 jest ucięta w pół zdania przez limit 2048 tokenów wyjścia, który obejmuje
  też tokeny „thinking”. To jedyny taki przypadek; odpowiedzi nie generowano ponownie.

### 7.6 E4: analiza błędów

Przyczyny odpowiedzi ocenionych jako częściowe lub błędne:

| Przyczyna | qwen2.5:7b | Gemini 3.8 Flash |
|---|---|---|
| Wyszukiwanie (brak potrzebnego fragmentu w top 5) | 6 | 6 |
| Zbędna odmowa | 1 | 0 |
| Generacja | 0 | 0 |
| Brak odmowy | 0 | 0 |
| Ekstrakcja | 0 | 0 |
| **Razem** | **7** | **6** |

Przyjęto zasadę: jeśli potrzebnego fragmentu nie było w top 5, przyczyną jest wyszukiwanie, nawet
gdy model dodatkowo popełnił błąd. Dotyczy to q23 i q25 w modelu lokalnym, który brak fragmentu
zastąpił nieprawdziwą informacją.

Sześć błędów wyszukiwania to te same pytania w obu modelach:

| Pytanie | Czego zabrakło w top 5 | Skutek |
|---|---|---|
| q13 | paragraf o podaniu promptu przy użyciu AI | odpowiedź niepełna |
| q14 | wiersz tabeli opłat ze stawką dla kierunku | odmowa (Gemini), sam numer źródła (qwen) |
| q15 | fragment zasad opłat o ratach | odmowa w obu modelach |
| q21 | tabela z wysokością świadczeń | termin poprawny, brak kwoty |
| q23 | data graniczna egzaminów komisyjnych | qwen podał błędną datę |
| q25 | wykluczenie stypendium przy wpisie warunkowym | qwen: błędny wniosek; Gemini: brak jasnej odpowiedzi |

**Wnioski.**
- Wąskim gardłem jest wyszukiwanie, nie model językowy: odpowiada za 12 z 13 ocen gorszych niż
  „poprawna”. Wymiana modelu na lepszy prawie nie zmienia wyniku.
- Recall@5 = 0.92 oznacza tylko 2 chybione pytania, a ocena treści pokazuje 6. Powody są dwa:
  recall jest spełniony, gdy znaleziono choć jeden z wymaganych fragmentów (q21, q23, q25), oraz
  łagodny próg 50% słów cytatu uznaje fragment podobny, ale bez odpowiedzi (q13).
- Najtrudniejsze są pytania multi (2/5 w obu modelach): jedno zapytanie musi trafić w fragmenty
  z różnych dokumentów. Pomogłoby rozbicie pytania na części albo większe k z rerankerem.
- Stawka dla konkretnego kierunku (q14) nie trafiła do top 5 w żadnej metodzie przy chunku 512:
  to jeden wiersz wśród ok. 100 podobnych.
- Zbędna odmowa (q08, qwen): model podał poprawną treść i dopisał zdanie odmowy. Podobnie
  zachowywał się w próbach z nazwą potoczną („urlop dziekański” zamiast „urlop krótkoterminowy”):
  właściwy paragraf był znaleziony, a model odmawiał.

**Zgodność oceny treści z pokryciem faktów.** Średnie pokrycie faktów w grupach ocen:

| Ocena | qwen2.5:7b | Gemini 3.8 Flash |
|---|---|---|
| poprawna | 0.97 (18) | 0.97 (19) |
| częściowa | 0.60 (5) | 0.58 (4) |
| błędna | 0.00 (2) | 0.00 (2) |

W nawiasach liczba pytań z odpowiedzią. Metryka automatyczna dobrze porządkuje odpowiedzi, więc
nadaje się do porównywania konfiguracji w E1 i E2. Nie wykrywa jednak sprzecznej odmowy (q08:
pokrycie 1.0, ocena częściowa), a poprawną odpowiedź innymi słowami potrafi zaniżyć (q24 w modelu
lokalnym i q20 w Gemini: pokrycie 0.5, ocena poprawna).

## 8. Ograniczenia i możliwy rozwój

**Ograniczenia**
- Ekstrakcja: wielopoziomowe nagłówki tabel mogą zostać źle przypisane do wartości;
  python-docx pomija automatyczną numerację list w DOCX; HTML i DOCX nie mają numerów stron.
- BM25 bez stemmingu - polska fleksja obniża skuteczność wyszukiwania słownikowego.
- Model lokalny 7B: wrażliwy na nazwy potoczne, czasem nie kończy odpowiedzi; Ollama nie jest
  w pełni powtarzalna mimo temperatury 0 i stałego seeda (cache kontekstu zmienia obliczenia
  przy decyzjach „na granicy”).
- Zbiór ma tylko 30 pytań - wyniki są orientacyjne, różnice rzędu
  jednego-dwóch pytań (3-7 punktów procentowych) nie są istotne.
- Korpus to stan z 12.12.2026; strona uczelni zmienia adresy i wersje dokumentów.
- Próg trafności 50% słów cytatu jest łagodny i zawyża recall długich chunków (tabela w 7.3).
- Oceny w E3 i E4 przygotował asystent AI, a nie niezależni oceniający; ocena nie była ślepa.
- Darmowy tier Gemini: 20 zapytań na dobę i częste błędy 503, przez co E3 trwał trzy dni; treści zapytań mogą być wykorzystane przez Google
  (tu bez znaczenia - dokumenty są publiczne).
- Windows Smart App Control może sporadycznie blokować bibliotekę faiss (niepodpisany plik DLL).

**Możliwy rozwój**
- lematyzacja dla BM25 (np. Morfeusz/spaCy dla polskiego),
- reranker (cross-encoder) na kandydatach z hybrydy i rozbijanie pytań złożonych na części -
  według E4 to poprawa wyszukiwania dałaby najwięcej,
- większy polski model lokalny (np. Bielik) lub kwantyzacja mieszcząca się w VRAM,
- automatyczna aktualizacja korpusu ze strony uczelni,
- interfejs WWW lub czat na stronie uczelni.
