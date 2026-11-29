# Wnioski z ewaluacji agenta PDF (etapy 00–09)

Stan na 2026-11-24. Zbiór: `questions_v3.json`, 279 pytań (249 do dokumentów, 30 ogólnych).
Model: Qwen3-8B IQ4_XS, embedding: EmbeddingGemma-300M, sędzia: ten sam Qwen3-8B.
Wyniki: `agent_lg_pdf_search/eval/results/<etap>/<data_godzina>/`.

## Wyniki etapów

| Etap | Zmiana | Sędzia | Po korekcie błędów sędziego | page_hit* | Puste odp. | s/pytanie |
|---|---|---|---|---|---|---|
| 00_baseline_v3 | punkt wyjścia (pypdf) | 23,7% | 25,5% | 39% | 23 | 18,9 |
| 01_router | router: dokumenty / wiedza ogólna | 31,3% | 33,5% | 39% | 25 | 15,9 |
| 02_docling_ocr | Docling + OCR (RapidOCR) | 38,5% | 39,9% | 50% | 22 | 15,9 |
| 03_vlm_image_captions | opisy obrazków z Qwen3-VL-4B | 41,4% | 42,1% | 55% | 28 | 17,3 |
| 04_doc_name_embed | nazwa PDF w wektorze fragmentu | 45,2% | 47,3% | 65% | 39 | 32,6 |
| 05_no_thinking | odpowiedzi bez myślenia | 42,3% | 43,4% | 65% | 0 | 3,2 |
| 06_thinking_4096 | myślenie, limit 4096 tokenów | 47,3% | — | 65% | 17 | 41,8 |
| 07_chunks_500 | fragmenty 500 tokenów, zakładka 100 (było 200/50) | **53,2%** | — | 64% | 10 | 33,3 |
| 08_thinking_budget_512 | budżet myślenia 512 tokenów | 52,0% | — | 64% | 0 | 18,5 |
| 09_doc_summary_embed | streszczenie PDF-a w wektorze fragmentu (odrzucone) | 47,7% | — | 62% | 0 | 33,8 |

\* page_hit = czy wśród 5 znalezionych fragmentów jest strona z odpowiedzią (pytania do dokumentów).

Wynik wg typu pytania (sędzia):

| Typ | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 |
|---|---|---|---|---|---|---|---|---|---|---|
| pure-text (78) | 35 | 35 | 53 | 51 | 50 | 41 | 53 | 53 | 49 | 47 |
| table (55) | 9 | 11 | 9 | 9 | 27 | 22 | 29 | 53 | 50 | 40 |
| scan (37) | 0 | 0 | 27 | 35 | 38 | 38 | 41 | 41 | 41 | 41 |
| figure (21) | 0 | 5 | 10 | 19 | 14 | 24 | 14 | 19 | 19 | 19 |
| chart (10) | 0 | 0 | 0 | 30 | 20 | 20 | 20 | 10 | 10 | 10 |
| layout (7) | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 14 | 14 | 0 |
| not-answerable (41) | 83 | 80 | 68 | 71 | 76 | 61 | 78 | 83 | 85 | 76 |
| general (30) | 0 | 67 | 70 | 73 | 73 | 90 | 77 | 77 | 77 | 77 |

## 1. Myślenie (thinking)

- **Wyłączenie myślenia pogarsza odpowiedzi z dokumentów.** Na tych samych pytaniach, na które 04 dało niepustą odpowiedź: 04 = 52,5%, 05 (bez myślenia) = 47,1%, 06 = 53,3%.
  Najbardziej tracą: pure-text (50→41), table (27→22) i not-answerable (76→61). Bez myślenia model częściej zmyśla odpowiedź, zamiast przyznać, że dokumenty jej nie zawierają.
- **Bez myślenia lepiej idą pytania ogólne źle skierowane do dokumentów** (05: 75% vs 06: 25% na tych 8 pytaniach). Model bez myślenia odpowiada z wiedzy mimo zakazu w prompcie, a myślący trzyma się zasady „tylko z dokumentów” i pisze „Documents do not cover it”.
- **Bez myślenia jest ~13× szybciej** (3,2 s vs 41,8 s na pytanie; 36 vs 1025 tokenów odpowiedzi) i nie ma pustych odpowiedzi.
- **Najlepszy wynik daje myślenie z limitem 4096** (06: 47,3%, +2,1 pkt vs 04). 06 nie jest gorsze od 04 w żadnym typie pytań.

### Gdzie bez myślenia było lepiej (05 vs 06, pytanie po pytaniu)

05 trafił, a 06 nie: **16 pytań**. Odwrotnie: **30**. Te 16 dzieli się na:

- **Pytania ogólne źle skierowane do dokumentów (4).** Np. „Najwyższy szczyt w Polsce?”, „Kiedy Polska weszła do UE?”.
  Myślący model pisze „Documents do not cover it”. Model bez myślenia odpowiada z wiedzy („Rysy”), ale **dokleja zmyślony przypis** do niezwiązanego PDF-a („[…pdf p. 6]”).
  Sędzia to zalicza, ale to łamanie zasady „tylko z dokumentów”. Lepszy wynik, gorsze zachowanie.
- **Proste liczenie i odczyt jednej liczby (5).** Np. „Ile quizów jest w całym kursie?” (05: 6, dobrze; 06: „cztery”, bo policzył tylko te widoczne we fragmentach), „Ile załączników ma dokument?” (06 zsumował załączniki z dwóch różnych PDF-ów: 10 zamiast 5), Netflix: koszt najmu 34,7 mln (06 wybrał inną liczbę z tej samej strony).
  Myślenie „przekombinowuje”: dzieli, sumuje, interpretuje pytanie szerzej niż trzeba.
- **Myślenie skończyło limit (2).** Costco: zobowiązania długoterminowe i liczba odkupionych akcji. 06 dał pustą odpowiedź po 4096 tokenach, 05 odpowiedział od razu (raz dobrze, raz na tyle, że sędzia zaliczył).
- **Rysunki (2).** Np. „Czy oba modele lodówki mają pojemnik na jajka?” — 05: „yes”, 06: „no”. Przy opisach obrazków myślenie nie pomaga, oba tryby zgadują.
- **Szum sędziego (2–3).** Prawie identyczne odpowiedzi ocenione różnie (np. numer sprawy 515,2012: 05 = 1, 06 = 0).

Wniosek: myślenie pomaga, gdy trzeba odmówić (not-answerable: 06 wygrywa 9 razy) albo wyciągnąć coś z dłuższego tekstu (pure-text: 06 wygrywa 12 razy). Szkodzi przy prostym liczeniu i odczycie jednej wartości oraz gdy kończy mu się limit.

### Czas myślenia

- **Myślenie to prawie cały czas odpowiedzi:** w 06 średnio 1025 tokenów wyjścia na pytanie (bez myślenia: 36), przy ~29 tok/s. Mediana 582 tokenów, 10% pytań myśli ponad 2588 tokenów.
- **Długie myślenie nie pomaga** — trafność wg długości wyjścia:

  | Tokeny wyjścia | Pytań | Trafność |
  |---|---|---|
  | ≤512 | 125 | 74% |
  | 513–1024 | 70 | 36% |
  | 1025–2048 | 44 | 25% |
  | 2049–4095 | 23 | 17% |
  | 4096 (pusta odp.) | 17 | 0% |

  To korelacja, nie przyczyna: trudne pytania (brak strony w kontekście) wywołują długie myślenie. Ale ponad połowa pytań myśli dłużej niż 512 tokenów przy niskiej trafności.
- **Budżet 512 tokenów ściąłby ~57% czasu evalu** (to część czasu przypadająca na tokeny powyżej 512).
- **Jak ograniczyć myślenie:** `llama-server` (lokalny build 10842) ma `--reasoning-budget N` i `--reasoning-budget-message`. Po wyczerpaniu budżetu wstrzykuje wiadomość i zamknięcie myślenia, a model dalej pisze odpowiedź. Qwen zaleca wiadomość: „Considering the limited time by the user, I have to give the solution based on the thinking directly now.” Od buildu b9982 działa też pole w żądaniu `reasoning_budget_tokens`, więc budżet można dać tylko odpowiedziom, a sędziemu zostawić bez limitu.
  Źródła: PR llama.cpp #20297 i #23116, raport Qwen3 (arXiv 2505.09388, sekcja 4.3). Publicznych liczb dokładności dla Qwen3-8B przy 512–1024 tokenach nie ma; trzeba zmierzyć na własnym evalu.

### Etap 08: budżet myślenia 512 tokenów (pomiar)

- **Wynik prawie bez zmian: 52,0% vs 53,2% w 07 (−1,2 pkt), za to 44% szybciej** (33,3→18,5 s na pytanie, 900→472 tokenów wyjścia) i **zero pustych odpowiedzi** (było 10).
- Pytanie po pytaniu vs 07: lepiej 5, gorzej 9.
  - Lepiej: 3 pytania, które w 07 skończyły limit 4096 i dały pustą odpowiedź (np. Best Buy: 978 sklepów — teraz dobrze).
  - Gorzej naprawdę (4): wskaźniki finansowe liczone w kilku krokach (Amazon ROA, EBITDA Costco, current/total liabilities Costco) i liczenie quizów (3 zamiast 2). Ucięte myślenie nie zdążyło policzyć albo uznało, że danych brak.
  - Gorzej przez szum sędziego (4–5): odpowiedzi 07 i 08 prawie identyczne, a ocena różna (np. SOLO → `DecoupledSOLOHead`, „słowo w zielonym polu” → obie „do not cover it”).
- Typy: pure-text 53→49, table 53→50, not-answerable 83→85; reszta bez zmian.
- Wniosek: 512 to rozsądny kompromis, gdy liczy się czas. Strata dotyczy tylko obliczeń wielokrokowych. Do sprawdzenia: budżet 1024, który powinien je odzyskać przy wciąż krótkim czasie.
- Budżet działa przez pole żądania `reasoning_budget_tokens`; po ucięciu model sam kończy myślenie i pisze odpowiedź (`</think>` nie jest potrzebny). Sędzia myśli bez budżetu.

## 2. max_tokens i timeouty

- **Puste odpowiedzi biorą się z limitu max_tokens, nie z timeoutu.** Myślenie zjada cały limit i na odpowiedź nic nie zostaje.
  W 06 wszystkie 17 pustych miało dokładnie 4096 tokenów wyjścia. Przy limicie 2048 (04) pustych było 39.
- **Timeoutów nie było w żadnym etapie** (0 wierszy ERROR, 0 „timeout”). W 06 limit czasu odpowiedzi podniesiono do 300 s; 28 pytań trwało ponad 120 s, więc przy starym timeoucie 120 s część z nich by padła.
- **Pusta odpowiedź = zmarnowany czas:** w 06 średnio 142 s na pustą vs 35 s na niepustą.
- **Puste odpowiedzi kosztują wynik:** 06 na niepustych ma 50,4%. Pozostałe 17 pustych to głównie tabele (5), scany, rysunki i not-answerable (po 3).
- **Kontekst nie był problemem:** maks. ~1140 tokenów wejścia przy `-c 8192`.

## 3. Wyszukiwanie (embedding + parser)

- **Największy zysk dało lepsze czytanie PDF-ów**, nie model:
  - Docling + OCR: scany 0→27%, page_hit 39→50%;
  - opisy obrazków: wykresy 0→30%;
  - nazwa PDF w wektorze: tabele 9→27%, page_hit 55→65%.
- **Wyszukiwanie to główne ograniczenie.** W 06 strona z odpowiedzią nie trafia do kontekstu w 35% pytań do dokumentów. Wtedy trafność spada do 12%; gdy trafia — 50%.
- **Większe fragmenty (07: 500/100 zamiast 200/50) dały +5,9 pkt** (47,3→53,2%), najwięcej w tabelach: 29→53%.
  - page_hit się nie zmienił (65→64%). Zysk nie bierze się z lepszego szukania, tylko z tego, że trafiony fragment zawiera całą tabelę albo cały akapit, a nie jego kawałek.
  - Pytanie po pytaniu vs 06: lepiej 30, gorzej 14. Z 30 lepszych 14 to raporty finansowe (wskaźniki liczone z dwóch pozycji bilansu, które teraz są w jednym fragmencie).
  - Wykresy 20→10% i layout 0→14% to zmiana o 1 pytanie — za mało pytań, by to coś znaczyło.
  - Kontekst urósł 848→2012 tokenów wejścia, a odpowiedź jest szybsza (41,8→33,3 s), bo model krócej myśli (1025→900 tokenów wyjścia) i rzadziej kończy limit (17→10 pustych). Maks. wejście 2635 tokenów + 4096 wyjścia mieści się w 8192.
  - Spot-check 8 nowych trafień: wszystkie poprawne.
- **Najsłabiej szuka się** layoutu (page_hit 29%), rysunków (57%) i wykresów (60%); najlepiej czystego tekstu (72%).

## 4. Router

- Kieruje dobrze 97% pytań. Wszystkie pytania do dokumentów idą do dokumentów.
- **Błędy dotyczą tylko pytań ogólnych:** 8 z 30 trafia do dokumentów (np. „Kto odkrył penicylinę?”, „Co znaczy HTTP?”). Wtedy myślący model odpowiada „dokumenty tego nie obejmują” (25% trafności vs 95% przy dobrym skierowaniu).

## 5. Model odpowiadający (Qwen3-8B)

- Gdy ma właściwą stronę, odpowiada dobrze w połowie przypadków (50%).
- Najsłabsze typy: wykresy i rysunki (14–20%), layout (0%), tabele (29%). Odczyt informacji z obrazu i struktury tabeli przez tekst opisu jest słaby.
- Dobrze rozpoznaje pytania bez odpowiedzi (not-answerable 78% w 06), ale tylko z myśleniem.

## 6. Przyczyny złych odpowiedzi (06, 131 błędnych pytań do dokumentów)

| Przyczyna | Liczba | Udział |
|---|---|---|
| właściwa strona nie trafiła do kontekstu | 63 | 48% |
| strona trafiła, model odpowiedział źle | 68 | 52% |
| — w tym: model twierdzi, że dokumenty tego nie obejmują | 17 | |
| — w tym: pusta odpowiedź (limit tokenów) | 9 | |

Do tego 9 błędów na pytaniach not-answerable (model zmyślił odpowiedź) i 7 na ogólnych (głównie złe skierowanie routera).

## Znane problemy

- **Te same dane w dwóch PDF-ach → agent wypisuje je dwa razy.** Gdy dwa dokumenty zawierają tę samą listę (np. kopia albo nowsza wersja tego samego pliku), fragmenty z obu trafiają do top-5, a model łączy je w jedną odpowiedź: 10 pozycji zamiast 5. W 06: „Ile załączników ma dokument?” → 10 zamiast 5.
  - Przyczyna: wyszukiwanie nie wie, z którego dokumentu ma odpowiadać, a prompt nie każe trzymać się jednego źródła.
  - Możliwe poprawki: wybór dokumentu przez streszczenia (niżej); w prompcie „jeśli te same dane są w kilku dokumentach, podaj je raz i wskaż źródło”; usuwanie prawie identycznych fragmentów przed podaniem do modelu.
- **Wybór dokumentu po nazwie pliku jest słaby.** Nazwy bywają losowe (`scan_8f3a….pdf`) albo nie pasują do słów z pytania (Amazon vs `AMZN_10K.pdf`). Twardy filtr (LLM albo słowa wybierają jeden PDF) ryzykuje wskazanie złego dokumentu — wtedy odpowiedź jest stracona.
  - Lepszy kierunek: **krótkie streszczenie każdego PDF-a** (firma, rok, typ, temat; 1–2 zdania z pierwszych stron, generowane raz przy budowie indeksu).
  - Wariant A (rekomendowany na etap 09): streszczenie dopisane do tekstu embeddingu każdego fragmentu (dziś jest tam sama nazwa pliku). Bez twardego wyboru, więc bez ryzyka złego dokumentu. Rozwija etap 04 (nazwa PDF w wektorze: tabele 9→27%).
  - Wariant B: dwa poziomy — wyszukiwanie po streszczeniach podbija (nie filtruje) wyniki fragmentów z pasujących dokumentów. Do rozważenia, jeśli A nie wystarczy.
  - Zasięg wariantu A wg lejka z sekcji 8: celuje w 37 błędów „właściwy PDF poza top-5” (30% błędów w 08). **Nie pomoże 48 pytaniom „this document” bez nazwy** — pytanie nie niesie nic, co pasowałoby do streszczenia. Efekt mierzyć `doc_hit` offline (sekundy), nie tylko pełnym evalem (±5,9 pkt).

## 7. Sędzia

- **Można mu ufać:** ręcznie sprawdziłem wszystkie 1674 werdykty z etapów 00–05. Pomylił się w 32 (1,9%).
- **Myli się głównie na niekorzyść agenta** (29 z 32). Odrzuca dobre odpowiedzi, gdy:
  - lista ma dodatkowe pozycje ponad oczekiwane;
  - sformułowanie jest inne („Kot śpi na sofie” zamiast „na kanapie”).
- Zaniża wynik o 1–2 pkt w każdym etapie podobnie, więc **kolejność etapów i różnice między nimi są wiarygodne**.
- W 06 (10 nowych odpowiedzi sprawdzonych ręcznie) jeden wątpliwy werdykt na korzyść agenta.
- Szczegóły: `agent_lg_pdf_search/eval/judge_audit/` (`checks.csv`, `errors.csv`).

## 8. Diagnoza miernika i lejek błędów (analiza 2026-11-25, etap 08)

### Istotność różnic

- Przy 279 pytaniach przedział ufności 95% wyniku to **±5,9 pkt**. Różnice między etapami trzeba sprawdzać testem par (McNemar), nie porównując procentów.
- Istotne (p<0,05): 00→01 (+24/−3), 01→02 (+37/−17), 06→07 (+30/−14), łącznie 04→07 (+35/−13, p=0,002).
- **Nieistotne:** 02→03 (p=0,13), 03→04 (p=0,10), 04→05 (p=0,31), 05→06 (p=0,054), **07→08 (+5/−9, p=0,42)**. Kierunek jest wiarygodny, wielkość efektu — nie.
- Typy chart (10), layout (7), figure (21) są za małe: 1 pytanie = 5–14 pkt. Wniosków per typ dla nich nie wyciągać.
- Przy temperature 0 przebieg jest deterministyczny: 07 i 08 dały 173 identyczne odpowiedzi, sędzia ocenił je różnie tylko raz. Szum to wrażliwość sędziego na sformułowanie, nie losowość.

### Miernik wyszukiwania zawyża wynik

- `page_hit` liczy trafienie **dowolnej** z oczekiwanych stron. Pytań wielostronicowych jest 80 z 208 odpowiadalnych.
  W 08: trafiony dokument 82%, dowolna strona 64%, **wszystkie strony 54%**.
- Pytania wielostronicowe z `page_hit`: 37% trafności (jednostronicowe 69%). Gdy są wszystkie strony: 47%, gdy część: 19%.
- `evaluate.py` (recall@k) liczy się na starych 30 pytaniach `questions.json`, nie na v3. **Nie wiadomo, ile stron leży na miejscach 6–50** — a od tego zależy sens rerankera.

### Pytania źle postawione w korpusie 32 PDF-ów

- **48 z 249** pytań do dokumentów odnosi się do „this document / the report / the slide” bez nazwy (np. „What year is the report for?”). W MMLongBench-Doc pytanie zadaje się do jednego PDF-a; u nas agent szuka w 32.
- Trafność na nich 33% vs 52% na pozostałych (61% na pytaniach z nazwą firmy/dokumentu). Część błędów to wina zbioru, nie agenta.
- 11 z nich to not-answerable: brak odpowiedzi w „swoim” PDF-ie nie wyklucza odpowiedzi w innym z 32 (niesprawdzone).

### Lejek błędów (08, 122 błędne ze 208 odpowiadalnych)

| Etap | Liczba | Udział |
|---|---|---|
| właściwy PDF nie trafił do top-5 | 37 | 30% |
| PDF trafił, strona nie | 26 | 21% |
| trafiła część stron (pyt. wielostronicowe) | 17 | 14% |
| wszystkie strony są, model odmawia („do not cover”) | 16 | 13% |
| wszystkie strony są, odpowiedź zła | 26 | 21% |

- **65% błędów to wyszukiwanie** (w tym 30% już na poziomie wyboru dokumentu), 35% to model.
- Przy braku właściwego PDF-a w top-5 trafność 3%, przy PDF-ie bez strony 28%, przy stronie 56%.
- **Model częściej odmawia, niż zmyśla:** 60 z 208 odpowiedzi na pytania odpowiadalne to odmowa (23 przy trafionej stronie), a na 41 not-answerable zmyślił tylko 6.

### Krzywa recall@k na v3 (A1, indeks 500/100, 208 pytań z odpowiedzią)

`python -m agent_lg_pdf_search.eval.evaluate --questions agent_lg_pdf_search/eval/questions_v3.json --k 50 --label v3_chunk500_k50` (12 s, bez LLM). Wynik: `results/v3_chunk500_k50_temp_00_1.json`.

| k | właściwy PDF | dowolna strona | wszystkie strony |
|---|---|---|---|
| 1 | 73% | 46% | 35% |
| 5 | 82% | 64% | 54% |
| 10 | 84% | 72% | 62% |
| 20 | 87% | 79% | 71% |
| 50 | 89% | 85% | 77% |

- Wartości przy k=5 zgadzają się z etapem 08 (82/64/54%), więc miernik offline odtwarza to, co widzi agent.
- **Reranker ma co robić:** między miejscem 6 a 20 leży +15 pkt stron (64→79%) i +17 pkt kompletów stron (54→71%). Przy przeliczniku 50% vs 12% to do ok. +6 pkt wyniku, gdyby reranker wyniósł je wszystkie do top-5 (górna granica).
- Najwięcej zyskałyby tabele (page 69→91% przy k=20) i scany (76→89%). Layout prawie nie rośnie (29→43%) — to nie problem kolejności, tylko treści fragmentów.
- **11% pytań nie ma właściwego PDF-a nawet w top-50.** Tego reranker nie naprawi — to cel etapu 09 (streszczenia) i BM25.

### Nowe kolumny dla wszystkich etapów (A2)

`results.db`: kolumny `doc_hit`, `all_pages_hit`, `refusal`, `ill_posed`, widok `stage_compare` z nowymi procentami i tabela `stage_pairs` (McNemar dla kolejnych etapów). Stare przebiegi uzupełnił `eval/backfill_hits.py` — dla każdego znalazł indeks z jego fragmentami i sprawdził, że przeliczony `page_hit` jest identyczny z zapisanym (00_baseline_pypdf pominięty: inny zbiór pytań).

| Etap | sędzia | bez 48 źle postawionych | PDF w top-5 | dowolna strona | wszystkie strony | odmowy na pyt. z odp. |
|---|---|---|---|---|---|---|
| 00_baseline_v3 | 23,7 | 22,2 | 55,8 | 39,4 | 30,3 | 49,5 |
| 02_docling_ocr | 38,5 | 39,6 | 76,9 | 49,5 | 40,9 | 32,2 |
| 04_doc_name_embed | 45,2 | 47,6 | 82,2 | 65,4 | 50,5 | 19,2 |
| 05_no_thinking | 42,3 | 44,6 | 82,2 | 65,4 | 50,5 | 35,1 |
| 06_thinking_4096 | 47,3 | 50,2 | 82,2 | 65,4 | 50,5 | 20,2 |
| 07_chunks_500 | 53,2 | 56,3 | 81,7 | 64,4 | **53,8** | 24,5 |
| 08_thinking_budget_512 | 52,0 | 55,7 | 81,7 | 64,4 | 53,8 | 27,9 |
| 09_doc_summary_embed | 47,7 | 51,5 | 77,4 | 62,0 | 51,9 | 28,8 |

- **Etap 07 jednak poprawił wyszukiwanie:** `page_hit` stoi (65→64%), ale komplet stron wzrósł 50,5→53,8%. Większe fragmenty częściej obejmują wszystkie strony pytania wielostronicowego.
- **Docling (02) dał najwięcej w wyborze dokumentu:** PDF w top-5 55,8→76,9%. Od 04 ta liczba stoi na ~82% — kolejne etapy jej nie ruszały.
- **Odmowy rosną, gdy myślenie jest krótsze:** 20% (06, 4096) → 24,5% (07) → 27,9% (08, budżet 512); bez myślenia 35%. Ucięte myślenie częściej kończy się „do not cover”.
- `refusal` to regex („documents do/does not cover/contain/provide/mention/include/specify”) — przybliżenie, liczy też odpowiedzi częściowe.

### BM25 i hybryda RRF (pomiar offline 2026-11-27, 208 pytań z odpowiedzią)

`python -m agent_lg_pdf_search.eval.hybrid --index <indeks>` (ok. 25 s, bez LLM). BM25 jest napisany w `eval/hybrid.py` (k1=1,5, b=0,75), bez nowej zależności. Fuzja RRF (k=60) z wagą BM25 `w`. Wynik: `results/retrieval_offline/hybrid_v3_v5.json`.

| Wariant (embedding z indeksu 07/08) | PDF@5 | strona@5 | wszystkie@5 | strona@10 | strona@20 |
|---|---|---|---|---|---|
| sam embedding | 82% | 64% | 54% | 72% | 78% |
| sam BM25 (tekst fragmentu) | 73% | 55% | 45% | 59% | 63% |
| RRF, BM25 na tekście, w=1 | 81% | 64% | 50% | 70% | 79% |
| **RRF, BM25 na streszczeniu + tekście, w=0,25** | 82% | **69%** | 56% | 74% | 79% |
| RRF, BM25 na streszczeniu + tekście, w=0,5 | 82% | 69% | 54% | 74% | 79% |

- **Sam BM25 przegrywa z embeddingiem** we wszystkim, a zwykłe RRF (w=1) nic nie daje, a nawet psuje komplety stron (54→50%).
- **Pomaga dopiero BM25 ze streszczeniem PDF-a w tekście i niską wagą:** strona@5 64→69% (+12/−3, McNemar p=0,035). Komplety stron i wybór PDF-a bez istotnej zmiany (all@5 +7/−3, p=0,34).
- Nazwa pliku w BM25 nic nie zmienia. Powodu nie sprawdzałem; część nazw to hashe (`0e94b4….pdf`), ale nie wszystkie (`AMAZON_2017_10K.pdf`).
- Wagę dobrałem na tym samym zbiorze, jako najlepszy z sześciu wariantów RRF, więc +5 pkt jest raczej górną granicą, a p=0,035 nie jest skorygowane o ten wybór. W przeliczeniu (+10 pkt strony → +3,8 pkt wyniku) to ok. +2 pkt wyniku, czyli poniżej progu istotności pełnego evalu (±5,9).

**Etap 09 (streszczenie w embeddingu) pogarsza wyszukiwanie.** Na indeksie z reembedem (`index.json`, 2026-11-27 00:41) sam embedding daje PDF@5 82→77%, strona@5 64→62% i wszystkie@5 54→51% (zgodnie z `results/v3_09_docsummary_k50_temp_00_1.json`). Streszczenie ma te same 1–2 zdania w każdym fragmencie PDF-a, więc fragmenty jednego dokumentu mogą się upodabniać do siebie (hipoteza, nie sprawdzona). To samo streszczenie lepiej działa w BM25, gdzie dodaje tylko słowa kluczowe (firma, rok). Na indeksie 09 najlepsza hybryda (w=0,5) daje strona@5 67%, czyli mniej niż indeks 07 + BM25 (69%).

**Gdzie streszczenie pomaga, a gdzie szkodzi (test offline 2026-11-27, kopie indeksu w katalogu tymczasowym).** Pytania podzielone na: z nazwą firmy/dokumentu (49), „this document” (37 z `ill_posed_v3.json`), pozostałe (122). Warianty „bez nazwy” symulują losowe nazwy plików.

| Tekst do wektora | z nazwą: strona@5 / wszystkie@5 / strona@20 | pozostałe: PDF@5 / strona@20 |
|---|---|---|
| nazwa + fragment (07/08) | 73 / 61 / 98 | 82 / 78 |
| nazwa + streszczenie + fragment (09) | 71 / 57 / 92 | **75 / 71** |
| sam fragment (losowa nazwa) | 61 / 37 / 80 | 82 / 78 |
| streszczenie + fragment (losowa nazwa) | **69 / 57 / 92** | 76 / 75 |

- **Przy losowych nazwach streszczenie prawie zastępuje nazwę pliku:** wszystkie@5 37→57%, strona@20 80→92% na pytaniach z nazwą firmy. Pomysł jest słuszny dla prawdziwych dokumentów z losowymi nazwami.
- **W naszym zbiorze nazwy plików mówią wszystko, czego trzeba** (AMAZON_2017_10K…), a pytania bez nazwy nie mają czego dopasować do streszczenia. Dlatego 09 nic nie zyskuje, a traci na pytaniach o treść (PDF@5 82→75%): 60 tokenów streszczenia rozmywa treść fragmentu, krótka nazwa nie.
- **Pole `title:` EmbeddingGemma zamiast dopisku w tekście** (prefiks `title: <…> | text: <fragment>`, dziś zawsze `title: none`):

  | Tekst do wektora | wszystkie: PDF@5 / strona@5 / strona@20 | z nazwą: strona@5 / wszystkie@5 | pozostałe: PDF@5 / strona@20 |
  |---|---|---|---|
  | nazwa + fragment (07/08) | 82 / 64 / 79 | 73 / 61 | 82 / 78 |
  | `title: nazwa` | 80 / 64 / 79 | 78 / 61 | 81 / 78 |
  | `title: streszczenie` (losowa nazwa) | 78 / 63 / 79 | **78 / 59** | 77 / **78** |
  | `title: nazwa. streszczenie` | 77 / 62 / 78 | 73 / 59 | 76 / 75 |

  - `title: streszczenie` przy losowych nazwach dorównuje nazwie pliku na pytaniach z nazwą firmy i nie psuje strony@20 na pozostałych (78 vs 71 przy streszczeniu w tekście). PDF@5 na pozostałych wciąż spada (82→77).
  - Na tym zbiorze żaden wariant nie bije 07/08; różnice to 1–5 pytań, poniżej istotności. Dla prawdziwych PDF-ów z losowymi nazwami najlepszy kandydat to `title: streszczenie`.
- PDF@5 na pytaniach z nazwą jest 100% nawet bez nazwy pliku — dokument rozpoznaje się po treści; nazwa/streszczenie pomaga dopiero w wyborze strony wewnątrz niego.
- Streszczenia: Qwen3-8B bez myślenia, wejście = pierwsze 4000 znaków + co n-ty nagłówek `#` (do 2000 znaków). W pierwszej wersji 3 z 32 miały wymyślony rok (np. „2023” w PDF-ie, w którym jest tylko 2007), mimo zakazu w prompcie. Pomogła kontrola w kodzie: rok spoza tekstu → jedna poprawka z podaniem tego roku. Wynik: 0 z 32.

**Pełny eval etapu 09 (2026-11-27, `results/09_doc_summary_embed/2026-11-27_0042`) jest zgodny z pomiarem offline (różnica na granicy istotności): etap odrzucony.**

- Sędzia 52,0→47,7% (−4,3 pkt), McNemar względem 08: 8 lepszych, 19 gorszych, p=0,052. To na granicy istotności, ale kierunek zgadza się z wyszukiwaniem: PDF w top-5 81,7→77,4%, dowolna strona 64,4→62,0%, wszystkie strony 53,8→51,9%.
- Najwięcej straciły tabele (50→40%) i not-answerable (85→76%). Z 19 pogorszeń 4 to utracona strona, a 6 ma stronę w obu etapach: zmienił się zestaw pozostałych fragmentów.
- 0 błędów połączenia, 0 pustych odpowiedzi. Czas 18,5→33,8 s/pytanie (mediana 20→32,5 s) — przyczyny nie ustaliłem; serwer czatu był uruchomiony na nowo (4 sloty), budżet myślenia działa (odmowy 27,9→28,8%, jak w 08).
- Wycofane: `embedded_text` znów składa tylko nazwę + fragment, `PARSER` wrócił do `…+docname`, `eval/index.json` przywrócony z `index_v5_chunks500.json` (identyczny z 08). Indeks 09 zachowany jako `eval/index_v6_docsummary.json`, streszczenia w `eval/summaries.json` (kopia w folderze wyników) — funkcja `summarize` zostaje do BM25 lub `title:`.

### Reranker Qwen3-Reranker-0.6B (pomiar offline, zakończony 2026-11-29, 208 pytań)

`eval/rerank.py`, indeks 07/08, 30 kandydatów na metodę, reranker Q8_0 na CPU. Hybryda = RRF z BM25 na streszczeniu + tekście, w=0,25. Wynik: `results/retrieval_offline/rerank_v3_c30.json`.

| Wariant | PDF@5 | strona@1 | strona@5 | wszystkie@5 | strona@10 | wszystkie@10 |
|---|---|---|---|---|---|---|
| sam embedding | 82% | 46% | 64% | 54% | 72% | 62% |
| hybryda | 82% | 47% | 69% | 56% | 74% | 62% |
| embedding + reranker | 81% | 46% | 69% | 56% | 75% | 64% |
| hybryda + reranker | 81% | 47% | 70% | 57% | 76% | 65% |

- **Reranker nie daje istotnej poprawy.** Względem samego embeddingu strona@5 +19/−9 (McNemar p=0,087), wszystkie@5 +17/−12 (p=0,46), strona@1 +17/−17.
- **Na hybrydzie nic istotnego nie dokłada:** strona@5 +14/−12 (p=0,85), wszystkie@5 +16/−13 (p=0,71). Hybryda daje podobny wynik za milisekundy.
- **Koszt:** 73 s na pytanie (mediana 73,3 s) na tym CPU.
- Górna granica z pomiaru top-k (+15 pkt strony między 6. a 20. miejscem) nie została osiągnięta: reranker dał +5 pkt.
- Powtórzenie nie jest bitowo identyczne: przy ponownym liczeniu 3 z 208 pytań (1., 3. i 8.) mają inną listę kandydatów, o fragmenty na granicy 30. miejsca. Przyczyny nie ustaliłem; 3 pytania to najwyżej 1,4 pkt, więc wniosku to nie zmienia. Przez to ponowne uruchomienie wymaga serwera :8084.
- Wniosek: w tej postaci nie wdrażać. Nie sprawdzano większego rerankera, innej liczby kandydatów, własnej instrukcji w prompcie ani pełnego evalu z sędzią.

### Czego ewaluacja nie mierzy

- **Poprawności cytowań** — 206 odpowiedzi w 08 ma przypis do PDF-a, nikt nie sprawdza, czy strona się zgadza (w 05 były zmyślone przypisy).
- **Rozmowy wieloturowej** — agent trzyma historię, a eval zadaje każde pytanie w nowym wątku.
- **Dokumentów po polsku i własnych PDF-ów** — wszystkie pytania do dokumentów są po angielsku z MMLongBench; PDF-y z `agent_lg_pdf_search/pdf/` (np. CPIK W06) nie mają ani jednego pytania. Po polsku są tylko pytania ogólne.
- **Audytu sędziego dla 06–08** — ręcznie sprawdzone są etapy 00–05; kolumna `correct` w `answers.xlsx` jest pusta, audyt leży w `judge_audit/`.

## Kierunki dalszej poprawy

Research z 2026-11-25. Kolejność: od najtańszych i najpewniejszych. Przelicznik z naszych danych: każde +10 pkt trafienia strony w top-5 to ok. +3,8 pkt wyniku na pytaniach do dokumentów (50% przy trafieniu, 12% przy pudle).

| # | Zmiana | Koszt | Czego dotyczy / dowód |
|---|---|---|---|
| 1 | **Próbkowanie zalecane przez Qwen** w trybie myślenia: temperature 0.6, top_p 0.95, top_k 20 (teraz temperature 0) | zero | Karta Qwen3-8B: „DO NOT use greedy decoding” przy myśleniu — powoduje powtórzenia i bardzo długie myślenie. Możliwa przyczyna pustych odpowiedzi. Wynik przestaje być deterministyczny → kilka powtórzeń evalu. |
| 2 | **Budżet myślenia** (`reasoning_budget_tokens`) | zero | Etap 08. Krótsze odpowiedzi, mniej pustych. |
| 3 | **Streszczenie PDF-a w tekście embeddingu fragmentu** (zamiast filtra po nazwie pliku — patrz „Znane problemy”) | przebudowa indeksu | Celuje w sumowanie z dwóch różnych PDF-ów i część pudeł wyszukiwania. |
| 4 | **Hybryda BM25 + embedding (RRF)** | CPU, ms; `rank_bm25` | Anthropic: −49% pudeł wyszukiwania razem z kontekstem fragmentu. Pytania o lata, nazwy, liczby z tabel są „słownikowe”, BM25 je łapie. |
| 5 | **Nagłówki kontekstu fragmentu** (tytuł, ścieżka nagłówków z Doclinga, strona) | niski | Tańsza wersja „contextual retrieval” Anthropic (−35% pudeł w wersji z LLM). |
| 6 | **Reranker Qwen3-Reranker-0.6B** na CPU (`llama-server --reranking`): 20–30 kandydatów → 5 | średni (kilkadziesiąt s/pytanie, szacunek) | MLDR 50→67 vs sam embedder. bge-reranker-v2-m3 słabszy od samego embeddera. Ryzyko: część plików GGUF jest zepsuta (stałe wyniki). |
| 7 | **Całe strony zamiast fragmentów** (szukaj fragmentami, podaj 2–4 strony) | kontekst 16k + KV q8_0 | Celuje w „liczy tylko to, co widzi we fragmencie”. M3DocRAG: 1→4 strony +2,5 pkt. |
| 8 | **VLM czyta obraz strony** dla wykresów, rysunków, layoutu | średni–wysoki (zamiana modelu na GPU) | MMLongBench-Doc, GPT-4o: obraz strony vs tekst z OCR — wykresy 45 vs 29, rysunki 44 vs 22, layout 46 vs 23. To dokładnie nasze najsłabsze typy. |
| 9 | Router: przykłady w prompcie albo decyzja po wyniku wyszukiwania (niski wynik → wiedza ogólna) | zero | 8 z 30 pytań ogólnych idzie do dokumentów. |
| 10 | Lepszy embedding Qwen3-Embedding-0.6B | przebudowa indeksu | ok. +2 pkt MMTEB retrieval vs EmbeddingGemma — mniej niż 4 i 6. |
| 11 | Sędzia: porównanie deterministyczne dla liczb i dat, sędzia bez myślenia | niski | Mniej szumu; protokół MMLongBench-Doc wyciąga najpierw krótką odpowiedź. |

Odpuszczone na teraz: HyDE (wyniki mieszane, bywa gorszy niż oryginalne pytanie), wizualne wyszukiwanie ColPali/ColQwen (nie mieści się w 6 GB VRAM, sam nie wygrywa z tekstowym RAG).

Źródła: karta Qwen/Qwen3-8B (HF); Anthropic „Contextual Retrieval” (2024); Qwen3-Reranker-0.6B (HF); MMLongBench-Doc (arXiv 2407.01523); M3DocRAG (arXiv 2411.04952); raport EmbeddingGemma (arXiv 2509.20354).

## Punkt odniesienia: wyniki innych na MMLongBench-Doc (research 2026-11-28)

Nikt nie publikuje układu jak nasz (Qwen3-8B, tekst, top-5 fragmentów, 32 PDF-y przeszukiwane naraz, sędzia LLM). Najbliższe punkty dotyczą pełnego zbioru (1062 pytania, 130 PDF-ów, jeden PDF na pytanie) i oficjalnego scorera:

| System | Ustawienie | Acc |
|---|---|---|
| Sonnet 4.5, top-5 BM25 | tekstowy RAG | 40,7 (wykresy 42,5, rysunki 26,7) |
| Sonnet 4.5, top-5 BGE-M3 + rerank Cohere | tekstowy RAG | 47,2 |
| Sonnet 4.5, tekst MinerU całego PDF-a | tekst w kontekście | 48,0 (wykresy 25,3, tabele 61,6) |
| Qwen3.5-9B, top-5 Nem-CE + Scout | RAG | 56,4 |
| GPT-4o + OCR Tesseract | tekst | 30,1 |
| GPT-4o / GPT-4.1, obrazy stron | VLM | 46,3 / 49,7 |
| Claude 4.5 Opus, obrazy stron | VLM | 61,9 |
| Sonnet 4.5, agent z 6 narzędziami | agent | 62,5 |
| DocLens + Gemini-2.5-Pro | agent | 67,6 |
| Człowiek | — | 65,8 |

- Nasze 52,0% (etap 08) mieści się w przedziale tekstowych RAG-ów z Claude (40–48%), ale **liczby nie są porównywalne wprost**: sędzia LLM jest łagodniejszy od oficjalnego scorera (SimpleDoc: wynik sędziego > 60,8 z oficjalnego scorera), podzbiór jest inny, a my dokładamy dystraktory z 31 innych PDF-ów.
- Wniosek: tekstowy RAG traci na wykresach i rysunkach także z Claude (17–30%), czyli to ograniczenie wejścia, nie modelu. Zgadza się to z kierunkiem 8 (VLM).
- Retrieval Hit@5: BM25 65,6, BGE-M3 70,8. Wyszukiwanie to duża część strat także u innych.
- Uczciwe porównanie: przepuścić nasze odpowiedzi przez oficjalny scorer MMLongBench-Doc.

Źródła: Empirical Study (arXiv 2609.29933), DocLens (arXiv 2511.11552), DocDancer (arXiv 2601.05163), benchmarklist.com/benchmarks/mmlongbench_doc (agregator, z drugiej ręki). Nie znaleziono wyników dla GPT-5 ani o1/o3.
