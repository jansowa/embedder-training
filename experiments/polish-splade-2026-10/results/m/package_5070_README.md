# Paczka dla 5070: model 124M po nocy 18/19.11.2026

**Ta paczka zastępuje `transfer-5070-20261119.tar`**, zbudowaną przed pomiarem zup (tamta nie ma wyników zup i kandydata wybierała bez nich).
Utworzona 19.11.2026 03:33 na 3060. Kod: FlagEmbedding `c4e72a7da73fcc5e147637bb21f4285454c316ab` (gałąź `small-splade-distill`), kuchnia `c3ee707` (narzędzia kopania są tam niezacommitowane, dlatego jadą jako pliki).

## W

**`W: spełniony`**

- d3m (`arm-b1-rc-d3m-bias010`): trec-covid 69.11, średnia 19 zadań 56.703
- R-c'-d3 (`arm-b1-rc-d3-bias010`): trec-covid 68.42, średnia 19 zadań 56.652
- różnica: 19 zadań +0.051, trec-covid +0.690
- reguła (decyzja z 18.11 wieczorem, bez progów szumu): W jest spełniony, gdy d3m ma wyższą średnią 19 zadań niż R-c'-d3, z dowolną przewagą. Ta sama zasada wybiera kandydata. Według wcześniejszej reguły z progami (trec-covid +1,5 albo 19 zadań +0,1) W nie byłby spełniony.

## Kandydat w punkcie 2

`models/soup-b1-rcd-d3m-fact20-bias010`: soup R-c'-d3 + d3m + fact20. Najlepszy kandydat 124M na 19 zadaniach po nocy: 56.738 (R-c'-d3 56.652, wydany model 82M 56.435). Z tego samego kandydata (surowe wagi `soup-b1-rcd-d3m-fact20`) startuje runda 2 na 3060.

Postać: pierwsza forma w limitach (≤ 410 wymiarów/dokument, ≤ 16 807 postingów/zapytanie), bias wpieczony pod oboma kluczami (`lm_head.bias` i `lm_head.decoder.bias`), średnia biasu głowy -1.3802. Próg formy to końcówka nazwy (`-bias010` = 0,10): bias przesunięty o −(e^próg − 1). Surowe wagi odzyskasz, dodając e^próg − 1 do obu kluczy.

## Wyniki nocy (reżim quantized, nDCG@10)

| candidate | measured form | tiny10 | heldout8 | trec-covid | mean of 19 tasks | vs the frozen model | mean of 11 tasks (tiny10 + trec-covid) | vs the frozen model | dims/doc | dims/query | postings/query | within the limits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| frozen full model A (82 M) | `soup-v20-dqf-bias015` | 65.06 | 43.64 | 72.48 | 56.435 | reference | 65.738 | reference | 371.4 | 123.0 | 13945 | yes |
| **soup R-c'-d3 + d3m + fact20** | `soup-b1-rcd-d3m-fact20-bias010` | 65.65 | 44.03 | 69.31 | 56.738 | +0.303 | 65.982 | +0.243 | 391.9 | 133.6 | 16199 | yes |
| **the dose3 round of R-c' on negatives mined by R-c' itself** | `arm-b1-rc-d3m-bias010` | 65.69 | 43.92 | 69.11 | 56.703 | +0.268 | 65.997 | +0.258 | 385.0 | 130.3 | 15697 | yes |
| **R-c' after the dose3 round (negatives of the 82 M miner)** | `arm-b1-rc-d3-bias010` | 65.59 | 44.01 | 68.42 | 56.652 | +0.217 | 65.843 | +0.104 | 389.3 | 132.7 | 16355 | yes |
| fact20 arm from the start of R-c' | `arm-b1-rc-fact20-bias011` | 65.54 | 43.89 | 68.24 | 56.569 | +0.134 | 65.787 | +0.049 | 379.1 | 133.2 | 16007 | yes |
| soup R-c'-d3 + d3m | `soup-b1-rcd-d3m-bias010` | 65.65 | - | 68.92 | - | - | 65.944 | +0.206 | 389.3 | 131.9 | 15939 | yes |
| soup R-c'-d3 + fact20 | `soup2-b1-rcd-fact20-bias010` | 65.58 | - | 68.75 | - | - | 65.865 | +0.126 | 393.0 | 135.0 | 16533 | yes |

Kolumny: forma mierzona, tiny10, heldout8, trec-covid, średnia 19 zadań (tiny10 + heldout8 + trec-covid) i różnica do wydanego modelu 82M, średnia 11 zadań (tiny10 + trec-covid), wymiary/dokument, wymiary/zapytanie, postingi/zapytanie, czy w limitach. Kreska w kolumnie 19 zadań = brak heldout8 (zupy poza najlepszą mają tylko tiny10 i trec-covid). Odniesienie: R-c'-d3 `arm-b1-rc-d3-bias010` = 56.652 na 19 zadaniach.

Średni bias głowy zup (składniki ok. −1,27; zupy scalane z kopii z oboma kluczami): soup2-b1-rcd-fact20 -1.2750; soup-b1-rcd-d3m -1.2751; soup-b1-rcd-d3m-fact20 -1.2750

## Kontrola kopania (własne negatywy R-c'-d3 dla wierszy dose3, przed treningiem d3m)

- wiersze: 60385, zapytania i pozytywy identyczne z dose3; górnik `models/arm-b1-rc-d3-bias000`; nauczyciel: ensemble: mean(models/soup-v9b, OPI-PIB/PolDense-400M cosine x 84.19)
- negatywy nowe względem starych wierszy: 55,2 %
- wiersze z negatywem ocenionym wyżej niż pozytyw: nowe 11,4 %, stare 11,3 %
- P(pozytyw) nauczyciela przy T=2, mediana: nowe 0,851, stare 0,855; udział powyżej 0,95: nowe 0,294, stare 0,298; mediana marginesu: nowe 5,25, stare 5,28
- górnik stawia pozytyw na pierwszym miejscu w 87,6 % wierszy (nauczyciel: 89,2 %)
- pochodzenie negatywów: 301307 najlepszych, 299232 losowych z top-60, 3311 spoza okna długości; pule: squadv2-v2 19008, karoljez-strict_fast_v1 24409, default 11627

## Zawartość

1. `models/arm-b1-rc-s1p4`: koniec etapu 1 R-c' (200 000 wierszy MS MARCO-pl), surowe wagi z oboma kluczami biasu (średnia -1.2746), ta sama postać, z której startowały R-c'-d3 i d3m.
2. `models/soup-b1-rcd-d3m-fact20-bias010`: kandydat, patrz wyżej.
3. `datasets/msmarco-rc/units/unit-01..13.jsonl` (311080 wierszy: zapytanie + jeden pozytyw, bez negatywów) i `rows.json` (jak powstały: filtr 23,5, wykluczenia zapytań benchmarku i dose3).
4. `datasets/arms/n5-plus-kj-mined-dose3.jsonl` (60385 wierszy, negatywy górnika 82M r2v12, oceny starego zespołu).
5. `tools/kitchen/bridge/`: `splade_mine_and_score.py` oraz importowane przez niego `splade_mine_row_negatives.py`, `dense_teacher_scores.py`, `splade_teacher_scores.py` (do wgrania do `bridge/` kuchni; test w `tools/kitchen/tests/`). `tools/FlagEmbedding/scripts/`: `reranker_rows.py`, `splade_index_cost_asym.py` z importowanym `splade_index_cost.py`, `swap_splade_teacher.py`. `tools/rows_control.py`: kontrola wierszy po kopaniu (`python tools/rows_control.py STARE.jsonl NOWE.jsonl WYNIK.json`; nowe wiersze muszą mieć obok plik `.mined.json` narzędzia). `tools/queue-m/`: skrypty kolejki m (m.in. `biased2` w `b2_common.sh`, `mine_rows` i `derive_cfg` w `m_common.sh`).
   `cost-sample/data/`: próbka kosztu indeksu (1350 pasaży i 1350 zapytań z tiny10, dokładnie te teksty, na których liczono koszt naszych modeli); `cost-sample/reference/`: wyniki z 3060 do porównania.
6. `configs/`: etap 1 R-c' (`b1_rc_s1p1..4.yaml` i wersje `_gc`), runda dose3 (`b1_rc_d3.yaml`, `b1_rc_d3_gc.yaml`) i d3m. `code/FlagEmbedding-small-splade-distill.bundle`: całe repozytorium jako git bundle (HEAD `c4e72a7da73fcc5e147637bb21f4285454c316ab`); `code/git-log.txt`, `code/uncommitted.txt`.
7. Nauczycieli nie ma w paczce, patrz „Nauczyciele".
8. Ten plik. `SHA256SUMS` obejmuje wszystkie pliki paczki.

Dodatki spoza listy: `datasets/msmarco-rc/mined/` (wszystkie 13 porcji z negatywami górnika 82M r2v12 i ocenami starego zespołu; porcje 1-8 to wiersze etapu 1 R-c') oraz `datasets/arms/n5-plus-kj-mined-dose3-mrcd.jsonl` (wiersze dose3 z negatywami wykopanymi przez R-c'-d3, na nich trenowano d3m).

## Przepis kopania i oceniania

Narzędzie `bridge/splade_mine_and_score.py` robi kopanie i oceny w jednym przebiegu. Ustawienia domyślne są przepisem dose3:

- 10 negatywów na wiersz: 5 najlepszych i 5 losowych z top-60 górnika, w oknie długości 0,5–2,0 długości pozytywu;
- pule osobno dla grup (zbiór, tłumaczenie); dla porcji MS MARCO-pl pulą są pozytywy jej własnych wierszy (ok. 24 900 pasaży na porcję 25 000 wierszy);
- oceny: średnia soup-v9b (SPLADE) i PolDense-400M (kosinus × stała skala 84.19441654567078, bf16); skali nie dopasowuj na nowo;
- górnik musi być wczytany z kopii z oboma kluczami biasu (patrz „Pułapki").

Porcja MS MARCO-pl (tak powstały `mined/unit-*.jsonl`, tam górnikiem był r2v12):

```
python bridge/splade_mine_and_score.py --student models/GORNIK-bias000 --splade-teacher models/soup-v9b \
    --dense-teacher OPI-PIB/PolDense-400M --rows units/unit-09.jsonl --dense-scale 84.19441654567078 \
    --dense-cache CACHE/unit-09 --output mined/unit-09.jsonl
```

Wiersze dose3 (tak powstały wiersze d3m; pula uzupełniona pasażami `n5-plus-kj-tens400.jsonl`, który jest w paczce z 14.11):

```
python bridge/splade_mine_and_score.py --student models/arm-b1-rc-d3-bias000 --splade-teacher models/soup-v9b \
    --dense-teacher OPI-PIB/PolDense-400M --rows datasets/arms/n5-plus-kj-mined-dose3.jsonl \
    --pool-rows datasets/arms/n5-plus-kj-tens400.jsonl --dense-scale 84.19441654567078 --dense-cache cache/dense_pool/pd400 \
    --output datasets/arms/n5-plus-kj-mined-dose3-mrcd.jsonl
```

Najpierw próba z `--limit 300`. Po kopaniu kontrola: `tools/rows_control.py` (odsetek nowych negatywów, statystyki nauczyciela, jak często górnik stawia pozytyw na pierwszym miejscu).

## Konfiguracje i kod dla 124M

- Etap 1 R-c': 4 segmenty po 50 000 wierszy (porcje 1-2, 3-4, 5-6, 7-8 po kopaniu), każdy jedną epokę z własnym rozgrzaniem, segment k startuje z modelu segmentu k−1 (pierwszy z `kd-rbase-v2-dqf-full`); lr 2e-5, batch 2 × 16 kroków akumulacji, KL przy T=2, 10 negatywów. Runda dose3: 2 epoki z `arm-b1-rc-s1p4`.
- Na karcie 8 GB potrzebne były wersje `_gc`: `gradient_checkpointing: true`, `splade_fused_head: exact`, `splade_pooling_chunk_size: 8`, `fp16: true`. Na 16 GB wersje bez `_gc` różnią się tylko nagłówkiem i `gradient_checkpointing`.
- Zmiany trenera potrzebne dla 124M są w bundlu: `b7e56bc` (głowa SPLADE z rzadkim gradientem, `splade_fused_head`), `96839e0` (cięcie rzadkiego kroku wstecz głowy/dekodera na kawałki, żeby model jeszcze nierzadki zmieścił się w pamięci), `6f260e6` (szybka głowa do kodowania). Wgranie: `git fetch code/FlagEmbedding-small-splade-distill.bundle small-splade-distill` w repozytorium na 5070, potem `git checkout c4e72a7da73fcc5e147637bb21f4285454c316ab` albo scalenie.
- `runs_dir`, `train_data` i `architectures` w konfiguracjach to ścieżki z 3060.

## Nauczyciele

- soup-v9b jest już na 5070 (paczka z 14.11). SHA256 `models/soup-v9b/model.safetensors`: `8d11b5090ca968be772c3aac5f525b7b88638b4338408ea08886ceefbfa89f78`. Kopia użyta dziś na 3060: `8d11b5090ca968be772c3aac5f525b7b88638b4338408ea08886ceefbfa89f78` (zgodna z paczką z 14.11).
- PolDense-400M: publiczny na HF jako `OPI-PIB/PolDense-400M` (sprawdzone 18.11 bez tokenu: HTTP 200), więc nie ma go w paczce. Wersja użyta na 3060: snapshot `56c65740d4fe82fc5e6c46438b550a7c82b29e1b`, SHA256 `model.safetensors`: `0cdcf2b4c33f4bb9f955cd70f6213f26a7e87258dc1c2884f428e522ded27f8f`.

## Koszt indeksu

Liczby wymiary/zapytanie i postingi/zapytanie pochodzą z próbki 1 350 pasaży i 1 350 zapytań (po 150 z każdego z 9 katalogów tiny10; oba testy allegro-faq po 75 zapytań), losowanie z ziarnem 42, reguła aktywności round(w × 100) > 0. `cost-sample/data/` zawiera dokładnie tę próbkę w układzie katalogów PIRB, więc oba narzędzia dają na niej te same liczby co na 3060:

```
python scripts/splade_index_cost.py --device cuda --per-task 150 --batch-size 4 --data-dir cost-sample/data \
    --model KANDYDAT=models/KANDYDAT --output-json koszt.json
python scripts/splade_index_cost_asym.py --data-dir cost-sample/data --doc-model full=models/INDEKS \
    --query q=models/STRONA-ZAPYTAN --output-json koszt_asym.json
```

Sprawdzenie: `models/soup-b1-rcd-d3m-fact20-bias010` powinien dać liczby z `cost-sample/reference/soup-b1-rcd-d3m-fact20-bias010.json` (391.9 wymiarów/dokument na próbce gęstości, 133.6 wymiarów/zapytanie, 16199 postingów/zapytanie).

## Czasy z 3060 (RTX 3060 Ti, 8 GB)

- Etap 1: ok. 0,2 s na wiersz z gradient checkpointing (segment 50 000 wierszy: 9 961–10 012 s). Runda dose3: 29 386 s na 2 epoki po 60 385 wierszy (0,24 s na wiersz), d3m 28 929 s.
- Oceny: w planie podano ok. 145 ms na wiersz; w logach 3060 nie ma pomiaru, który daje tę liczbę. Zmierzone: kopanie z ocenami porcji MS MARCO-pl 255–258 s na 25 000 wierszy (ok. 10 ms na wiersz, krótkie pasaże); kopanie z ocenami wierszy dose3 ok. 6 min na 60 385 wierszy przy gotowej pamięci podręcznej PolDense; same oceny SPLADE wierszy dose3 (11 długich pasaży na wiersz): soup-v9b 1 632 s (27 ms na wiersz), model 124M 2 183 s (36 ms na wiersz).
- Pomiar: tiny10 ok. 12 min, trec-covid ok. 27 min, heldout8 ok. 43 min.

## Pułapki

- **Klucze biasu.** Model zapisany przez trener ma bias głowy tylko pod `lm_head.bias`; ładowanie w fp32 (kopanie, scalanie zup, start kolejnego treningu) czyta go wtedy jako zero, a w tej linii bias to ok. −1,27. Do kopania, zup i jako start bierz kopię z oboma kluczami (`biased2 MODEL MODEL-bias000 0.00` w `tools/queue-m/b2_common.sh`) i sprawdź średnią biasu wyniku.
- **Kopie modeli** tylko przez `cp -rL`: `cp -r` dowiązania kopiuje dowiązanie i forma biasu zapisuje się do oryginału.
- Modele porównuj tylko w limitach 410 wymiarów/dokument i 16 807 postingów/zapytanie, zawsze z wymiarami i postingami na zapytanie.
