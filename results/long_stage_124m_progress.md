# Długi etap 124M — przygotowanie 19.11.2026

W: spełniony; sumy paczki poprawne. Użytkownik zatwierdził pominięcie wyłącznie zmiany negatywów cyklu 1 względem 3060, ponieważ paczka nie zawiera poprzednich list. Pozostałe kontrole przed treningiem pozostają obowiązkowe, a cykl 2 porównuje negatywy z cyklem 1.

Start arm-b1-rc-s1p4: oba klucze biasu identyczne, średnia -1,2745595. Fizyczny batch 2, akumulacja 16, max_seq_length 512, KL temperatura 2, document lambda 0,001 i query lambda 0,00005. Każdy długi cykl ma własne 10% warmup i liniowe wygaszenie LR 2e-5 do zera przez jedną epokę 311080 wierszy.

Kolejka czeka na zakończenie i commit bloku prezentacyjnego. Następnie: smoke kopania i ocen 300 wierszy, 16 kroków profilu CUDA, próba bez GC (powtórzenie z GC tylko przy OOM), pełne cykle 1 i 2. Cykl 3 wyłącznie gdy tiny10 cyklu 2 > cyklu 1 i co najmniej 30% nowych negatywów. Wybór po pierwszej formie spełniającej <=410 wym./dok i <=16807 postings/query, bias co 0,05. Dalej dose3 z surowych wag najlepszego cyklu, oryginalny przepis dwóch epok. Końcowo tiny10, heldout8, trec-covid i średnia 19 zadań oraz koszt.

Sumaryczne godziny zostaną zapisane po rzeczywistym profilu CUDA. Orientacyjna baza z README 3060: 0,2 s/wiersz daje 17,3 h samego treningu na cykl; to nie jest pomiar ani prognoza 5070. Kopanie/oceny i ewaluacje należy dodać osobno. Bez pomiarów czasu CPU i bez zmian pamięci hosta/.wslconfig.

19 testów przeszło: warunek cyklu 3, parametry przepisu, fused head i zgodność checkpointów. Przeniesiono z paczki tylko aktualizację fused head; istniejące niezwiązane zmiany repo pozostawiono.

Usługa: splade-long-124m-20261119.service. Stan: logs/long-msmarco-124m-20261119-state.json. Wyniki: experiments/polish-splade-2026-10/results/data/long-msmarco-124m-20261119.json. Raport po każdym cyklu i co około 12 h treningu z commitem. Nie jest to informacja o rozpoczęciu właściwego treningu — blok 1 ma pierwszeństwo.