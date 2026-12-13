# Doprecyzowanie Z3 przez planistę

Odpowiedź przekazana przez użytkownika 12.11.2026 podczas przygotowania kolejek:

Zysk T1-A-q0 pomiędzy +0.3 a +0.5 tiny10, przy spełnionym limicie gęstości i postings<=16807, traktować dodatnio: S1 query lambda=0.000032 oraz query lambda=0 w etapie2 po S1. Raport: „efekt prawdopodobny, niepotwierdzony”. Przy wyniku w granicach ±0.3 pozostaje dotychczasowa lambda. Dokładne +0.3 należy do tego pasma.

Uzasadnienie planisty: koszty pomyłki są niesymetryczne. Linia ma duży zapas kosztu query; zbędne poluzowanie regularyzacji kosztuje postings, które można potem ograniczać biasem, a zbędne utrzymanie kary może kosztować jakość przez długą epokę.

To doprecyzowanie dodatniego przedziału nie zmienia danych U ani aktualnie trenującego ramienia. Reguła jest zapisana także w `logs/mlm-query-replan-20261112-marginal-policy.json` i odczytywana przy wyniku q0.
