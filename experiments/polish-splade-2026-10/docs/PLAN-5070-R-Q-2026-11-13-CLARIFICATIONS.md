# Doprecyzowania użytkownika: priorytet R/Q i równa dawka FAQ

13.11.2026. Uzupełnia plan R/Q z załącznika i zastępuje wcześniejsze ustalenie „dokończyć S1 przed R/Q”.

1. Jeżeli S1 ma pełny checkpoint1250 z optymalizatorem, schedulerem LR, RNG/pozycją danych i tym samym całkowitym harmonogramem, zatrzymać go tam po pomiarze ćwiartkowym. Kolejność: **R0 → R1 warunkowo → faqR-N → faqH → wznowienie S1 → etap2 po S1**. Audyt potwierdził warunki; S1 zatrzymano07:10:53.
2. Kontrolera nie dodawać w trakcie biegu, jeśli go nie było. W tym S1 kontroler działał od startu i zostaje bez zmian.
3. Użytkownik polecił **przygotować wszystko i czekać na miejsce**. Nie usuwać samodzielnie danych i nie zmieniać hostowej konfiguracji pamięci.
4. FAQ: trudne wiersze wyłącznie z ostatnich40000 i P(pos)0.30…0.90. Dopasować długość neg/pos do kwintyli kontroli z tolerancją2pp; żadna domena>3%. **Pokrycia nie dopasowywać** — raportować jego różnicę jako cechę selekcji.
5. Kontrola to losowe N z pierwszych20000, seed42. Oba treningi:20292bazy+NFAQ. **Nie trenować osobnego faqR20k**. Jeśli N<5000, pominąć Q i wrócić do S1.
6. Odczyt H względem R-N: >=+.2 na obu zbiorach lub wyraźny zysk FAQ bez strat gdzie indziej; osobno pokazać FAQ, arguana, fiqa. W praktycznej selekcji wyszło **N=7676**, więc Q jest dopuszczone.

Pierwotna propozycja1760 z dopasowanym pokryciem jest nieaktualna i nie jest wejściem do treningu. Wcześniej przygotowane pliki20k i UNMATCHED zachowano jako artefakty audytu, ale nie ma ich w aktywnym planie treningowym.
