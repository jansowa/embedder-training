# Cykl 1 — limit pamięci usługi

19.11 około 11:05: proces przygotowania pełnych 311080 wierszy był dławiony przez MemoryHigh=8 GiB (mem_cgroup_handle_over_high), mimo około 20 GiB dostępnej pamięci WSL.

Podniesiono wyłącznie limity cgroup tej usługi do MemoryHigh=20 GiB i MemoryMax=24 GiB; MemorySwapMax=1 GiB pozostaje. Bez restartu procesu, bez zmiany pamięci hosta i .wslconfig. Proces odblokował się i wykonał pierwsze kroki optymalizatora.
