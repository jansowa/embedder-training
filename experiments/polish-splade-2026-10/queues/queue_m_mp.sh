#!/usr/bin/env bash
# Queue m, stage mp (night 18/19.11, after the soups and before round 2; about 15 min, no GPU): the transfer package for
# the 5070 box. The user carries it over in the morning without time for decisions, so the value of W and the choice of
# the candidate are written into its README. On the data drive: a directory of real copies (cp -rL, no links), an
# uncompressed .tar of it, SHA256SUMS inside and next to the tar. Contents: the end of stage 1 of R-c' (raw weights, both
# bias keys), the best 124 M candidate of the night on the 19 tasks in its measured form (the choice of round 2, m5),
# the MS MARCO-pl units of R-c', the dose3 rows, the mining and scoring tools with what they import, the cost sample
# of the index cost, the configs of stage 1 and of the dose3 round, the code as a git bundle, README. Nothing existing is
# overwritten: a name that exists gets a suffix. The stage always exits 0 (round 2 does not depend on it); a failure is
# logged as PACKAGE FAILED and written to results/m/package_5070.txt.
# MP_DRY=1 MP_OUT=DIR: a rehearsal into DIR that leaves out every source above 50 MB and the checksums of the teachers.
export QUEUE_TAG=mp MIN_RAM_GB=4
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
m_refs
DRY="${MP_DRY:-}"
NOTE="$MD/package_5070.txt"; [ -n "$DRY" ] && NOTE="${MP_OUT:?MP_OUT is needed with MP_DRY}/package_5070.txt"
fail() { log "  PACKAGE FAILED: $*"; echo "FAILED ($(date '+%d.%m %H:%M')): $*" > "$NOTE"; log "=== m mp done WITHOUT a package ($(date '+%d.%m %H:%M')) ==="; exit 0; }
num() { "$PY" -c "
import sys
try: print(('%+.3f' if sys.argv[1] == 'd' else '%.3f') % (float(sys.argv[2]) - float(sys.argv[3])))
except (ValueError, IndexError): print('?')" "$@"; }

# --- the candidate (the same choice as the start of round 2 in m5) and W
w_flag; log "=== m mp start: the transfer package for the 5070 box; $WTXT ==="
BESTL=$(best_cand --metric m19 --exclude "$FULL")
SLABEL=$(echo "$BESTL" | cut -f1); START=$(echo "$BESTL" | cut -f2); SNAME=$(echo "$BESTL" | cut -f3)
[ -n "$START" ] && [ -d "models/$START" ] || { SLABEL=$RC; START=$RCRAW; SNAME="R-c' after the dose3 round"; }
[ -d "models/$SLABEL" ] || fail "the measured form models/$SLABEL of the best candidate is missing"
D3MF=$(measured_form "$D3M")
log "  candidate of the package: $SLABEL ($SNAME; raw weights $START), 19 tasks $(m19 "$SLABEL") (R-c'-d3 $(m19 "$RC"), frozen $(m19 "$FULL"))"

# --- names and space
TD="${MP_OUT:-$DRIVE/work/transfer}"; mkdir -p "$TD" || fail "no directory $TD"
PK=""; for sfx in "" -b -c -d -e -f; do n="transfer-5070-20261119$sfx"; if [ ! -e "$TD/$n" ] && [ ! -e "$TD/$n.tar" ]; then PK="$n"; break; fi; done
[ -n "$PK" ] || fail "every name transfer-5070-20261119[-b..-f] exists in $TD"
ST="$TD/$PK"; TAR="$TD/$PK.tar"
# an earlier package of this day (built before the soups were measured): files that did not change are taken from its
# directory as hard links (same drive, no second copy on a nearly full disk); the tar still holds them as plain files
PREV=""; if [ -z "$DRY" ]; then for d in "$TD"/transfer-5070-20261119*/; do [ -d "$d" ] && [ "${d%/}" != "$ST" ] && PREV="${d%/}"; done; fi
REUSED=0
MS="$DRIVE/work/kitchen-data/msmarco-rc"
CORE=(models/arm-b1-rc-s1p4 "models/$SLABEL" "$MS/units" "$DROWS")
EXTRA=("$MS/mined" "$MROWS")
kb() { du -skLc "$@" 2>/dev/null | tail -n 1 | cut -f1; }
AVAIL=$(df -k --output=avail "$TD" | tail -n 1 | tr -d ' ')
WITH_EXTRA=1
if [ -z "$DRY" ]; then
    if [ "$AVAIL" -lt $(( 2 * $(kb "${CORE[@]}" "${EXTRA[@]}") + 2097152 )) ]; then
        WITH_EXTRA=0; log "  $((AVAIL / 1048576)) GB free in $TD: the additions outside the list (mined units, rows of the first own mining) are left out"
        [ "$AVAIL" -ge $(( 2 * $(kb "${CORE[@]}") + 2097152 )) ] || fail "$((AVAIL / 1048576)) GB free in $TD, the package needs $(( (2 * $(kb "${CORE[@]}") + 2097152) / 1048576 + 1 )) GB"
    fi
fi
mkdir "$ST" || fail "cannot create $ST"
log "  stage directory $ST; $((AVAIL / 1048576)) GB free"

MISSING=()
put() {  # put SRC DST_REL: a real copy (links followed) of a file or a directory into the stage directory
    local src="$1" dst="$ST/$2"
    [ -e "$src" ] || { log "  missing: $src"; MISSING+=("$src"); return 1; }
    mkdir -p "$(dirname "$dst")"
    if [ -n "$DRY" ] && [ "$(du -skL "$src" | cut -f1)" -gt 51200 ]; then echo "rehearsal: $src was not copied" > "$dst.STUB"; return 0; fi
    if [ -n "$PREV" ] && [ -e "$PREV/$2" ] && diff -rq "$src" "$PREV/$2" > /dev/null 2>&1 && cp -al "$PREV/$2" "$dst" 2>/dev/null; then REUSED=$((REUSED + 1)); return 0; fi
    cp -rL "$src" "$dst" || { log "  the copy of $src FAILED"; MISSING+=("$src"); return 1; }
}

# --- 1 and 2: the models
BS1=$(both_keys arm-b1-rc-s1p4) || fail "models/arm-b1-rc-s1p4 has no head bias under both keys ($BS1)"
BCAND=$(both_keys "$SLABEL") || fail "models/$SLABEL has no head bias under both keys ($BCAND)"
BRAW=$(both_keys "$START-bias000" 2>/dev/null) || BRAW=""
put models/arm-b1-rc-s1p4 models/arm-b1-rc-s1p4 || fail "no copy of arm-b1-rc-s1p4"
put "models/$SLABEL" "models/$SLABEL" || fail "no copy of $SLABEL"
log "  models: arm-b1-rc-s1p4 (mean head bias $BS1), $SLABEL (mean head bias $BCAND; raw ${BRAW:-?})"

# --- 3 and 4: the rows
NU=$(ls "$MS"/units/unit-*.jsonl 2>/dev/null | wc -l); NR=$(cat "$MS"/units/unit-*.jsonl 2>/dev/null | grep -c .)
[ "$NU" = 13 ] && [ "$NR" = 311080 ] || fail "the MS MARCO-pl units are $NU files with $NR rows, not 13 with 311080"
put "$MS/units" datasets/msmarco-rc/units || fail "no copy of the units"
put "$MS/rows.json" datasets/msmarco-rc/rows.json
put "$DROWS" "$DROWS" || fail "no copy of $DROWS"
[ -e "$DROWS.dose.json" ] && put "$DROWS.dose.json" "$DROWS.dose.json"
NDR=$(grep -c . "$DROWS")
if [ "$WITH_EXTRA" = 1 ]; then
    put "$MS/mined" datasets/msmarco-rc/mined
    put "$MROWS" "$MROWS"; put "$MROWS.mined.json" "$MROWS.mined.json"
fi

# --- 5: the tools and the cost sample
for f in splade_mine_and_score splade_mine_row_negatives dense_teacher_scores splade_teacher_scores; do put "$KITCHEN/bridge/$f.py" "tools/kitchen/bridge/$f.py"; done
put "$KITCHEN/tests/test_splade_mine_row_negatives.py" tools/kitchen/tests/test_splade_mine_row_negatives.py
for f in reranker_rows splade_index_cost_asym splade_index_cost swap_splade_teacher; do put "scripts/$f.py" "tools/FlagEmbedding/scripts/$f.py"; done
mkdir -p "$ST/tools/queue-m"
sed -n '/^rows_control()/,/^PYEOF/p' "$EXP_ROOT/queues/m_common.sh" | sed '1,2d;$d' > "$ST/tools/rows_control.py"
"$PY" -c "import ast,sys;ast.parse(open(sys.argv[1], encoding='utf-8').read())" "$ST/tools/rows_control.py" 2>> "$LOGS/mp_pkg.log" || { log "  tools/rows_control.py does not parse"; MISSING+=(rows_control.py); }
for f in m_common.sh b2_common.sh arm_common.sh queue_m.sh queue_m_m0.sh queue_m_m1.sh queue_m_m2.sh queue_m_m3.sh queue_m_m5.sh queue_m_m6.sh queue_m_mp.sh; do put "$EXP_ROOT/queues/$f" "tools/queue-m/$f"; done
COSTLINE=$("$PY" - "$ST/cost-sample/data" <<'PYEOF' 2>> "$LOGS/mp_pkg.log"
import json, random, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from splade_index_cost import POLEVAL, TINY, read_jsonl

data, out, per = Path("third_party/pirb/data"), Path(sys.argv[1]), 150
def dump(path, texts, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in texts:
            fh.write(json.dumps({field: t}, ensure_ascii=False) + "\n")
def sample(root, write=None):
    rng = random.Random(42); docs, queries = [], []
    for t in TINY:
        d = read_jsonl(root / t / "passages/passages.jsonl", per, rng); q = read_jsonl(root / t / "queries/queries.jsonl", per, rng)
        if write: dump(write / t / "passages/passages.jsonl", d, "contents"); dump(write / t / "queries/queries.jsonl", q, "query")
        docs += d; queries += q
    for t in POLEVAL:
        b = root / "poleval-2022" / t
        d = read_jsonl(b / "passages/passages.jsonl", per, rng); docs += d
        if write: dump(write / "poleval-2022" / t / "passages/passages.jsonl", d, "contents")
        for split in ("test-A", "test-B"):
            q = read_jsonl(b / split / "queries.jsonl", per // 2, rng); queries += q
            if write: dump(write / "poleval-2022" / t / split / "queries.jsonl", q, "query")
    return docs, queries
docs, queries = sample(data, out)
d2, q2 = sample(out)
if sorted(docs) != sorted(d2) or sorted(queries) != sorted(q2):
    raise SystemExit("the cost sample read back from the package differs from the sample of the tool")
print("%d pasaży i %d zapytań" % (len(docs), len(queries)))
PYEOF
)
[ -n "$COSTLINE" ] || { log "  the cost sample FAILED (logs/mp_pkg.log)"; MISSING+=(cost-sample); COSTLINE="NIE POWSTAŁA"; }
for l in "$SLABEL" "$RC" "$D3MF"; do [ -n "$l" ] && [ -e "$FORMS/$l.json" ] && put "$FORMS/$l.json" "cost-sample/reference/$l.json"; done
log "  tools copied; cost sample: $COSTLINE"

# --- 6: the configs and the code
for k in 1 2 3 4; do put "$C/b1_rc_s1p$k.yaml" "configs/b1_rc_s1p$k.yaml"; put "$C/b1_rc_s1p${k}_gc.yaml" "configs/b1_rc_s1p${k}_gc.yaml"; done
for f in b1_rc_d3 b1_rc_d3_gc b1_rc_d3m b1_rc_d3m_gc; do put "$C/$f.yaml" "configs/$f.yaml"; done
mkdir -p "$ST/code"
HEAD_SHA=$(git rev-parse HEAD); BRANCH=$(git rev-parse --abbrev-ref HEAD)
git bundle create "$ST/code/FlagEmbedding-$BRANCH.bundle" "$BRANCH" >> "$LOGS/mp_pkg.log" 2>&1 && git bundle verify "$ST/code/FlagEmbedding-$BRANCH.bundle" >> "$LOGS/mp_pkg.log" 2>&1 \
    || { log "  the git bundle FAILED (logs/mp_pkg.log)"; MISSING+=(git-bundle); }
git log --oneline -60 > "$ST/code/git-log.txt"
git status --short -- training distill release scripts tests "$EXP_ROOT/queues" "$EXP_ROOT/configs" > "$ST/code/uncommitted.txt" 2>/dev/null
KHEAD=$(git -C "$KITCHEN" rev-parse --short HEAD 2>/dev/null)

# --- 7: the teachers are not in the package; their checksums
V9B_PKG=8d11b5090ca968be772c3aac5f525b7b88638b4338408ea08886ceefbfa89f78      # models/soup-v9b/model.safetensors in SHA256SUMS of the package of 14.11
PDSNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--OPI-PIB--PolDense-400M/snapshots/*/ 2>/dev/null | head -n 1)
if [ -z "$DRY" ]; then
    V9B_NOW=$(sha256sum models/soup-v9b/model.safetensors 2>/dev/null | cut -d' ' -f1)
    PD_SHA=$(sha256sum "$PDSNAP/model.safetensors" 2>/dev/null | cut -d' ' -f1)
else V9B_NOW="(rehearsal)"; PD_SHA="(rehearsal)"; fi
V9B_OK="zgodna z paczką z 14.11"; [ "$V9B_NOW" = "$V9B_PKG" ] || V9B_OK="INNA niż w paczce z 14.11 ($V9B_PKG): sprawdź, którą kopię ma 5070"

# --- 8: README
WLINE="niespełniony"; [ "$W" = 1 ] && WLINE="spełniony"
EXTRA_TXT="nie zmieściły się (mało miejsca na dysku)"
[ "$WITH_EXTRA" = 1 ] && EXTRA_TXT="\`datasets/msmarco-rc/mined/\` (wszystkie 13 porcji z negatywami górnika 82M r2v12 i ocenami starego zespołu; porcje 1-8 to wiersze etapu 1 R-c') oraz \`$MROWS\` (wiersze dose3 z negatywami wykopanymi przez R-c'-d3, na nich trenowano d3m)"
CONTROL=$("$PY" - "$MD/control.json" <<'PYEOF' 2>> "$LOGS/mp_pkg.log"
import json, sys
d = json.load(open(sys.argv[1])); pc = lambda x: ("%.1f %%" % (100 * x)).replace(".", ",")
f = lambda x, n=3: ("%.*f" % (n, x)).replace(".", ",")
o = lambda k: (d[k]["old"], d[k]["new"])
a, b = o("share_with_negative_above_positive"); c, e = o("teacher_positive_mass_median"); g, h = o("teacher_positive_mass_above_095"); i, j = o("median_margin")
print("- wiersze: %d, zapytania i pozytywy identyczne z dose3; górnik `%s`; nauczyciel: %s" % (d["rows"], d["miner"], d["teacher"]))
print("- negatywy nowe względem starych wierszy: %s" % pc(d["negatives_new_share"]))
print("- wiersze z negatywem ocenionym wyżej niż pozytyw: nowe %s, stare %s" % (pc(b), pc(a)))
print("- P(pozytyw) nauczyciela przy T=2, mediana: nowe %s, stare %s; udział powyżej 0,95: nowe %s, stare %s; mediana marginesu: nowe %s, stare %s" % (f(e), f(c), f(h), f(g), f(j, 2), f(i, 2)))
print("- górnik stawia pozytyw na pierwszym miejscu w %s wierszy (nauczyciel: %s)" % (pc(d["miner_ranks_a_positive_first"]), pc(d["teacher_ranks_a_positive_first"])))
print("- pochodzenie negatywów: %d najlepszych, %d losowych z top-%d, %d spoza okna długości; pule: %s" % (d["by_origin"]["hard"], d["by_origin"]["random"], d["top_k"], d["by_origin"]["outside_window"], ", ".join("%s %d" % kv for kv in d["pools"].items())))
PYEOF
)
[ -n "$CONTROL" ] || CONTROL="- (results/m/control.json nie dało się odczytać; patrz \`results/summary_m.md\` w repozytorium)"
{
cat <<EOF
# Paczka dla 5070: model 124M po nocy 18/19.11.2026

$([ -n "$PREV" ] && echo "**Ta paczka zastępuje \`$(basename "$PREV").tar\`**, zbudowaną przed pomiarem zup (tamta nie ma wyników zup i kandydata wybierała bez nich)."; [ -n "$PREV" ] && echo)
Utworzona $(date '+%d.%m.%Y %H:%M') na 3060. Kod: FlagEmbedding \`$HEAD_SHA\` (gałąź \`$BRANCH\`), kuchnia \`${KHEAD:-?}\` (narzędzia kopania są tam niezacommitowane, dlatego jadą jako pliki).

## W

**\`W: $WLINE\`**

- d3m (\`${D3MF:-brak pomiaru}\`): trec-covid $(tc "$D3MF"), średnia 19 zadań $(m19 "$D3MF")
- R-c'-d3 (\`$RC\`): trec-covid $(tc "$RC"), średnia 19 zadań $(m19 "$RC")
- różnica: 19 zadań $(num d "$(m19 "$D3MF")" "$(m19 "$RC")"), trec-covid $(num d "$(tc "$D3MF")" "$(tc "$RC")")
- reguła (decyzja z 18.11 wieczorem, bez progów szumu): W jest spełniony, gdy d3m ma wyższą średnią 19 zadań niż R-c'-d3, z dowolną przewagą. Ta sama zasada wybiera kandydata. Według wcześniejszej reguły z progami (trec-covid +1,5 albo 19 zadań +0,1) W nie byłby spełniony.

## Kandydat w punkcie 2

\`models/$SLABEL\`: $SNAME. Najlepszy kandydat 124M na 19 zadaniach po nocy: $(m19 "$SLABEL") (R-c'-d3 $(m19 "$RC"), wydany model 82M $(m19 "$FULL")). Z tego samego kandydata (surowe wagi \`$START\`) startuje runda 2 na 3060.

Postać: pierwsza forma w limitach (≤ 410 wymiarów/dokument, ≤ 16 807 postingów/zapytanie), bias wpieczony pod oboma kluczami (\`lm_head.bias\` i \`lm_head.decoder.bias\`), średnia biasu głowy $BCAND${BRAW:+ (surowe wagi: $BRAW)}. Próg formy to końcówka nazwy (\`-bias010\` = 0,10): bias przesunięty o −(e^próg − 1). Surowe wagi odzyskasz, dodając e^próg − 1 do obu kluczy.

## Wyniki nocy (reżim quantized, nDCG@10)

$(cand_table)

Kolumny: forma mierzona, tiny10, heldout8, trec-covid, średnia 19 zadań (tiny10 + heldout8 + trec-covid) i różnica do wydanego modelu 82M, średnia 11 zadań (tiny10 + trec-covid), wymiary/dokument, wymiary/zapytanie, postingi/zapytanie, czy w limitach. Kreska w kolumnie 19 zadań = brak heldout8 (zupy poza najlepszą mają tylko tiny10 i trec-covid). Odniesienie: R-c'-d3 \`$RC\` = $(m19 "$RC") na 19 zadaniach.

Średni bias głowy zup (składniki ok. −1,27; zupy scalane z kopii z oboma kluczami): $(tr '\t' ' ' < "$MD/soup_bias.tsv" 2>/dev/null | tr '\n' ';' | sed 's/;$//;s/;/; /g')

## Kontrola kopania (własne negatywy R-c'-d3 dla wierszy dose3, przed treningiem d3m)

$CONTROL

## Zawartość

1. \`models/arm-b1-rc-s1p4\`: koniec etapu 1 R-c' (200 000 wierszy MS MARCO-pl), surowe wagi z oboma kluczami biasu (średnia $BS1), ta sama postać, z której startowały R-c'-d3 i d3m.
2. \`models/$SLABEL\`: kandydat, patrz wyżej.
3. \`datasets/msmarco-rc/units/unit-01..13.jsonl\` ($NR wierszy: zapytanie + jeden pozytyw, bez negatywów) i \`rows.json\` (jak powstały: filtr 23,5, wykluczenia zapytań benchmarku i dose3).
4. \`$DROWS\` ($NDR wierszy, negatywy górnika 82M r2v12, oceny starego zespołu).
5. \`tools/kitchen/bridge/\`: \`splade_mine_and_score.py\` oraz importowane przez niego \`splade_mine_row_negatives.py\`, \`dense_teacher_scores.py\`, \`splade_teacher_scores.py\` (do wgrania do \`bridge/\` kuchni; test w \`tools/kitchen/tests/\`). \`tools/FlagEmbedding/scripts/\`: \`reranker_rows.py\`, \`splade_index_cost_asym.py\` z importowanym \`splade_index_cost.py\`, \`swap_splade_teacher.py\`. \`tools/rows_control.py\`: kontrola wierszy po kopaniu (\`python tools/rows_control.py STARE.jsonl NOWE.jsonl WYNIK.json\`; nowe wiersze muszą mieć obok plik \`.mined.json\` narzędzia). \`tools/queue-m/\`: skrypty kolejki m (m.in. \`biased2\` w \`b2_common.sh\`, \`mine_rows\` i \`derive_cfg\` w \`m_common.sh\`).
   \`cost-sample/data/\`: próbka kosztu indeksu ($COSTLINE z tiny10, dokładnie te teksty, na których liczono koszt naszych modeli); \`cost-sample/reference/\`: wyniki z 3060 do porównania.
6. \`configs/\`: etap 1 R-c' (\`b1_rc_s1p1..4.yaml\` i wersje \`_gc\`), runda dose3 (\`b1_rc_d3.yaml\`, \`b1_rc_d3_gc.yaml\`) i d3m. \`code/FlagEmbedding-$BRANCH.bundle\`: całe repozytorium jako git bundle (HEAD \`$HEAD_SHA\`); \`code/git-log.txt\`, \`code/uncommitted.txt\`.
7. Nauczycieli nie ma w paczce, patrz „Nauczyciele".
8. Ten plik. \`SHA256SUMS\` obejmuje wszystkie pliki paczki.

Dodatki spoza listy: $EXTRA_TXT.

## Przepis kopania i oceniania

Narzędzie \`bridge/splade_mine_and_score.py\` robi kopanie i oceny w jednym przebiegu. Ustawienia domyślne są przepisem dose3:

- 10 negatywów na wiersz: 5 najlepszych i 5 losowych z top-60 górnika, w oknie długości 0,5–2,0 długości pozytywu;
- pule osobno dla grup (zbiór, tłumaczenie); dla porcji MS MARCO-pl pulą są pozytywy jej własnych wierszy (ok. 24 900 pasaży na porcję 25 000 wierszy);
- oceny: średnia soup-v9b (SPLADE) i PolDense-400M (kosinus × stała skala 84.19441654567078, bf16); skali nie dopasowuj na nowo;
- górnik musi być wczytany z kopii z oboma kluczami biasu (patrz „Pułapki").

Porcja MS MARCO-pl (tak powstały \`mined/unit-*.jsonl\`, tam górnikiem był r2v12):

\`\`\`
python bridge/splade_mine_and_score.py --student models/GORNIK-bias000 --splade-teacher models/soup-v9b \\
    --dense-teacher OPI-PIB/PolDense-400M --rows units/unit-09.jsonl --dense-scale 84.19441654567078 \\
    --dense-cache CACHE/unit-09 --output mined/unit-09.jsonl
\`\`\`

Wiersze dose3 (tak powstały wiersze d3m; pula uzupełniona pasażami \`n5-plus-kj-tens400.jsonl\`, który jest w paczce z 14.11):

\`\`\`
python bridge/splade_mine_and_score.py --student models/arm-b1-rc-d3-bias000 --splade-teacher models/soup-v9b \\
    --dense-teacher OPI-PIB/PolDense-400M --rows $DROWS \\
    --pool-rows datasets/arms/n5-plus-kj-tens400.jsonl --dense-scale 84.19441654567078 --dense-cache cache/dense_pool/pd400 \\
    --output $MROWS
\`\`\`

Najpierw próba z \`--limit 300\`. Po kopaniu kontrola: \`tools/rows_control.py\` (odsetek nowych negatywów, statystyki nauczyciela, jak często górnik stawia pozytyw na pierwszym miejscu).

## Konfiguracje i kod dla 124M

- Etap 1 R-c': 4 segmenty po 50 000 wierszy (porcje 1-2, 3-4, 5-6, 7-8 po kopaniu), każdy jedną epokę z własnym rozgrzaniem, segment k startuje z modelu segmentu k−1 (pierwszy z \`kd-rbase-v2-dqf-full\`); lr 2e-5, batch 2 × 16 kroków akumulacji, KL przy T=2, 10 negatywów. Runda dose3: 2 epoki z \`arm-b1-rc-s1p4\`.
- Na karcie 8 GB potrzebne były wersje \`_gc\`: \`gradient_checkpointing: true\`, \`splade_fused_head: exact\`, \`splade_pooling_chunk_size: 8\`, \`fp16: true\`. Na 16 GB wersje bez \`_gc\` różnią się tylko nagłówkiem i \`gradient_checkpointing\`.
- Zmiany trenera potrzebne dla 124M są w bundlu: \`b7e56bc\` (głowa SPLADE z rzadkim gradientem, \`splade_fused_head\`), \`96839e0\` (cięcie rzadkiego kroku wstecz głowy/dekodera na kawałki, żeby model jeszcze nierzadki zmieścił się w pamięci), \`6f260e6\` (szybka głowa do kodowania). Wgranie: \`git fetch code/FlagEmbedding-$BRANCH.bundle $BRANCH\` w repozytorium na 5070, potem \`git checkout $HEAD_SHA\` albo scalenie.
- \`runs_dir\`, \`train_data\` i \`architectures\` w konfiguracjach to ścieżki z 3060.

## Nauczyciele

- soup-v9b jest już na 5070 (paczka z 14.11). SHA256 \`models/soup-v9b/model.safetensors\`: \`$V9B_PKG\`. Kopia użyta dziś na 3060: \`$V9B_NOW\` ($V9B_OK).
- PolDense-400M: publiczny na HF jako \`OPI-PIB/PolDense-400M\` (sprawdzone 18.11 bez tokenu: HTTP 200), więc nie ma go w paczce. Wersja użyta na 3060: snapshot \`$(basename "${PDSNAP:-?}")\`, SHA256 \`model.safetensors\`: \`$PD_SHA\`.

## Koszt indeksu

Liczby wymiary/zapytanie i postingi/zapytanie pochodzą z próbki 1 350 pasaży i 1 350 zapytań (po 150 z każdego z 9 katalogów tiny10; oba testy allegro-faq po 75 zapytań), losowanie z ziarnem 42, reguła aktywności round(w × 100) > 0. \`cost-sample/data/\` zawiera dokładnie tę próbkę w układzie katalogów PIRB, więc oba narzędzia dają na niej te same liczby co na 3060:

\`\`\`
python scripts/splade_index_cost.py --device cuda --per-task 150 --batch-size 4 --data-dir cost-sample/data \\
    --model KANDYDAT=models/KANDYDAT --output-json koszt.json
python scripts/splade_index_cost_asym.py --data-dir cost-sample/data --doc-model full=models/INDEKS \\
    --query q=models/STRONA-ZAPYTAN --output-json koszt_asym.json
\`\`\`

Sprawdzenie: \`models/$SLABEL\` powinien dać liczby z \`cost-sample/reference/$SLABEL.json\` ($(dims "$SLABEL") wymiarów/dokument na próbce gęstości, $(qd "$FORMS/$SLABEL.json" "$SLABEL") wymiarów/zapytanie, $(pq "$FORMS/$SLABEL.json" "$SLABEL") postingów/zapytanie).

## Czasy z 3060 (RTX 3060 Ti, 8 GB)

- Etap 1: ok. 0,2 s na wiersz z gradient checkpointing (segment 50 000 wierszy: 9 961–10 012 s). Runda dose3: 29 386 s na 2 epoki po 60 385 wierszy (0,24 s na wiersz), d3m 28 929 s.
- Oceny: w planie podano ok. 145 ms na wiersz; w logach 3060 nie ma pomiaru, który daje tę liczbę. Zmierzone: kopanie z ocenami porcji MS MARCO-pl 255–258 s na 25 000 wierszy (ok. 10 ms na wiersz, krótkie pasaże); kopanie z ocenami wierszy dose3 ok. 6 min na 60 385 wierszy przy gotowej pamięci podręcznej PolDense; same oceny SPLADE wierszy dose3 (11 długich pasaży na wiersz): soup-v9b 1 632 s (27 ms na wiersz), model 124M 2 183 s (36 ms na wiersz).
- Pomiar: tiny10 ok. 12 min, trec-covid ok. 27 min, heldout8 ok. 43 min.

## Pułapki

- **Klucze biasu.** Model zapisany przez trener ma bias głowy tylko pod \`lm_head.bias\`; ładowanie w fp32 (kopanie, scalanie zup, start kolejnego treningu) czyta go wtedy jako zero, a w tej linii bias to ok. −1,27. Do kopania, zup i jako start bierz kopię z oboma kluczami (\`biased2 MODEL MODEL-bias000 0.00\` w \`tools/queue-m/b2_common.sh\`) i sprawdź średnią biasu wyniku.
- **Kopie modeli** tylko przez \`cp -rL\`: \`cp -r\` dowiązania kopiuje dowiązanie i forma biasu zapisuje się do oryginału.
- Modele porównuj tylko w limitach 410 wymiarów/dokument i 16 807 postingów/zapytanie, zawsze z wymiarami i postingami na zapytanie.
EOF
} > "$ST/README.md"
[ "${#MISSING[@]}" = 0 ] || { echo; echo "## Braki"; echo; echo "Tych elementów nie udało się dołączyć: ${MISSING[*]}"; } >> "$ST/README.md"

# --- checksums, the tar, the checks
[ -z "$(find "$ST" -type l | head -n 1)" ] || fail "the stage directory holds a link: $(find "$ST" -type l | head -n 3 | tr '\n' ' ')"
if [ -z "$DRY" ]; then
    for m in arm-b1-rc-s1p4 "$SLABEL"; do
        [ "$(sha256sum "models/$m/model.safetensors" | cut -d' ' -f1)" = "$(sha256sum "$ST/models/$m/model.safetensors" | cut -d' ' -f1)" ] || fail "the copy of models/$m differs from its source"
    done
fi
( cd "$ST" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS ) || fail "SHA256SUMS was not written"
NF=$(find "$ST" -type f | wc -l)
tar -cf "$TAR.tmp" -C "$TD" "$PK" && mv "$TAR.tmp" "$TAR" || fail "tar failed"
[ "$(tar -tf "$TAR" | grep -c -v '/$')" = "$NF" ] || fail "the tar lists another number of files than the stage directory ($NF)"
cp "$ST/SHA256SUMS" "$TD/$PK.SHA256SUMS"
( cd "$TD" && sha256sum "$PK.tar" > "$PK.tar.sha256" )
[ -z "$DRY" ] && cp "$ST/README.md" "$MD/package_5070_README.md"
[ -z "$DRY" ] && { echo "Aktualna paczka dla 5070: $PK.tar (utworzona $(date '+%d.%m.%Y %H:%M'); kandydat $SLABEL; W: $WLINE)."
    [ -n "$PREV" ] && echo "Wcześniejsze paczki z tego dnia są nieaktualne (zbudowane przed pomiarem zup); nie przenoś ich."; } > "$TD/KTORA-PACZKA-5070.txt"
SIZE=$(du -h "$TAR" | cut -f1)
{
    echo "package: $TAR ($SIZE, $NF files); sha256 $(cut -d' ' -f1 "$TD/$PK.tar.sha256")"
    echo "next to it: $TD/$PK.tar.sha256, $TD/$PK.SHA256SUMS; unpacked copy: $ST"
    echo "candidate: $SLABEL ($SNAME); W = $W ($WLINE)"
    [ -n "$PREV" ] && echo "replaces $(basename "$PREV").tar; $REUSED unchanged item(s) are hard links to its directory"
    [ "${#MISSING[@]}" = 0 ] || echo "missing: ${MISSING[*]}"
} > "$NOTE"
while read -r l; do log "  $l"; done < "$NOTE"
log "=== m mp done ($(date '+%d.%m %H:%M')): $TAR ($SIZE); candidate $SLABEL; W $WLINE$([ "${#MISSING[@]}" = 0 ] || echo "; MISSING: ${MISSING[*]}") ==="
exit 0
