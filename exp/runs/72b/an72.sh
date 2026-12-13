#!/bin/bash
# Analysis of the 72B runs (step72.sh, step72b.sh). Runs on the per-question outputs kept in
# exp/results, from any directory. Usage: exp/runs/72b/an72.sh  -> prints markdown tables.
cd "$(dirname "$0")/../.." || exit 1
O=results/Qwen2-VL-72B-Instruct
R2=results/Qwen2-VL-2B-Instruct
R7=results/Qwen2-VL-7B-Instruct
S=encw+amix_fc2+pca2048
L=encw+a8ch+pca512
D=llm4+encw+a8ch
have() { for c in "$@"; do [ -f "$c.jsonl" ] || return 1; done; }
for B in "" "/vizwiz" "/textvqa"; do
  [ -f $O$B/b448.jsonl ] || continue
  echo "## bench: ${B:-/rwqa}"
  cfgs=""; for c in $S jpeg $L encw pca2048 pca512; do [ -f $O$B/$c.jsonl ] && cfgs="$cfgs $c"; done
  python3 src/analyze2.py table $O$B b448 $cfgs
  pairs=""
  add() { have "$1" "$2" && pairs="$pairs $1:$2"; }
  add $O$B/$S $R2$B/$D
  add $O$B/$L $R2$B/$D
  add $O$B/jpeg $R2$B/$D
  add $O$B/jpeg $O$B/$S
  add $O$B/$S $R7$B/$S
  add $O$B/$L $R7$B/$L
  add $O$B/b448 $R7$B/b448
  add $O$B/b448 $R2$B/b448
  add $O$B/$S $O$B/$L
  [ -n "$pairs" ] && python3 src/analyze2.py pairs . $pairs
done
[ -f $O/vizwiz/b448.jsonl ] && { cfgs=""; for c in $S jpeg $L encw pca2048 pca512; do [ -f $O/vizwiz/$c.jsonl ] && cfgs="$cfgs $c"; done; python3 src/analyze_unans.py $O/vizwiz b448 $cfgs; }
