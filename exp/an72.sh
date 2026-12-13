#!/bin/bash
# Analysis of the 72B runs (step72.sh). Usage: ./an72.sh  -> prints markdown tables.
cd /workspace/AIoT
O=out/Qwen2-VL-72B-Instruct
R2=ref/Qwen2-VL-2B-Instruct
R7=ref/Qwen2-VL-7B-Instruct
S=encw+amix_fc2+pca2048
L=encw+a8ch+pca512
D=llm4+encw+a8ch
have() { for c in "$@"; do [ -f "$c.jsonl" ] || return 1; done; }
for B in "" "/vizwiz"; do
  echo "## bench: ${B:-/rwqa}"
  cfgs=""; for c in $S jpeg $L encw pca2048 pca512; do [ -f $O$B/$c.jsonl ] && cfgs="$cfgs $c"; done
  [ -f $O$B/b448.jsonl ] && python analyze2.py table $O$B b448 $cfgs
  pairs=""
  add() { have "$1" "$2" && pairs="$pairs $1:$2"; }
  add $O$B/$S $R2$B/$D
  add $O$B/$L $R2$B/$D
  add $O$B/jpeg $R2$B/$D
  add $O$B/jpeg $O$B/$S
  add $O$B/$S $R7$B/$S
  add $O$B/b448 $R7$B/b448
  add $O$B/b448 $R2$B/b448
  add $O$B/$S $O$B/$L
  [ -n "$pairs" ] && python analyze2.py pairs . $pairs
done
[ -f $O/vizwiz/b448.jsonl ] && { cfgs=""; for c in $S jpeg $L; do [ -f $O/vizwiz/$c.jsonl ] && cfgs="$cfgs $c"; done; python analyze_unans.py $O/vizwiz b448 $cfgs; }
