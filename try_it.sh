#!/bin/sh
# Before and after on the smallest of the 27 scans. Run it inside HerculeX, with the patch applied.
# The curl and the centre line it sets are only placeholders: the plan step needs them to exist, not to be right.
set -eu
scroll=PHerc0343P
scan=20261223151716
./run.sh compact-scans --refresh --list
sheet=$(./run.sh paths outputs)/unwrapping/level/$scroll/$scan/sheet
mkdir -p "$sheet"
[ -f "$sheet/axis.json" ] || echo '[[0,2500,2500],[5400,2500,2500]]' >"$sheet/axis.json"
[ -f "$sheet/../curl.json" ] || ./run.sh curl $scroll $scan 1
echo "--- before"
./run.sh unroll --mode wsm $scroll $scan plan || echo "exit $?"
echo "--- after"
./run.sh compact-scans unroll --mode wsm $scroll $scan plan
