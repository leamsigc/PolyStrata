#!/bin/bash
# poly.13 bench install beside poly.12 (Bench brief 2026-12-12). Creates only; touches no other install. No GPU use.
set -u
P=<poly13-dir>; P12=<poly12-dir>
TAG=v0.2.20-poly.13; ASSET=strata-poly-linux-x64-hip-rdna2-71eddb27e6111acd.tar.gz
EXP=90b33f223016cb75404b7625a06685469880c73711e8d342f9f78cb5a14155e8
[ -e $P ] && { echo "$P exists; not touching it"; exit 1; }
mkdir -p $P/pkg $P<path> $P<path> $P<path> $P/data/models $P/data/packs $P/verify
cd $P
echo "== clone $(date -u +%FT%TZ)"
git clone -q --depth 1 --branch $TAG https://github.com/simplexai-labs/PolyStrata.git upstream || exit 1
git -C upstream log -1 --format='commit %H %cI' | tee $P/verify/source.txt
echo "== asset $(date -u +%FT%TZ)"
curl -sSfL -o pkg/$ASSET https://github.com/simplexai-labs/PolyStrata/releases/download/$TAG/$ASSET || exit 1
M=$(sha256sum pkg/$ASSET | cut -c1-64)
{ echo "asset: $ASSET (release $TAG, published 2026-12-10T13:04:24Z)"; echo "size: $(stat -c %s pkg/$ASSET) bytes (release: 183100795)"
  echo "sha256 measured: $M"; echo "sha256 expected (GitHub asset digest and release notes): $EXP"
  [ "$M" = "$EXP" ] && echo "MATCH" || echo "MISMATCH"; } | tee $P/verify/asset-sha256.txt
[ "$M" = "$EXP" ] || exit 1
echo "== venv $(date -u +%FT%TZ)"
python3 -m venv upstream/terminal/.venv && upstream/terminal/.venv/bin/pip -q install -r upstream/terminal/requirements.txt > $P/verify/venv.log 2>&1; echo "venv rc=$?"
upstream/terminal/.venv/bin/pip freeze > $P/verify/pip-freeze.txt; $P12/upstream/terminal/.venv/bin/pip freeze | diff - $P/verify/pip-freeze.txt > $P/verify/pip-freeze-vs-p12.diff && echo "pip freeze identical to poly.12" || { echo "pip freeze differs from poly.12:"; cat $P/verify/pip-freeze-vs-p12.diff; }
for t in strata_bench.py needle_bench.py; do diff -q $P12/upstream/terminal/tools/$t $P/upstream/terminal/tools/$t && echo "$t same as poly.12"; done
diff -q $P12/upstream/terminal/polystrata.py $P/upstream/terminal/polystrata.py && echo "polystrata.py same as poly.12"
du -sh $P; df -h / | tail -1; echo "== done $(date -u +%FT%TZ)"
