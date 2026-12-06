#!/usr/bin/env bash
# runs round 2 end to end; log in round2_log.txt
# data folder: $VERIAGENT_DATA, or ../data by default
cd "$(dirname "$0")"
DATA="${VERIAGENT_DATA:-../data}"
python -c "
import glob, sys
import pyarrow.parquet as pq
files = sorted(glob.glob(sys.argv[1] + '/*/fresh-*.parquet'))
if not files: sys.exit('no fresh-*.parquet shards under ' + sys.argv[1])
for f in files: print(f, pq.ParquetFile(f).metadata.num_rows)
" "$DATA" || exit 1
python -u prepare2.py || exit 1
CLIP_FP32=1 python -u extract.py 2>&1 | grep --line-buffered -E "done|^\{|Error|Traceback" || exit 1
python -u check_fp32.py 2>&1 | grep -E "cosine|Error"
python -u experiments_v2.py || exit 1
echo ROUND2_FINISHED
