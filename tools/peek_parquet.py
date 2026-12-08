"""Print schema, row count and one truncated row of each parquet file given."""
import sys, pyarrow.parquet as pq
sys.stdout.reconfigure(encoding="utf-8")
for p in sys.argv[1:]:
    f = pq.ParquetFile(p)
    print("==", p, "rows", f.metadata.num_rows)
    print(f.schema_arrow)
    row = f.read_row_group(0).slice(0, 1).to_pylist()[0]
    for k, v in row.items():
        print(f"  [{k}] {str(v)[:500]!r}")
