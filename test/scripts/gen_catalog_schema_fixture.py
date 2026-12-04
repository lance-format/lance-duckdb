"""Generate test/data/catalog_schema_fixture.lance using PyLance 15."""

from decimal import Decimal
from pathlib import Path

import lance
import pyarrow as pa


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "catalog_schema_fixture.lance"
    lance.write_dataset(pa.table({"price": [17]}), path, enable_v2_manifest_paths=False)
    decimal = pa.array([Decimal("11.25")], type=pa.decimal256(20, 2))
    lance.write_dataset(pa.table({"price": decimal}), path, mode="overwrite")

    field = pa.field("price", pa.int64(), metadata={"duckdb_default_expr": "ARRAY(SELECT 1,2)"})
    lance.write_dataset(pa.Table.from_batches([], schema=pa.schema([field])), path, mode="overwrite")

    schema = pa.schema([("half", pa.float16()), ("payload", pa.struct([("price", pa.decimal128(10, -2))]))])
    dataset = lance.write_dataset(pa.Table.from_batches([], schema=schema), path, mode="overwrite")
    dataset.alter_columns({"path": "half", "name": "a\x00b"})
