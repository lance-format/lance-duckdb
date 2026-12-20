//! Compare raw kernels with the same DuckDB results checked by SQLLogicTest.
//! Differences are diagnostic. The extension can preserve semantics by declining pushdown.

use std::sync::Arc;

use arrow::array::{
    make_comparator, Array, ArrayRef, AsArray, Float64Array, Int32Array, ListArray, StringArray,
};
use arrow::compute::{cast, concat_batches, kernels::cmp::lt, SortOptions};
use arrow::datatypes::{DataType, Int32Type, Int64Type, Int8Type};
use arrow::record_batch::RecordBatch;
use datafusion::prelude::SessionContext;
use serde::de::DeserializeOwned;

fn rows<const N: usize>(tsv: &'static str, header: &str, count: usize) -> Vec<[&'static str; N]> {
    let mut lines = tsv.lines();
    assert_eq!(lines.next(), Some(header));
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate() {
        let fields: [&str; N] = line.split('\t').collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(fields[0], (i + 1).to_string());
        rows.push(fields);
    }
    assert_eq!(rows.len(), count);
    rows
}

async fn project(count: usize, columns: Vec<(&str, ArrayRef)>, expr: &str) -> ArrayRef {
    let ids: ArrayRef = Arc::new(Int32Array::from_iter_values(1..=count as i32));
    let input =
        RecordBatch::try_from_iter([("id", ids.clone())].into_iter().chain(columns)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_batch("cases", input).unwrap();
    let batches = ctx
        .sql(&format!("SELECT id, {expr} FROM cases ORDER BY id"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let result = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(result.column(0), &ids);
    result.column(1).clone()
}

fn drift<T: Eq>(reference: &T, previous: &T, actual: &T) -> Option<&'static str> {
    if actual == previous {
        None
    } else if actual == reference {
        Some("resolved")
    } else if previous == reference {
        Some("new")
    } else {
        Some("changed")
    }
}

#[test]
fn classify_observations() {
    assert_eq!(drift(&Some(1), &None, &None), None);
    assert_eq!(drift(&Some(1), &Some(1), &None), Some("new"));
    assert_eq!(drift(&None, &Some(1), &None), Some("resolved"));
    assert_eq!(drift(&None, &Some(1), &Some(2)), Some("changed"));
}

fn report<const N: usize, T: DeserializeOwned + Eq + std::fmt::Debug>(
    family: &str,
    rows: &[[&str; N]],
    arrow: Vec<Option<T>>,
    datafusion: Vec<Option<T>>,
) {
    assert_eq!(arrow.len(), rows.len());
    assert_eq!(datafusion.len(), rows.len());
    let mut differences = [Vec::new(), Vec::new()];
    for (i, row) in rows.iter().enumerate() {
        let reference: Option<T> = serde_json::from_str(row[N - 3]).unwrap();
        for (j, (engine, actual)) in [("arrow", &arrow[i]), ("datafusion", &datafusion[i])]
            .into_iter()
            .enumerate()
        {
            let previous: Option<T> = serde_json::from_str(row[N - 2 + j]).unwrap();
            if *actual != reference {
                differences[j].push(i + 1);
            }
            if let Some(change) = drift(&reference, &previous, actual) {
                println!("semantics drift {family} id={} {engine} {change} duckdb={reference:?} previous={previous:?} actual={actual:?}", row[0]);
            }
        }
    }
    println!(
        "semantics {family} cases={} arrow_ids={:?} datafusion_ids={:?}",
        rows.len(),
        differences[0],
        differences[1]
    );
}

fn doubles<const N: usize>(rows: &[[&str; N]], col: usize) -> Float64Array {
    Float64Array::from_iter(rows.iter().map(|row| {
        serde_json::from_str::<Option<u64>>(row[col])
            .unwrap()
            .map(f64::from_bits)
    }))
}

#[tokio::test]
async fn try_cast_double_to_bigint() {
    let rows = rows::<5>(
        include_str!("../test/data/semantics/cast.tsv"),
        "id\tbits\tduckdb\tarrow\tdatafusion",
        30,
    );
    let x = doubles(&rows, 1);
    let raw = cast(&x, &DataType::Int64).unwrap();
    let df = project(
        rows.len(),
        vec![("x", Arc::new(x))],
        "TRY_CAST(x AS BIGINT)",
    )
    .await;
    report(
        "cast",
        &rows,
        raw.as_primitive::<Int64Type>().iter().collect(),
        df.as_primitive::<Int64Type>().iter().collect(),
    );
}

#[tokio::test]
async fn try_cast_double_to_tinyint() {
    let rows = rows::<5>(
        include_str!("../test/data/semantics/narrow.tsv"),
        "id\tbits\tduckdb\tarrow\tdatafusion",
        16,
    );
    let x = doubles(&rows, 1);
    let raw = cast(&x, &DataType::Int8).unwrap();
    let df = project(
        rows.len(),
        vec![("x", Arc::new(x))],
        "TRY_CAST(x AS TINYINT)",
    )
    .await;
    report(
        "narrow",
        &rows,
        raw.as_primitive::<Int8Type>().iter().collect(),
        df.as_primitive::<Int8Type>().iter().collect(),
    );
}

#[tokio::test]
async fn try_cast_string_to_bigint() {
    let rows = rows::<5>(
        include_str!("../test/data/semantics/parse.tsv"),
        "id\ts\tduckdb\tarrow\tdatafusion",
        20,
    );
    let x = StringArray::from_iter(rows.iter().map(|row| (row[1] != "null").then_some(row[1])));
    let raw = cast(&x, &DataType::Int64).unwrap();
    let df = project(
        rows.len(),
        vec![("x", Arc::new(x))],
        "TRY_CAST(x AS BIGINT)",
    )
    .await;
    report(
        "parse",
        &rows,
        raw.as_primitive::<Int64Type>().iter().collect(),
        df.as_primitive::<Int64Type>().iter().collect(),
    );
}

#[tokio::test]
async fn less_than_doubles() {
    let rows = rows::<6>(
        include_str!("../test/data/semantics/float.tsv"),
        "id\tlhs\trhs\tduckdb\tarrow\tdatafusion",
        20,
    );
    let (lhs, rhs) = (doubles(&rows, 1), doubles(&rows, 2));
    let raw = lt(&lhs, &rhs).unwrap();
    let df = project(
        rows.len(),
        vec![("lhs", Arc::new(lhs)), ("rhs", Arc::new(rhs))],
        "lhs < rhs",
    )
    .await;
    report(
        "float",
        &rows,
        raw.iter().collect(),
        df.as_boolean().iter().collect(),
    );
}

#[tokio::test]
async fn less_than_integer_lists() {
    let rows = rows::<6>(
        include_str!("../test/data/semantics/list.tsv"),
        "id\tlhs\trhs\tduckdb\tarrow\tdatafusion",
        24,
    );
    let lists = |col: usize| {
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
            rows.iter()
                .map(|row| serde_json::from_str::<Option<Vec<Option<i32>>>>(row[col]).unwrap()),
        ))
    };
    let (lhs, rhs) = (lists(1), lists(2));
    let cmp = make_comparator(lhs.as_ref(), rhs.as_ref(), SortOptions::default()).unwrap();
    // Only compare non-null lists. Inner nulls follow the kernel's sort order.
    let raw = (0..rows.len())
        .map(|i| (lhs.is_valid(i) && rhs.is_valid(i)).then(|| cmp(i, i).is_lt()))
        .collect();
    let df = project(rows.len(), vec![("lhs", lhs), ("rhs", rhs)], "lhs < rhs").await;
    report("list", &rows, raw, df.as_boolean().iter().collect());
}
