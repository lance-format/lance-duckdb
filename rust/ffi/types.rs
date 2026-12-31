use std::borrow::Cow;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use lance::dataset::statistics::DatasetStatisticsExt;
use lance::session::Session;
use lance::Dataset;
use lance_core::cache::{CacheBackend, CacheKey};

use crate::datafusion_stream::DataFusionStream;
use crate::scanner::{LanceStream, LanceTakeStream};

use super::namespace_tags::ManagedTags;
use super::projection;
use super::source_resolver::SourceResolutionState;

pub(crate) type SchemaHandle = Arc<Schema>;

pub(crate) struct SessionHandle {
    pub(crate) session: Arc<Session>,
    // Lance does not expose clearing its index cache through Session.
    pub(crate) index_cache: Arc<dyn CacheBackend>,
    // Derived source sessions share these backends but clear neither on close.
    pub(crate) metadata_cache: Arc<dyn CacheBackend>,
    pub(crate) source_resolution: Option<Arc<SourceResolutionState>>,
    pub(crate) clear_caches_on_close: bool,
}

struct FieldBytesKey(String);

impl CacheKey for FieldBytesKey {
    type ValueType = Vec<(u32, u64)>;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }

    fn type_name() -> &'static str {
        "lance_duckdb.FieldBytes"
    }
}

pub(crate) struct DatasetHandle {
    pub(crate) dataset: Arc<Dataset>,
    pub(super) managed_tags: Option<ManagedTags>,
    pub(crate) read_schema: SchemaHandle,
    pub(crate) base_projection: Arc<[String]>,
    pub(crate) fts_projection: Arc<[String]>,
}

impl DatasetHandle {
    pub(crate) fn new(dataset: Arc<Dataset>) -> Self {
        let read_schema: Schema = (&projection::materialized_schema(dataset.schema())).into();
        let read_schema = Arc::new(read_schema);
        let base_projection = projection::build_base_projection(&read_schema);
        let fts_projection = projection::build_fts_projection(&base_projection);
        Self {
            dataset,
            managed_tags: None,
            read_schema,
            base_projection,
            fts_projection,
        }
    }

    /// The bytes on disk of each field ID. Lance reads the metadata of every
    /// data file for them, so the session keeps them for each version.
    pub(crate) async fn field_bytes(&self) -> lance::Result<Arc<Vec<(u32, u64)>>> {
        let manifest = self.dataset.manifest();
        let location = self.dataset.manifest_location();
        // A table that was dropped and created again has the same URI and
        // version numbers, but another commit time and manifest object.
        let key = FieldBytesKey(format!(
            "{}|{}|{}|{:?}",
            self.dataset.uri(),
            location.path,
            manifest.timestamp_nanos,
            location.e_tag
        ));
        let session = self.dataset.session();
        session
            .file_metadata_cache()
            .get_or_insert_with_key(key, || async {
                let stats = self.dataset.calculate_data_stats().await?;
                Ok(stats
                    .fields
                    .iter()
                    .map(|field| (field.id, field.bytes_on_disk))
                    .collect())
            })
            .await
    }

    pub(crate) fn with_dataset(&self, dataset: Dataset) -> Self {
        Self {
            managed_tags: self.managed_tags.clone(),
            ..Self::new(Arc::new(dataset))
        }
    }
}

pub(crate) enum StreamHandle {
    Lance(LanceStream),
    Take(LanceTakeStream),
    DataFusion(DataFusionStream),
    HybridBlob(super::search::HybridBlobStream),
    Batches(std::vec::IntoIter<RecordBatch>),
}

impl StreamHandle {
    pub(crate) fn next_batch(&mut self) -> Result<Option<RecordBatch>, anyhow::Error> {
        match self {
            StreamHandle::Lance(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::Take(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::DataFusion(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::HybridBlob(stream) => stream.next_batch(),
            StreamHandle::Batches(iter) => Ok(iter.next()),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int64Array, RecordBatchIterator};
    use arrow::datatypes::{DataType, Field};
    use lance::dataset::builder::DatasetBuilder;
    use lance_core::utils::tempfile::TempStrDir;

    use super::*;

    #[test]
    fn datasets_of_one_session_share_field_bytes() {
        let dir = TempStrDir::default();
        let uri = format!("{}/t.lance", dir.as_str());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((0..10_i64).collect::<Vec<_>>()))],
        )
        .unwrap();
        crate::runtime::block_on(async {
            let reader = || RecordBatchIterator::new([Ok(batch.clone())], schema.clone());
            let mut written = Dataset::write(reader(), &uri, None).await.unwrap();
            let session = Arc::new(Session::default());
            let open = || async {
                let builder = DatasetBuilder::from_uri(&uri).with_session(session.clone());
                DatasetHandle::new(Arc::new(builder.load().await.unwrap()))
            };
            let first = open().await.field_bytes().await.unwrap();
            let second = open().await.field_bytes().await.unwrap();
            assert!(first[0].1 > 0);
            assert!(Arc::ptr_eq(&first, &second));

            written.append(reader(), None).await.unwrap();
            let appended = open().await.field_bytes().await.unwrap();
            assert!(appended[0].1 > first[0].1);

            // The same URI and version, but another table.
            drop(written);
            std::fs::remove_dir_all(&uri).unwrap();
            let column = Arc::new(Int64Array::from_iter_values(
                (0..1000_i64).map(|i| i * i * 7919),
            ));
            let other = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
            let reader = RecordBatchIterator::new([Ok(other)], schema.clone());
            Dataset::write(reader, &uri, None).await.unwrap();
            let recreated = open().await;
            assert_eq!(recreated.dataset.manifest().version, 1);
            assert!(recreated.field_bytes().await.unwrap()[0].1 > first[0].1);
        })
        .unwrap();
    }
}
