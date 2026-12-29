use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use lance::session::Session;
use lance::Dataset;
use lance_core::cache::CacheBackend;

use crate::datafusion_stream::DataFusionStream;
use crate::scanner::{LanceStream, LanceTakeStream};

use super::namespace_tags::ManagedTags;
use super::projection;
use super::source_resolver::SourceResolutionState;
use super::take::StartedTake;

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
    Started(StartedTake),
}

impl StreamHandle {
    pub(crate) fn next_batch(&mut self) -> Result<Option<RecordBatch>, anyhow::Error> {
        match self {
            StreamHandle::Lance(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::Take(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::DataFusion(stream) => stream.next().map_err(anyhow::Error::new),
            StreamHandle::HybridBlob(stream) => stream.next_batch(),
            StreamHandle::Batches(iter) => Ok(iter.next()),
            StreamHandle::Started(take) => take.next_batch(),
        }
    }
}
