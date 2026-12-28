use arrow::array::RecordBatch;
use datafusion::physical_plan::SendableRecordBatchStream;
use futures::StreamExt;

pub struct DataFusionStream {
    stream: SendableRecordBatchStream,
}

impl DataFusionStream {
    pub fn try_new(stream: SendableRecordBatchStream) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self { stream })
    }

    pub fn next(&mut self) -> Result<Option<RecordBatch>, datafusion_common::DataFusionError> {
        crate::runtime::block_on(async {
            let next = self.stream.next().await;
            match next {
                Some(Ok(batch)) => Ok(Some(batch)),
                Some(Err(err)) => Err(err),
                None => Ok(None),
            }
        })?
    }
}
