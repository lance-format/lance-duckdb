use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;

use lance::dataset::refs::{Refs, TagContents};
use lance_namespace::models::{
    CreateTableTagRequest, DeleteTableTagRequest, DescribeTableVersionRequest,
    GetTableTagVersionRequest, ListTableTagsRequest,
};
use lance_namespace::{LanceNamespace, NamespaceError};

use super::namespace::RegisteredManifest;
use super::util::{FfiError, FfiResult};
use super::versions::branch_of;
use crate::error::{downcast_namespace_error, namespace_error_code, ErrorCode};

#[derive(Clone, Debug)]
pub(super) struct ManagedTags {
    namespace: Arc<dyn LanceNamespace>,
    table_id: Vec<String>,
}

fn tag_error(message: impl Into<String>) -> FfiError {
    FfiError::new(ErrorCode::DatasetVersions, message)
}

fn namespace_error(operation: &str, err: lance::Error) -> FfiError {
    FfiError::new(
        namespace_error_code(&err, ErrorCode::DatasetVersions),
        format!("namespace {operation}: {err}"),
    )
}

fn tag_target(branch: Option<String>, version: i64) -> FfiResult<(Option<String>, i64)> {
    if version < 1 {
        return Err(tag_error(format!("invalid tag version {version}")));
    }
    let branch = branch.filter(|name| branch_of(Some(name)).is_some());
    if let Some(name) = &branch {
        lance::dataset::refs::check_valid_branch(name).map_err(|err| tag_error(err.to_string()))?;
    }
    Ok((branch, version))
}

/// Catalog tags remain visible to callers that can enumerate them but lack
/// read permission on the physical tag files.
pub(super) fn storage_access_denied(err: &lance::Error) -> bool {
    let mut cause: Option<&(dyn Error + 'static)> = Some(err);
    while let Some(error) = cause {
        if matches!(
            error.downcast_ref::<object_store::Error>(),
            Some(
                object_store::Error::PermissionDenied { .. }
                    | object_store::Error::Unauthenticated { .. }
            )
        ) || error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
        {
            return true;
        }
        cause = error.source();
    }
    false
}

impl ManagedTags {
    pub(super) fn new(namespace: Arc<dyn LanceNamespace>, table_id: Vec<String>) -> Self {
        Self {
            namespace,
            table_id,
        }
    }

    pub(super) async fn catalog_tags(&self) -> FfiResult<HashMap<String, TagContents>> {
        self.read_tags(None).await
    }

    async fn read_tags(&self, exact: Option<&str>) -> FfiResult<HashMap<String, TagContents>> {
        let mut tags = HashMap::new();
        let mut page_token = None;
        let mut seen = HashSet::new();
        loop {
            let page = self
                .namespace
                .list_table_tags(ListTableTagsRequest {
                    id: Some(self.table_id.clone()),
                    page_token,
                    ..Default::default()
                })
                .await
                .map_err(|err| namespace_error("list_table_tags", err))?;
            for (name, tag) in page.tags {
                if exact.is_some_and(|wanted| wanted != name) {
                    continue;
                }
                let (branch, version) = tag_target(tag.branch, tag.version)?;
                let contents = TagContents {
                    branch,
                    version: version as u64,
                    manifest_size: usize::try_from(tag.manifest_size)
                        .map_err(|_| tag_error("invalid tag manifest size"))?,
                    created_at: None,
                    updated_at: None,
                    metadata: HashMap::new(),
                };
                if tags.insert(name, contents).is_some() {
                    return Err(tag_error("namespace listed the same tag more than once"));
                }
                if exact.is_some() {
                    return Ok(tags);
                }
            }
            let Some(next) = page.page_token.filter(|token| !token.is_empty()) else {
                return Ok(tags);
            };
            if !seen.insert(next.clone()) {
                return Err(tag_error("namespace returned a repeated tag page token"));
            }
            page_token = Some(next);
        }
    }

    async fn get(&self, tag: &str) -> FfiResult<Option<(Option<String>, i64)>> {
        let request = GetTableTagVersionRequest {
            id: Some(self.table_id.clone()),
            tag: tag.to_owned(),
            ..Default::default()
        };
        match self.namespace.get_table_tag_version(request).await {
            Ok(target) => tag_target(target.branch, target.version).map(Some),
            Err(err)
                if matches!(
                    downcast_namespace_error(&err),
                    Some(NamespaceError::TableTagNotFound { .. })
                ) =>
            {
                Ok(None)
            }
            Err(err) => Err(namespace_error("get_table_tag_version", err)),
        }
    }

    /// The point operation authorizes the read. Only the paginated listing
    /// returns the original spelling, which matters on case-insensitive stores.
    pub(super) async fn resolve(&self, tag: &str) -> FfiResult<Option<(Option<String>, i64)>> {
        let target = self.get(tag).await?;
        let tags = self.read_tags(Some(tag)).await?;
        match (&target, tags.get(tag)) {
            (None, None) => Ok(None),
            (Some((branch, version)), Some(listed))
                if listed.branch == *branch && listed.version == *version as u64 =>
            {
                Ok(target)
            }
            (Some(_), None) => Err(tag_error(format!(
                "tag {tag} does not exist with this spelling"
            ))),
            _ => Err(tag_error(format!(
                "namespace tag {tag} changed during lookup"
            ))),
        }
    }

    async fn registered(&self, branch: Option<String>, version: i64) -> FfiResult<bool> {
        let request = DescribeTableVersionRequest {
            id: Some(self.table_id.clone()),
            branch,
            version: Some(version),
            ..Default::default()
        };
        match self.namespace.describe_table_version(request).await {
            Ok(record) => RegisteredManifest::parse(&record.version, version)
                .map(|record| record.is_final())
                .map_err(tag_error),
            Err(err)
                if matches!(
                    downcast_namespace_error(&err),
                    Some(
                        NamespaceError::TableBranchNotFound { .. }
                            | NamespaceError::TableVersionNotFound { .. }
                    )
                ) =>
            {
                Ok(false)
            }
            Err(err) => Err(namespace_error("describe_table_version", err)),
        }
    }

    pub(super) async fn check_mutation(&self, tag: &str, version: Option<i64>) -> FfiResult<()> {
        if let Some(version) = version {
            if !self.registered(None, version).await? {
                return Err(tag_error(format!(
                    "no final registration for version {version}"
                )));
            }
        } else if !self.read_tags(Some(tag)).await?.contains_key(tag) {
            // Some services perform case-insensitive point deletes. Only the
            // catalog listing exposes the original spelling.
            return Err(tag_error(format!(
                "catalog tag {tag} does not exist with this spelling"
            )));
        }
        Ok(())
    }

    pub(super) async fn mutate(&self, tag: &str, version: Option<i64>) -> FfiResult<()> {
        match version {
            Some(version) => self
                .namespace
                .create_table_tag(CreateTableTagRequest {
                    id: Some(self.table_id.clone()),
                    tag: tag.to_owned(),
                    version,
                    ..Default::default()
                })
                .await
                .map(|_| ())
                .map_err(|err| namespace_error("create_table_tag", err)),
            None => self
                .namespace
                .delete_table_tag(DeleteTableTagRequest {
                    id: Some(self.table_id.clone()),
                    tag: tag.to_owned(),
                    ..Default::default()
                })
                .await
                .map(|_| ())
                .map_err(|err| namespace_error("delete_table_tag", err)),
        }
    }

    pub(super) async fn overlay_physical(
        &self,
        tags: &mut HashMap<String, TagContents>,
        physical: &Refs,
    ) -> FfiResult<()> {
        let legacy = match physical.tags().list().await {
            Ok(tags) => tags,
            Err(err) if storage_access_denied(&err) => return Ok(()),
            Err(err) => return Err(tag_error(format!("dataset tags: {err}"))),
        };
        let mut registered = HashMap::new();
        for (name, tag) in legacy {
            if tags.contains_key(&name) {
                continue;
            }
            // A name created since listing or aliased by a case-insensitive
            // backend cannot establish a physical-only tag.
            if self.get(&name).await?.is_some() {
                continue;
            }
            let version = i64::try_from(tag.version)
                .map_err(|_| tag_error("invalid physical tag version"))?;
            let target = tag_target(tag.branch.clone(), version)?;
            let visible = if let Some(value) = registered.get(&target) {
                *value
            } else {
                let value = self.registered(target.0.clone(), target.1).await?;
                registered.insert(target, value);
                value
            };
            if visible {
                tags.insert(name, tag);
            }
        }
        Ok(())
    }
}
