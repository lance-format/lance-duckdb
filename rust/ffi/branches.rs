use std::collections::{BTreeMap, HashSet};
use std::ffi::c_char;

use lance::dataset::refs::check_valid_branch;
use lance_namespace::models::{
    BranchContents, CreateTableBranchRequest, DeleteTableBranchRequest, ListTableBranchesRequest,
};
use lance_namespace::LanceNamespace;

use crate::error::{clear_last_error, set_last_error, ErrorCode};
use crate::runtime;

use super::util::{cstr_to_str, FfiError, FfiResult};

#[repr(C)]
pub struct LanceBranchChange {
    name: *const c_char,
    create: bool,
    from_branch: *const c_char,
    from_version: i64,
}

fn branch_error(err: impl std::fmt::Display) -> FfiError {
    FfiError::new(ErrorCode::DatasetVersions, err.to_string())
}

pub(super) enum BranchAuthority {
    Directory,
    Catalog,
}

async fn list_branches(
    namespace: &dyn LanceNamespace,
    id: &[String],
) -> FfiResult<BTreeMap<String, BranchContents>> {
    let mut branches = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut page_token = None;
    loop {
        let page = namespace
            .list_table_branches(ListTableBranchesRequest {
                id: Some(id.to_vec()),
                page_token,
                ..Default::default()
            })
            .await
            .map_err(branch_error)?;
        for (name, contents) in page.branches {
            if branches.insert(name, contents).is_some() {
                return Err(branch_error("duplicate branch across namespace pages"));
            }
        }
        let Some(next) = page.page_token.filter(|s| !s.is_empty()) else {
            return Ok(branches);
        };
        if !seen.insert(next.clone()) {
            return Err(branch_error("repeated branch page token"));
        }
        page_token = Some(next);
    }
}

pub(super) async fn catalog_branch_fields(
    namespace: &dyn LanceNamespace,
    id: &[String],
) -> FfiResult<Vec<String>> {
    let mut fields = Vec::new();
    for (name, contents) in list_branches(namespace, id).await? {
        if name == "main" {
            continue;
        }
        let micros = contents
            .create_at
            .checked_mul(1_000_000)
            .ok_or_else(|| branch_error("branch creation time is out of range"))?;
        if contents.parent_version < 0 || contents.manifest_size < 0 {
            return Err(branch_error("invalid branch version or manifest size"));
        }
        super::versions::push_branch_fields(
            &mut fields,
            name,
            contents.parent_branch,
            contents.parent_version,
            micros,
            contents.manifest_size,
            contents.metadata.unwrap_or_default(),
        );
    }
    Ok(fields)
}

pub(super) unsafe fn mutate_branch(
    namespace: &dyn LanceNamespace,
    id: Vec<String>,
    change: *const LanceBranchChange,
    authority: BranchAuthority,
) -> FfiResult<()> {
    // SAFETY: the caller keeps the change and its strings alive until dispatch completes.
    let (change, name, parent) = unsafe {
        let change = change
            .as_ref()
            .ok_or_else(|| branch_error("missing branch change"))?;
        (
            change,
            cstr_to_str(change.name, "branch")?,
            cstr_to_str(change.from_branch, "source branch")?,
        )
    };
    check_valid_branch(name).map_err(branch_error)?;
    let parent = super::versions::branch_of(Some(parent));
    if let Some(source) = parent {
        check_valid_branch(source).map_err(branch_error)?;
        // A case-insensitive filesystem can resolve a misspelled parent.
        // REST services validate the source during CreateTableBranch. A
        // separate list would impose an unrelated permission and race create.
        if matches!(authority, BranchAuthority::Directory) {
            let branches =
                runtime::block_on(list_branches(namespace, &id)).map_err(branch_error)??;
            if !branches.contains_key(source) {
                return Err(branch_error(format!("branch {source} does not exist")));
            }
        }
    }
    if change.from_version < 0 {
        return Err(branch_error("branch version must be positive"));
    }
    // A cancelled future can leave a store write in flight. Keep the catalog
    // lock and write ticket until the namespace returns.
    let rt = runtime::runtime().map_err(branch_error)?;
    if runtime::interrupt_hook().is_some_and(|hook| hook.interrupted()) {
        return Err(FfiError::new(ErrorCode::Runtime, "interrupted"));
    }
    if change.create {
        rt.block_on(namespace.create_table_branch(CreateTableBranchRequest {
            id: Some(id),
            name: name.to_owned(),
            from_branch: parent.map(str::to_owned),
            from_version: (change.from_version != 0).then_some(change.from_version),
            ..Default::default()
        }))
        .map_err(branch_error)?;
    } else {
        rt.block_on(namespace.delete_table_branch(DeleteTableBranchRequest {
            id: Some(id),
            name: name.to_owned(),
            ..Default::default()
        }))
        .map_err(branch_error)?;
    }
    Ok(())
}

pub(super) fn branch_status(result: FfiResult<()>) -> i32 {
    match result {
        Ok(()) => {
            clear_last_error();
            0
        }
        Err(err) => {
            set_last_error(err.code, err.message);
            -1
        }
    }
}
