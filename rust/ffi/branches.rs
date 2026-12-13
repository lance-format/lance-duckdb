use std::collections::HashSet;
use std::ffi::c_char;

use lance::dataset::refs::check_valid_branch;
use lance_namespace::models::{
    CreateTableBranchRequest, DeleteTableBranchRequest, ListTableBranchesRequest,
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

// A case-insensitive filesystem can resolve a differently spelled parent.
// Check the exact ref before asking Lance to record its name in the lineage.
async fn require_branch(
    namespace: &dyn LanceNamespace,
    id: &[String],
    name: &str,
) -> FfiResult<()> {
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
        if page.branches.contains_key(name) {
            return Ok(());
        }
        let Some(next) = page.page_token.filter(|s| !s.is_empty()) else {
            return Err(branch_error(format!("branch {name} does not exist")));
        };
        if !seen.insert(next.clone()) {
            return Err(branch_error("repeated branch page token"));
        }
        page_token = Some(next);
    }
}

pub(super) unsafe fn mutate_branch(
    namespace: &dyn LanceNamespace,
    id: Vec<String>,
    change: *const LanceBranchChange,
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
        runtime::block_on(require_branch(namespace, &id, source)).map_err(branch_error)??;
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
