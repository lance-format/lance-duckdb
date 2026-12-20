//! Wrap a C export without changing its signature or ordinary error handling.
//! The target crate (not this host proc macro) selects the panic strategy.
use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, parse_quote, Error, ItemFn, ReturnType, Type, Visibility};

#[proc_macro_attribute]
pub fn ffi_guard(args: TokenStream, item: TokenStream) -> TokenStream {
    let mut function = parse_macro_input!(item as ItemFn);
    match wrap(&args.to_string(), &mut function) {
        Ok(()) => quote!(#function).into(),
        Err(err) => err.into_compile_error().into(),
    }
}

fn wrap(policy: &str, f: &mut ItemFn) -> syn::Result<()> {
    let sig = &f.sig;
    let name = &sig.ident;
    let abi = sig.abi.as_ref().and_then(|abi| abi.name.as_ref());
    if !matches!(f.vis, Visibility::Public(_))
        || !abi.is_some_and(|abi| abi.value() == "C")
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.variadic.is_some()
    {
        return Err(Error::new_spanned(
            sig,
            "expected a public non-generic extern C function",
        ));
    }
    for attr in &f.attrs {
        if attr
            .path()
            .segments
            .last()
            .is_some_and(|s| s.ident == "ffi_guard")
        {
            return Err(Error::new_spanned(attr, "duplicate ffi_guard"));
        }
    }

    let guard = quote!(crate::ffi::guard);
    let body = &f.block;
    let call = match policy {
        "fail_stop" => quote!(#guard::fail_stop(stringify!(#name), || #body)),
        "cleanup" if matches!(sig.output, ReturnType::Default) => {
            quote!(#guard::call(stringify!(#name), (), #guard::Policy::Cleanup, || #body))
        }
        "" => {
            let ReturnType::Type(_, ty) = &sig.output else {
                return Err(Error::new_spanned(
                    sig,
                    "void exports require an explicit policy",
                ));
            };
            let fallback = match &**ty {
                Type::Ptr(p) if p.mutability.is_some() => quote!(::std::ptr::null_mut()),
                Type::Ptr(_) => quote!(::std::ptr::null()),
                Type::Path(t) if t.path.is_ident("i32") || t.path.is_ident("i64") => quote!(-1),
                Type::Path(t)
                    if t.path.is_ident("usize") && name == "lance_exec_plan_partition_count" =>
                {
                    quote!(0)
                }
                _ => return Err(Error::new_spanned(ty, "no approved FFI panic fallback")),
            };
            quote!(#guard::call(stringify!(#name), #fallback, #guard::Policy::LastError, || #body))
        }
        _ => {
            return Err(Error::new_spanned(
                sig,
                "unknown policy or non-void cleanup",
            ))
        }
    };
    *f.block = parse_quote!({ #call });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_boundaries() {
        for (policy, source) in [
            ("", "pub fn f() -> i32 { 0 }"),
            ("", "pub extern \"C\" fn f<T>() -> i32 { 0 }"),
            ("", "pub async extern \"C\" fn f() -> i32 { 0 }"),
            ("", "pub extern \"C\" fn f() {}"),
            ("", "pub extern \"C\" fn f() -> usize { 0 }"),
            ("", "#[ffi_guard] pub extern \"C\" fn f() -> i32 { 0 }"),
            ("cleanup", "pub extern \"C\" fn f() -> i32 { 0 }"),
            ("unknown", "pub extern \"C\" fn f() {}"),
        ] {
            let mut f = syn::parse_str(source).unwrap();
            assert!(wrap(policy, &mut f).is_err(), "{source}");
        }
    }

    #[test]
    fn keeps_the_signature_and_wraps_once() {
        let mut f = parse_quote!(
            #[no_mangle]
            pub unsafe extern "C" fn sample(p: *mut u8) -> *mut u8 {
                return p;
            }
        );
        wrap("", &mut f).unwrap();
        let expanded = quote!(#f).to_string();
        assert!(expanded.contains("pub unsafe extern \"C\" fn sample"));
        assert!(expanded.contains("return p"));
        assert_eq!(expanded.matches("guard :: call").count(), 1);
        assert!(expanded.contains("null_mut"));
    }
}
