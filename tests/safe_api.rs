#![forbid(unsafe_code)]

use std::sync::Arc;

use leanbox::{
    boxstruct::RegistryImBoxStruct, default_type_registry, typed_dispatcher, typed_zip_dispatcher,
    BoxStructOps, ErasedRef, LeanBox, TypeRegistry,
};

#[test]
fn test_forbid_unsafe_dispatch_and_custom_erased_ref() {
    // Default N = 3
    let b1: LeanBox = LeanBox::new("hello".to_string());
    let b2: LeanBox = LeanBox::new(42u64);
    let len_or_val = typed_dispatcher!(|v| v.to_string().len(), String, u64);
    assert_eq!(b1.dispatch(len_or_val), 5);
    assert_eq!(b2.dispatch(len_or_val), 2);

    // Non-default N = 4 works seamlessly with the same macro syntax
    let b4_a = LeanBox::<4>::new(10i64);
    let b4_b = LeanBox::<4>::new(10i64);
    let b4_c = LeanBox::<4>::new("ten");
    let eq_n4 = typed_zip_dispatcher!(|x, y| x == y, false, i64, &'static str);
    assert!(b4_a.zip_dispatch(&b4_b, eq_n4));
    assert!(!b4_a.zip_dispatch(&b4_c, eq_n4));

    // Custom hand-written safe dispatcher using ErasedRef directly
    let describe = |r: ErasedRef<'_, 3>| {
        if let Some(s) = r.downcast_ref::<String>() {
            format!("str:{s}")
        } else if r.is::<u64>() {
            format!("u64:{}", r.downcast_ref::<u64>().unwrap())
        } else {
            "other".to_string()
        }
    };
    assert_eq!(b1.dispatch(describe), "str:hello");
    assert_eq!(b2.dispatch(describe), "u64:42");

    // RegistryBoxStruct + RegistryImBoxStruct::get_change_struct in 100% safe external code
    let reg: Arc<TypeRegistry<(), 3>> = default_type_registry();
    let mut before = RegistryImBoxStruct::new(reg.clone());
    before.init_new_field(10u64, &());
    before.init_new_field("same".to_string(), &());

    let mut after = before.clone();
    after.safe_set(0, 99u64).unwrap();

    let eq = typed_zip_dispatcher!(|a, b| a == b, false, u64, String);
    let diff = RegistryImBoxStruct::get_change_struct(&before, &after, (), &(), eq);
    assert_eq!(diff.safe_get_ref::<u64>(0), Some(&99));
    assert_eq!(diff.safe_get_ref::<()>(1), Some(&()));
}
