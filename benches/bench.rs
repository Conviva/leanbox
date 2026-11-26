//! Benchmark comparing read/write of numbers across different dynamic Box implementations
//! as well as DynamicStruct implementations.
//!
//! Each iteration of the benchmark executes the Fibonacci sequence:
//! Let there be two boxes of u64's, a and b.
//! 1. Initialize a and b to 1u64.
//! 2. Calculate the new sum = a + b
//! 3. Write b into a, and write the new sum into b.
//! 4. Repeat 2-3

use std::{any::Any, sync::Arc};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use flexstr::shared_str;
use leanbox::{
    boxstruct::{RegistryBoxStruct, RegistryImBoxStruct, SharedSchemaBoxStruct},
    BoxStructOps, LeanBox, TypeRegistry,
};
use once_cell::sync::Lazy;

fn newleanbox_fibonacci(c: &mut Criterion) {
    let mut group = c.benchmark_group("new LeanBox<4>");
    group.throughput(Throughput::Elements(1));
    group.bench_function("fibonacci u64", |b| {
        let mut a_box = LeanBox::<4>::new(1u64);
        let mut b_box = LeanBox::<4>::new(1u64);

        b.iter(|| {
            let a = *(a_box.downcast_ref::<u64>().expect("Wrong type reading a"));
            let b = *(b_box.downcast_ref::<u64>().expect("Wrong type reading b"));
            let sum = a + b;
            let mut_a = a_box.downcast_mut::<u64>().expect("Wrong type writing a");
            let mut_b = b_box.downcast_mut::<u64>().expect("Wrong type writing b");
            *mut_a = b;
            *mut_b = sum;
        })
    });
    group.finish();
}

static REGISTRY: Lazy<Arc<TypeRegistry<(), 3>>> = Lazy::new(|| Arc::new(TypeRegistry::new()));

fn registryboxstruct_fibonacci(c: &mut Criterion) {
    let mut group = c.benchmark_group("RegistryBoxStruct<3>");
    group.throughput(Throughput::Elements(1));
    group.bench_function("fibonacci u64", |b| {
        let mut s = RegistryBoxStruct::new(REGISTRY.clone());
        assert!(s.init_new_field(1u64) == 0);
        assert!(s.init_new_field(1u64) == 1);

        b.iter(|| {
            let a = *(s.safe_get_ref::<u64>(0).expect("Wrong type reading a"));
            let b = *(s.safe_get_ref::<u64>(1).expect("Wrong type reading b"));
            let sum = a + b;
            s.safe_set(0, b).expect("Cannot write to a");
            s.safe_set(1, sum).expect("Cannot write to b");
        })
    });
    group.finish();
}

fn registryboxstruct_clone_and_drop(c: &mut Criterion) {
    let mut s = RegistryBoxStruct::new(REGISTRY.clone());

    // Create 10 fields, 7 primitives, 3 strings, 1 long
    assert!(s.init_new_field(1u64) == 0);
    assert!(s.init_new_field(1u64) == 1);
    assert!(s.init_new_field(1u64) == 2);
    assert!(s.init_new_field(1u64) == 3);
    assert!(s.init_new_field(1u64) == 4);
    assert!(s.init_new_field(1u64) == 5);
    assert!(s.init_new_field(1u64) == 6);
    assert!(s.init_new_field(shared_str!("pa shall be free")) == 7);
    assert!(s.init_new_field(shared_str!("pa shall be free")) == 8);
    assert!(
        s.init_new_field(shared_str!(
            "pa shall be free, but many others are not reasonable at all"
        )) == 9
    );

    c.bench_function("RegistryBoxStruct cloning and dropping", |b| {
        b.iter(|| {
            s.clone().len();
        })
    });
}

fn imboxstruct_fibonacci(c: &mut Criterion) {
    let mut group = c.benchmark_group("RegistryImBoxStruct<3>");
    group.throughput(Throughput::Elements(1));
    group.bench_function("fibonacci u64", |b| {
        let mut s = RegistryImBoxStruct::<()>::new(REGISTRY.clone());
        assert!(s.init_new_field(1u64, &()) == 0);
        assert!(s.init_new_field(1u64, &()) == 1);

        b.iter(|| {
            let a = *(s.safe_get_ref::<u64>(0).expect("Wrong type reading a"));
            let b = *(s.safe_get_ref::<u64>(1).expect("Wrong type reading b"));
            let sum = a + b;
            s.safe_set(0, b).expect("Cannot write to a");
            s.safe_set(1, sum).expect("Cannot write to b");
        })
    });
    group.finish();
}

fn imboxstruct_clone_and_drop(c: &mut Criterion) {
    let mut s = RegistryImBoxStruct::<()>::new(REGISTRY.clone());

    // Create 10 fields, 7 primitives, 3 strings, 1 long
    assert!(s.init_new_field(1u64, &()) == 0);
    assert!(s.init_new_field(1u64, &()) == 1);
    assert!(s.init_new_field(1u64, &()) == 2);
    assert!(s.init_new_field(1u64, &()) == 3);
    assert!(s.init_new_field(1u64, &()) == 4);
    assert!(s.init_new_field(1u64, &()) == 5);
    assert!(s.init_new_field(1u64, &()) == 6);
    assert!(s.init_new_field(shared_str!("pa shall be free"), &()) == 7);
    assert!(s.init_new_field(shared_str!("pa shall be free"), &()) == 8);
    assert!(
        s.init_new_field(
            shared_str!("pa shall be free, but many others are not reasonable at all"),
            &()
        ) == 9
    );

    c.bench_function(
        "RegistryImBoxStruct cloning and dropping - 10 fields 7 primitives",
        |b| {
            b.iter(|| {
                s.clone().len();
            })
        },
    );
}

fn shared_schema_boxstruct_fibonacci(c: &mut Criterion) {
    let mut group = c.benchmark_group("SharedSchemaBoxStruct<(), 3>");
    group.throughput(Throughput::Elements(1));
    group.bench_function("fibonacci u64", |b| {
        let boxes = [LeanBox::<3>::new(1u64), LeanBox::<3>::new(1u64)];
        let mut s = SharedSchemaBoxStruct::from_leanboxes(&boxes[..]);

        b.iter(|| {
            let a = *(s.safe_get_ref::<u64>(0).expect("Wrong type reading a"));
            let b = *(s.safe_get_ref::<u64>(1).expect("Wrong type reading b"));
            let sum = a + b;
            s.safe_set(0, b).expect("Cannot write to a");
            s.safe_set(1, sum).expect("Cannot write to b");
        })
    });
    group.finish();
}

fn boxdynany_fibonacci(c: &mut Criterion) {
    let mut group = c.benchmark_group("Box<dyn Any>");
    group.throughput(Throughput::Elements(1));
    group.bench_function("fibonacci u64", |b| {
        let mut a_box: Box<dyn Any> = Box::new(1u64);
        let mut b_box: Box<dyn Any> = Box::new(1u64);

        b.iter(|| {
            let a = *(a_box.downcast_ref::<u64>().expect("Wrong type reading a"));
            let b = *(b_box.downcast_ref::<u64>().expect("Wrong type reading b"));
            let sum = a + b;
            let mut_a = a_box.downcast_mut::<u64>().expect("Wrong type writing a");
            let mut_b = b_box.downcast_mut::<u64>().expect("Wrong type writing b");
            *mut_a = b;
            *mut_b = sum;
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    newleanbox_fibonacci,
    registryboxstruct_fibonacci,
    registryboxstruct_clone_and_drop,
    imboxstruct_fibonacci,
    imboxstruct_clone_and_drop,
    shared_schema_boxstruct_fibonacci,
    boxdynany_fibonacci
);

criterion_main!(benches);
