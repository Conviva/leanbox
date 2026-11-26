# leanbox

LeanBox - a faster, inlinable/memory-efficient `Box<dyn Any>/Box<dyn T>` that supports Clone, Debug, and dispatch.

A good choice for applications such as interpreters, data pipelines, databases, and many others that need a Box type
capable of supporting multiple underlying types, but want to improve on the downsides of `Box<dyn Any>`.
- No extra allocation when the size of type is below a configurable inlined size
- Very fast type checking - no need for dynamic dispatch
- Does not use extra space to store inline flag
- Fixed type at creation time, cannot change the type later
- Just like `Box<dyn Any>`, supports a variable number of types
- Support for Clone and Debug
- Support for fast "dynamic dispatch" using `dispatch()` methods, if the types are known ahead of time

I do not believe there are any other crates out there that combines memory, type-checking, and dispatch efficiency, plus dynamic structs, into one crate.

Sorry, due to the type checking used, only static types (ie no refs or pointers with non-static lifetimes) are
allowed.

There are a couple of different variants:
- [`LeanBox`] stores metadata and type info inline for each box - faster but uses more space
- [`LeanBoxWithMeta`] - variant that allows you to store a custom metadata struct for each stored type

The types use a common parameter N, which is the number of u64 or 8-byte units to use as the base size of each box.
Types up to `N * 8` bytes with alignment `<= 8` are stored inline; larger or over-aligned types (such as `u128`/`i128`)
automatically fall back to heap allocation.
What common types can be inlined with various N?
- N=1: `u64`, `i64`, `f64`, `bool`, and smaller primitives/structs
- N=2: `&'static str`, `Option<u64>`, `Arc<str>`, `Duration`
- N=3: `String` and most alternative string types, `Vec`

### Getting Started

Getting started is very easy.  This creates a [LeanBox] with a default N of 3, enough to inline Strings:
```rust
use leanbox::LeanBox;
let lb: LeanBox = LeanBox::new("hello".to_string());
assert_eq!(lb.downcast_ref::<String>(), Some(&"hello".to_string()));
```

Note that the type annotation is needed to avoid specifying N, although you can specify it manually:
```rust
use leanbox::LeanBox;
let lb = LeanBox::<3>::new("hello".to_string());
assert_eq!(lb.downcast_ref::<String>(), Some(&"hello".to_string()));
```

### Dynamic Structs

There are also "dynamic struct" data structures -- a way to compose multiple
LeanBoxes together into a runtime-configurable Struct type!   See the following types:

- [boxstruct::RegistryBoxStruct]
- [boxstruct::RegistryImBoxStruct] - immutable BoxStruct with cheap cloning and type registry

Using a registry saves metadata space for each element so it is just per type, for a bit slower cloning and
dropping operations (no effect on field access).
```rust
use leanbox::{RegistryBoxStruct, BoxStructOps};
let registry = leanbox::default_type_registry();
let mut s = RegistryBoxStruct::new(registry.clone());

assert_eq!(s.init_new_field(2u64), 0);
assert_eq!(s.init_new_field("bar"), 1);
assert_eq!(s.safe_get_ref::<u64>(0).unwrap(), &2);
```

A common pattern is to have a global registry as a static.  This does not impact performance:
```rust
use once_cell::sync::Lazy;
use std::sync::Arc;
use leanbox::{TypeRegistry, RegistryBoxStruct};
static REGISTRY2: Lazy<Arc<TypeRegistry<(), 3>>> = Lazy::new(|| leanbox::default_type_registry());
let mut s = RegistryBoxStruct::new(REGISTRY2.clone());
```

### Dynamic Dispatch

LeanBox supports a form of dynamic dispatch using dispatch functions - functions that can return a type O given
the input type ID and erased box.  The `typed_dispatcher!` macro lets one easily generate such functions for
a static list of types:
```rust
use leanbox::{LeanBox, typed_dispatcher};
let box1: LeanBox = LeanBox::new(245u64);
let box2: LeanBox = LeanBox::new(0i64);
let is_zero = typed_dispatcher!(|n| *n == 0, u64, i64);
assert_eq!(box1.dispatch(is_zero), false);
assert_eq!(box2.dispatch(is_zero), true);
```

`typed_dispatcher!` generates very fast match-style dispatchers, similar to the approach taken by `enum_dispatch`
crate.
For now, however, types that are not known by the macro will panic.  In the future, it might be possible to fall
back on [TypeRegistry] custom metadata.  It is also possible to define your own dispatcher function.

Since this is a macro, it is MUCH more flexible than Rust `dyn` dynamic dispatch, where trait methods
need to be "object safe".  For example, function signatures using generics like
`fn serialize<S>(&self, serializer: S)` cannot be used with dyn, but can here.

It is also possible to put const fn's in custom metadata, and use those to do a kind of dynamic dispatch.
This is slower than `typed_dispatcher!`, but has the advantage that every type in a given LeanBox or BoxStruct
using the same C custom metadata would support the same metadata, and thus would never panic.  However, you are
subject to the restrictions of using `fn` - such as no generics.

### Development notes

Run `cargo readme > README.md` to regenerate the README and keep it in sync with this lib doc.

### Contributors

Thanks to everyone who contributed to leanbox during its development:

- Evan Chan ([@velvia](https://github.com/velvia))
- Qichu Gong ([@pupucat](https://github.com/pupucat))
- Yunan Zhao ([@yzhaoconviva](https://github.com/yzhaoconviva))
- Gaoxiang Zhang ([@zanoes](https://github.com/zanoes))
- Zaid Humayun ([@redixhumayun](https://github.com/redixhumayun))
- Chenqi Liu ([@CLiu5966](https://github.com/CLiu5966))
- Debasish Ghosh
- Sherif Ebady

License: Apache-2.0
