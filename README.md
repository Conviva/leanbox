# leanbox

LeanBox - a faster, inlinable/memory-efficient `Box<dyn Any>` that supports Clone and Debug.

A good choice for applications such as interpreters, data pipelines, databases, and many others that need a Box type
capable of supporting multiple underlying types, but want to improve on the downsides of `Box<dyn Any>`.
- No extra allocation when the size of type is below a configurable inlined size
- Very fast type checking - no need for dynamic dispatch
- Does not use extra space to store inline flag
- Fixed type at creation time, cannot change the type later
- Just like `Box<dyn Any>`, supports a variable number of types
- Support for fast "dynamic dispatch" using `dispatch()` methods, if the types are known ahead of time

I do not believe there are any other crates out there that combines memory, type-checking, and dispatch efficiency, plus dynamic structs, into one crate.

Sorry, due to the type checking used, only static types (ie no refs or pointers with non-static lifetimes) are
allowed.

There are a couple of different variants:
- [`LeanBox`] stores metadata and type info inline for each box - faster but uses more space
- [`LeanBoxWithMeta`] - variant that allows you to store a custom metadata struct for each stored type
- [`RegistryLeanBox`] - must register (via attr macro) all possible types ahead of time.  Uses registry, a bit
                        slower but saves space

The types use a common parameter N, which is the number of u64 or 8-byte units to use as the base size of each box.
What common types can be inlined with various N?
- N=1: u64 and smaller things
- N=2: u128, &'static str
- N=3: String and most alternative string types, Vec

### Getting Started

Getting started is very easy.  This creates a [LeanBox] with a default N of 3, enough to inline Strings:
```rust
use leanbox::LeanBox;
let lb: LeanBox = LeanBox::new(-11i128);
assert!(lb.downcast_ref::<i128>() == Some(&-11));
```

Note that the type annotation is needed to avoid specifying N, although you can specify it manually:
```rust
use leanbox::LeanBox;
let lb = LeanBox::<3>::new(-11i128);
assert!(lb.downcast_ref::<i128>() == Some(&-11));
```

### Dynamic Structs

There are also "dynamic struct" data structures -- a way to compose multiple
LeanBoxes together into a runtime-configurable Struct type!   See the following types:

- [boxstruct::RegistryBoxStruct]
- [boxstruct::SharedSchemaBoxStruct]

Using a registry saves metadata space for each element so it is just per type, for a bit slower cloning and
dropping operations (no effect on field access).
```rust
let registry = leanbox::default_type_registry();
let mut s = leanbox::RegistryBoxStruct::new(registry.clone());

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
