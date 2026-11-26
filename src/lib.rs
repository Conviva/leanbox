//! LeanBox - a faster, inlinable/memory-efficient `Box<dyn Any>/Box<dyn T>` that supports Clone, Debug, and dispatch.
//!
//! A good choice for applications such as interpreters, data pipelines, databases, and many others that need a Box type
//! capable of supporting multiple underlying types, but want to improve on the downsides of `Box<dyn Any>`.
//! - No extra allocation when the size of type is below a configurable inlined size
//! - Very fast type checking - no need for dynamic dispatch
//! - Does not use extra space to store inline flag
//! - Fixed type at creation time, cannot change the type later
//! - Just like `Box<dyn Any>`, supports a variable number of types
//! - Support for Clone and Debug
//! - Support for fast "dynamic dispatch" using `dispatch()` methods, if the types are known ahead of time
//!
//! I do not believe there are any other crates out there that combines memory, type-checking, and dispatch efficiency, plus dynamic structs, into one crate.
//!
//! Sorry, due to the type checking used, only static types (ie no refs or pointers with non-static lifetimes) are
//! allowed.
//!
//! There are a couple of different variants:
//! - [`LeanBox`] stores metadata and type info inline for each box - faster but uses more space
//! - [`LeanBoxWithMeta`] - variant that allows you to store a custom metadata struct for each stored type
//!
//! The types use a common parameter N, which is the number of u64 or 8-byte units to use as the base size of each box.
//! Types up to `N * 8` bytes with alignment `<= 8` are stored inline; larger or over-aligned types (such as `u128`/`i128`)
//! automatically fall back to heap allocation.
//! What common types can be inlined with various N?
//! - N=1: `u64`, `i64`, `f64`, `bool`, and smaller primitives/structs
//! - N=2: `&'static str`, `Option<u64>`, `Arc<str>`, `Duration`
//! - N=3: `String` and most alternative string types, `Vec`
//!
//! ## Getting Started
//!
//! Getting started is very easy.  This creates a [LeanBox] with a default N of 3, enough to inline Strings:
//! ```
//! use leanbox::LeanBox;
//! let lb: LeanBox = LeanBox::new("hello".to_string());
//! assert_eq!(lb.downcast_ref::<String>(), Some(&"hello".to_string()));
//! ```
//!
//! Note that the type annotation is needed to avoid specifying N, although you can specify it manually:
//! ```
//! use leanbox::LeanBox;
//! let lb = LeanBox::<3>::new("hello".to_string());
//! assert_eq!(lb.downcast_ref::<String>(), Some(&"hello".to_string()));
//! ```
//!
//! ## Dynamic Structs
//!
//! There are also "dynamic struct" data structures -- a way to compose multiple
//! LeanBoxes together into a runtime-configurable Struct type!   See the following types:
//!
//! - [boxstruct::RegistryBoxStruct]
//! - [boxstruct::RegistryImBoxStruct] - immutable BoxStruct with cheap cloning and type registry
//!
//! Using a registry saves metadata space for each element so it is just per type, for a bit slower cloning and
//! dropping operations (no effect on field access).
//! ```
//! use leanbox::{RegistryBoxStruct, BoxStructOps};
//! let registry = leanbox::default_type_registry();
//! let mut s = RegistryBoxStruct::new(registry.clone());
//!
//! assert_eq!(s.init_new_field(2u64), 0);
//! assert_eq!(s.init_new_field("bar"), 1);
//! assert_eq!(s.safe_get_ref::<u64>(0).unwrap(), &2);
//! ```
//!
//! A common pattern is to have a global registry as a static.  This does not impact performance:
//! ```
//! use once_cell::sync::Lazy;
//! use std::sync::Arc;
//! use leanbox::{TypeRegistry, RegistryBoxStruct};
//! static REGISTRY2: Lazy<Arc<TypeRegistry<(), 3>>> = Lazy::new(|| leanbox::default_type_registry());
//! let mut s = RegistryBoxStruct::new(REGISTRY2.clone());
//! ```
//!
//! ## Dynamic Dispatch
//!
//! LeanBox supports a form of dynamic dispatch using dispatch functions - functions that can return a type O given
//! the input type ID and erased box.  The `typed_dispatcher!` macro lets one easily generate such functions for
//! a static list of types:
//! ```
//!     use leanbox::{LeanBox, typed_dispatcher};
//!     let box1: LeanBox = LeanBox::new(245u64);
//!     let box2: LeanBox = LeanBox::new(0i64);
//!     let is_zero = typed_dispatcher!(|n| *n == 0, u64, i64);
//!     assert_eq!(box1.dispatch(is_zero), false);
//!     assert_eq!(box2.dispatch(is_zero), true);
//! ```
//!
//! `typed_dispatcher!` generates very fast match-style dispatchers, similar to the approach taken by `enum_dispatch`
//! crate.
//! For now, however, types that are not known by the macro will panic.  In the future, it might be possible to fall
//! back on [TypeRegistry] custom metadata.  It is also possible to define your own dispatcher function.
//!
//!   Since this is a macro, it is MUCH more flexible than Rust `dyn` dynamic dispatch, where trait methods
//!   need to be "object safe".  For example, function signatures using generics like
//!   `fn serialize<S>(&self, serializer: S)` cannot be used with dyn, but can here.
//!
//! It is also possible to put const fn's in custom metadata, and use those to do a kind of dynamic dispatch.
//! This is slower than `typed_dispatcher!`, but has the advantage that every type in a given LeanBox or BoxStruct
//! using the same C custom metadata would support the same metadata, and thus would never panic.  However, you are
//! subject to the restrictions of using `fn` - such as no generics.
//!
//! ## Development notes
//!
//! Run `cargo readme > README.md` to regenerate the README and keep it in sync with this lib doc.
//!
//! ## Contributors
//!
//! Thanks to everyone who contributed to leanbox during its development:
//!
//! - Evan Chan ([@velvia](https://github.com/velvia))
//! - Qichu Gong ([@pupucat](https://github.com/pupucat))
//! - Yunan Zhao ([@yzhaoconviva](https://github.com/yzhaoconviva))
//! - Gaoxiang Zhang ([@zanoes](https://github.com/zanoes))
//! - Zaid Humayun ([@redixhumayun](https://github.com/redixhumayun))
//! - Chenqi Liu ([@CLiu5966](https://github.com/CLiu5966))
//! - Debasish Ghosh
//! - Sherif Ebady
//!
pub mod boxstruct;
pub mod short_typeid;
pub mod type_registry;
pub use boxstruct::{BoxStructOps, RegistryBoxStruct};
pub use type_registry::TypeRegistry;

use std::{
    any::type_name,
    fmt::{Debug, Formatter},
    marker::PhantomData,
    mem,
    sync::Arc,
};

pub use short_typeid::ShortTypeId;

/// Default for N, number of u64s inline space for a single field or [ErasedBox].
/// Three is a good number - allows you to inline string types natively.
pub const DEFAULT_N: usize = 3;

/// Returns true if `T` fits in `N * 8` bytes AND its alignment is at most `align_of::<u64>()` (8 bytes).
/// Types that exceed either bound are heap-allocated via `PtrBox`.
#[inline]
pub(crate) const fn is_inlinable<T, const N: usize>() -> bool {
    std::mem::size_of::<T>() <= N * 8 && std::mem::align_of::<T>() <= std::mem::align_of::<u64>()
}

/// Creates a default type registry with no custom metadata and DEFAULT_N
pub fn default_type_registry() -> Arc<TypeRegistry<(), 3>> {
    Arc::new(TypeRegistry::<(), DEFAULT_N>::new())
}

// This is created purely to try to get something concrete to disassemble; otherwise difficult for asm to generate anything concrete
// Uncomment and view disassembly using `cargo asm -p leanbox`
// use flexstr::LocalStr;
// pub fn leanbox_localstr_len(leanbox: &LeanBox) -> usize {
//     leanbox.downcast_ref::<LocalStr>().unwrap().len()
// }

/// Metadata specific to a particular type stored within a [LeanBox], to enable [Drop] [Clone] etc. as well as
/// possible customer-specified metadata struct C.
#[derive(Debug, Clone)]
pub struct TypeMetadata<C, const N: usize> {
    /// Type name, for easier debugging
    type_name: &'static str,
    drop_fn: fn(&mut ErasedBox<N>),
    clone_fn: fn(&ErasedBox<N>) -> ErasedBox<N>,
    debug_fn: fn(&ErasedBox<N>, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error>,
    custom_meta: C,
}

impl<C, const N: usize> TypeMetadata<C, N> {
    // Create a base [TypeMetadata] from the base type
    #[inline]
    pub fn init_from_type<T: 'static + Clone + Debug>(custom: C) -> Self {
        Self {
            type_name: type_name::<T>(),
            drop_fn: |erased_box| {
                // Safe because this will only be called from a struct that initializes and is consistent in type T
                unsafe { erased_box.drop_typed::<T>() }
            },
            clone_fn: |erased_box| {
                // Safe assuming this is used only inside a safe API like LeanBox, so the clone is consistent
                // with the LeanBox (or LeanBoxStruct field) initialization type.
                let value_ref = unsafe { erased_box.downcast_ref::<T>() };
                ErasedBox::new(value_ref.clone())
            },
            debug_fn: |erased_box, f| {
                // Safe as this is only used within LeanBox/BoxStruct implementations
                let value_ref = unsafe { erased_box.downcast_ref::<T>() };
                value_ref.fmt(f)
            },
            custom_meta: custom,
        }
    }
}

impl<C: PartialEq, const N: usize> PartialEq for TypeMetadata<C, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.type_name == other.type_name && self.custom_meta == other.custom_meta
    }
}

pub type LeanBox<const N: usize = DEFAULT_N> = LeanBoxWithMeta<(), N>;

/// LeanBox - a faster, inlinable, erased `Box<dyn Any>` that supports Clone/Debug
/// - No extra allocation when the size of type is below a configurable inlined size
/// - Very fast type checking - no need for dynamic dispatch
/// - Does not use extra space to store inline flag
/// - Fixed type at creation time, cannot change the type later
///
/// The const param N is the number of 64-bit words to use for the inner boxed data.
/// Right now the type uses addtional 16 bytes beyond N*8, so total space = 8*N + 16.
/// N=3 is long enough to hold most String types inline without boxing, including most
/// alternative string types.
///
/// This is a variant that stores some type metadata inline for convenience and speed.
///
pub struct LeanBoxWithMeta<C, const N: usize = DEFAULT_N> {
    inner: ErasedBox<N>,
    type_meta: TypeMetadata<C, N>,
    type_id: ShortTypeId,
}

impl<const N: usize> LeanBoxWithMeta<(), N> {
    #[inline]
    pub fn new<T: 'static + Clone + Debug>(value: T) -> Self {
        let meta = TypeMetadata::init_from_type::<T>(());
        let type_id = ShortTypeId::of_for_n::<T, N>();
        Self {
            inner: ErasedBox::new(value),
            type_meta: meta,
            type_id,
        }
    }
}

impl<const N: usize, C> LeanBoxWithMeta<C, N> {
    /// Initializes a new LeanBox to the owned value for type T.  The value will be transferred over, just like with `Box::new()`.
    /// If the size of T fits within N*8 bytes and its alignment is at most 8 bytes, then the value is inlined and no further heap allocation is needed.
    #[inline]
    pub fn new_with_meta<T: 'static + Clone + Debug>(value: T, custom: C) -> Self {
        let meta = TypeMetadata::init_from_type::<T>(custom);
        let type_id = ShortTypeId::of_for_n::<T, N>();
        Self {
            inner: ErasedBox::new(value),
            type_meta: meta,
            type_id,
        }
    }

    /// Similar to new_with_meta but uses the default value for meta
    pub fn with_default_meta<T: 'static + Clone + Debug>(value: T) -> Self
    where
        C: Default,
    {
        Self::new_with_meta(value, C::default())
    }

    #[inline]
    pub fn type_id(&self) -> ShortTypeId {
        self.type_id
    }

    /// Convenience function - returns true if type ID in this box matches the type passed in
    #[inline]
    pub fn is<T: 'static>(&self) -> bool {
        self.type_id == ShortTypeId::of_for_n::<T, N>()
    }

    #[inline]
    pub fn custom_meta(&self) -> &C {
        &self.type_meta.custom_meta
    }

    /// Gets an immutable reference to the value, or None if the type does not match.
    /// This is the same API as for `Box<dyn Any>` but with no dynamic dispatch, and uses a very efficient
    /// [ErasedBox] under the hood.
    /// Note that Rust optimizes size of `Option<&T>` to a single pointer (8 bytes on most platforms) as
    /// null pointers are not possible so Option uses null to store None.
    #[inline]
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        if ShortTypeId::of_for_n::<T, N>() == self.type_id {
            // OK: We did the type check to be sure the type is valid
            Some(unsafe { self.inner.downcast_ref() })
        } else {
            None
        }
    }

    /// Convenience function that returns true if the [LeanBox] contains a [None] value of the specified type.
    #[inline]
    pub fn has_none<T: 'static + Debug>(&self) -> bool {
        match self.downcast_ref::<Option<T>>() {
            Some(opt) => opt.is_none(),
            None => false,
        }
    }

    /// Gets a mutable reference to the value, or None if the type does not match
    #[inline]
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        if ShortTypeId::of_for_n::<T, N>() == self.type_id {
            // OK: We did the type check to be sure the type is valid
            Some(unsafe { self.inner.downcast_mut() })
        } else {
            None
        }
    }

    /// Carries out a kind of dynamic dispatch on this box's values - using a function which can
    /// carry out type specific functionality based on the type ID.  For example, if the different values
    /// in this box should all implement some method or some trait (they don't all have to implement the same trait!)
    /// This is the variation for immutable functions.
    ///
    /// The function needs to return the same result for any ID.
    ///
    /// The easiest way to make this work is with the [`typed_dispatcher!`] macro, which can call a method or do
    /// something with each underlying type when given a specific list of types, and generates the function input.
    /// Using this macro results in an extremely fast match-based dispatch, similar to enum_dispatch.
    ///
    /// Example:
    /// ```
    ///     use leanbox::{LeanBox, typed_dispatcher};
    ///     let box1: LeanBox = LeanBox::new(245u64);
    ///     let box2: LeanBox = LeanBox::new(0i64);
    ///     let is_zero = typed_dispatcher!(|n| *n == 0, u64, i64);
    ///     assert_eq!(box1.dispatch(is_zero), false);
    ///     assert_eq!(box2.dispatch(is_zero), true);
    /// ```
    #[inline]
    pub fn dispatch<F, O>(&self, f: F) -> O
    where
        F: Fn(ShortTypeId, &ErasedBox<N>) -> O,
    {
        (f)(self.type_id, &self.inner)
    }

    /// Carries out a kind of dynamic dispatch on this box's values - using a function which can
    /// carry out type specific functionality based on the type ID.  For example, if the different values
    /// in this box should all implement some method or some trait (they don't all have to implement the same trait!)
    /// This is the variation for mutable functions such as hash functions which mutate state
    ///
    /// The easiest way to make this work is with the [`typed_dispatcher!`] macro, which can call a method or do
    /// something with each underlying type when given a specific list of types, and generates the function input.
    #[inline]
    pub fn dispatch_mut<F, O>(&self, f: &mut F) -> O
    where
        F: FnMut(ShortTypeId, &ErasedBox<N>) -> O,
    {
        (f)(self.type_id, &self.inner)
    }

    /// Dynamic dispatch for this LeanBox and another LeanBox.  This lets you run a dispatcher function which
    /// takes two boxes types and values and does something with it.  The easiest way by far is to use the
    /// [`typed_zip_dispatcher!`] macro to generate the function.
    #[inline]
    pub fn zip_dispatch<F, O>(&self, other: &Self, f: F) -> O
    where
        F: Fn(ShortTypeId, &ErasedBox<N>, ShortTypeId, &ErasedBox<N>) -> O,
    {
        (f)(self.type_id, &self.inner, other.type_id, &other.inner)
    }
}

impl<const N: usize, C> Drop for LeanBoxWithMeta<C, N> {
    #[inline]
    fn drop(&mut self) {
        (self.type_meta.drop_fn)(&mut self.inner)
    }
}

impl<const N: usize, C: Clone> Clone for LeanBoxWithMeta<C, N> {
    #[inline]
    fn clone(&self) -> Self {
        let new_inner_box = (self.type_meta.clone_fn)(&self.inner);
        Self {
            inner: new_inner_box,
            type_meta: self.type_meta.clone(),
            type_id: self.type_id,
        }
    }
}

impl<const N: usize, C> std::fmt::Debug for LeanBoxWithMeta<C, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Unsafe: this is safe as we are copying from the same inner type and we know the debug fn is tied to that type
        write!(
            f,
            "LeanBox<{}, {}>({:?})",
            N,
            self.type_meta.type_name,
            DebuggableErasedBox(
                unsafe { ErasedBox::copy_from(&self.inner) },
                self.type_meta.debug_fn
            )
        )
    }
}

/// Macro to implement dispatcher functions for the `dispatch` and `dispatch_mut` methods of [LeanBox] and
/// the similar methods for [RegistryBoxStruct].  These functions use match underneath, so they carry out a really fast
/// form of dynamic dispatch without virtual table lookups, and in most cases code can be heavily inlined.
/// It is similar to what is done by the enum_dispatch crate, though this is calling one method at a time.
/// - You have to specify all the types manually.
/// - The function must output the same type for all given input types
/// - Since this is a macro, it is MUCH more flexible than Rust `dyn` dynamic dispatch, where trait methods
///   need to be "object safe".  For example, function signatures using generics like
///   `fn serialize<S>(&self, serializer: S)` cannot be used with dyn, but can here.
///
/// For now, type IDs that don't match one of the listed types causes a panic.
///
/// Example:
/// ```
///     use leanbox::{LeanBox, typed_dispatcher};
///     let box1: LeanBox = LeanBox::new(245u64);
///     let is_zero = typed_dispatcher!(|n| *n == 0, u64, i64);
///     assert_eq!(box1.dispatch(is_zero), false);
/// ```
#[macro_export]
macro_rules! typed_dispatcher {
    (|$r:ident| $dispatch_code:expr, $($typ:ty),+) => {{
        use $crate::{ShortTypeId, ErasedBox};
        |id: ShortTypeId, erased: &ErasedBox<_>| {
            match id {
                $(_ if id == ShortTypeId::of_erased::<$typ, _>(erased) => {
                    // This is safe as we have verified the type ID matches
                    let $r = unsafe { erased.downcast_ref::<$typ>() };
                    $dispatch_code
                } )+
                _ => panic!("Unsupported type ID"),
            }
        }
    }};
}

/// Macro to implement dispatcher functions for `zip_dispatch` method of [RegistryBoxStruct]. It uses match for really
/// fast, inlineable static dispatch, but types must be known. This also makes the simplifying assumption that the type
/// ID of struct 1 is the same as the type ID of struct 2 - or rather only executes the underlying method
/// `func(v1: &T, v2: &T) -> O`, where T is the type of the type IDs which must match. If the type IDs do not match,
/// then it executes the else_func in the second argument.
///
/// Syntax: `typed_zip_dispatcher!(|v1, v2| func(v1, v2), else_func, Type1, Type2, ...)`
#[macro_export]
macro_rules! typed_zip_dispatcher {
    (|$v1:ident, $v2:ident| $func:expr, $else_func:expr, $($typ:ty),+) => {{
        use $crate::{ShortTypeId, ErasedBox};
        |id1: ShortTypeId, erased1: &ErasedBox<_>, id2: ShortTypeId, erased2: &ErasedBox<_>| {
            match id1 {
                $(_ if id1 == ShortTypeId::of_erased::<$typ, _>(erased1) && id2 == id1 => {
                    // This is safe as we have verified the type ID matches
                    let $v1 = unsafe { erased1.downcast_ref::<$typ>() };
                    let $v2 = unsafe { erased2.downcast_ref::<$typ>() };
                    $func
                } )+
                _ => $else_func,
            }
        }
    }};
}

/// This is a core abstraction but is not meant to be a user-facing type.  It provides a "type-erased" Box, which can be
/// inlinable to save on allocations and for speed.  Using type programming and the `IsBoxInlinable` trait, we
/// statically determine, for each T, whether the Box, when it is initialized with a type T, should be an `InlineBox` or
/// a `PtrBox`. This allows for extremely fast access to the type with no branches, pretty much as fast as a direct &T.
///
/// This type is NOT safe to use by itself.  The reason is that it does not keep track of T or do any type checking;
/// that is left to a container type like [LeanBox].  Thus, this type is at the core and when surrounded with proper
/// type checking then it can work safely and effectively.
#[derive(Debug)]
pub struct ErasedBox<const N: usize = DEFAULT_N> {
    bytes: [u64; N],
}

// NOTE: this is implemented only so we can do `mem::take()` on an ErasedBox, for transferring box contents
impl<const N: usize> Default for ErasedBox<N> {
    fn default() -> Self {
        Self { bytes: [0; N] }
    }
}

impl<const N: usize> ErasedBox<N> {
    // Safe because we explicitly check size and alignment of T... access by a different T is what makes it unsafe
    fn new<T: 'static>(value: T) -> Self {
        let mut me = Self { bytes: [0; N] };
        if is_inlinable::<T, N>() {
            unsafe {
                init_inline_byte_buffer(&mut me.bytes, value);
            }
        } else {
            #[cfg(target_pointer_width = "64")]
            unsafe {
                init_ptr_box_buffer(&mut me.bytes[0], value);
            }
        }
        me
    }

    #[inline]
    pub fn first_u64(self) -> u64 {
        self.bytes[0]
    }

    /// Copies raw bytes from another ErasedBox.  This should only be used when we can be sure that
    /// the type contained is Copy and stored inline... otherwise we are aliasing heap memory and violating fundamental ownership
    /// principles.
    #[inline]
    unsafe fn copy_from(other: &ErasedBox<N>) -> Self {
        Self { bytes: other.bytes }
    }

    /// Casts box to a particular type and gets a reference.  Is unsafe because this box by itself has no way
    /// to verify that T is the legit type of its contents.  This is why this box is not user facing.
    ///
    /// # Safety
    /// This API is NOT safe to use by itself.  The reason is that it does not keep track of T or do any type checking;
    /// Another mechanism is needed to verify that T is correct and matches the underlying content.  This is what
    /// the main the main types [LeanBox] and [RegistryBoxStruct] etc are for.
    #[inline]
    pub unsafe fn downcast_ref<T: 'static>(&self) -> &T {
        // Unfortunately below does not work, "error: generic parameters may not be used in const operations"
        // let cast_self: &get_box_type_for_T!(T, N) = mem::transmute(self);
        // cast_self.downcast_ref()

        // For now this if condition should become const for each T and thus should get compiled away
        if is_inlinable::<T, N>() {
            let cast_self: &InlineBox<T, N> = mem::transmute(self);
            cast_self.downcast_ref()
        } else {
            let cast_self: &PtrBox<T, N> = mem::transmute(self);
            cast_self.downcast_ref()
        }
    }

    /// Casts box to a particular type and returns a mutable reference.
    ///
    /// # Safety
    /// This API is NOT safe to use by itself.  The reason is that it does not keep track of T or do any type checking;
    /// Another mechanism is needed to verify that T is correct and matches the underlying content.  This is what
    /// the main the main types [LeanBox] and [RegistryBoxStruct] etc are for.
    #[inline]
    pub unsafe fn downcast_mut<T: 'static>(&mut self) -> &mut T {
        // For now this if condition should become const for each T and thus should get compiled away
        if is_inlinable::<T, N>() {
            let cast_self: &mut InlineBox<T, N> = mem::transmute(self);
            cast_self.downcast_mut()
        } else {
            let cast_self: &mut PtrBox<T, N> = mem::transmute(self);
            cast_self.downcast_mut()
        }
    }

    #[inline]
    unsafe fn drop_typed<T: 'static>(&mut self) {
        // For now this if condition should become const for each T and thus should get compiled away
        if is_inlinable::<T, N>() {
            let cast_self: &mut InlineBox<T, N> = mem::transmute(self);
            cast_self.drop_inner();
        } else {
            let cast_self: &mut PtrBox<T, N> = mem::transmute(self);
            cast_self.drop_inner();
        }
    }
}

/// Convenience struct for implementing Debug for ErasedBox, LeanBox and related types
pub struct DebuggableErasedBox<const N: usize>(
    ErasedBox<N>,
    fn(&ErasedBox<N>, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error>,
);

impl<const N: usize> std::fmt::Debug for DebuggableErasedBox<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        (self.1)(&self.0, f)
    }
}

pub trait DowncastOps<T: 'static> {
    fn downcast_ref(&self) -> &T;
    fn downcast_mut(&mut self) -> &mut T;
}

/// A Box that stores its type inline in its bytes
/// Note that T stored as Phantom is more to make sure we know what T is at creation time and it is consistent with
/// typed access for safety.
/// This type should never be used directly; it is only safe to use it through [LeanBox] / [ErasedLeanBox] etc.
/// However, since it is created with a certain type, its accesses are safe so long as the same type is used for access.
struct InlineBox<T: 'static, const N: usize = 4> {
    bytes: [u64; N],
    _phantom: PhantomData<T>,
}

/// Initializes buffer to the bytes in data.  Must know what you are doing.  Only safe if you guarantee T size is less than the buffer,
/// and that moving the data makes sense ie within the confines of a LeanBox which is going to manage any heap memory and drop things
/// safely.  This is why this function is marked unsafe.
#[inline]
unsafe fn init_inline_byte_buffer<T: 'static>(buffer: &mut [u64], data: T) {
    let my_bytes = (&mut buffer[0]) as *mut u64 as *mut u8;
    let source = (&data) as *const T as *const u8;

    // The use of this is contingent on data len being less than N*(sizeof u64), which should be guaranteed through ErasedBox.
    std::ptr::copy_nonoverlapping(source, my_bytes, mem::size_of::<T>());

    // IMPORTANT!  mem::forget() prevents data from being dropped at the end of this function, because this function
    // consumes data.  If this is not done then non-Copy things that allocate, such as String, will drop and deallocate
    // their data at the end.  We don't want that, because we are holding the object.
    mem::forget(data);
}

impl<T: 'static, const N: usize> InlineBox<T, N> {
    #[allow(dead_code)]
    #[inline]
    pub fn new(data: T) -> Self {
        // NOTE: we cannot just assign using a mutable ref, because that causes the previous "value" to be dropped, and
        // the bytes before might not be valid, like when we initially assign something....
        // eg: bytes is [0, 0, 0, 0, ... ], and the transmute causes those zero bytes to be interpreted as T, but obviously
        //     that is invalid.
        let mut me = Self {
            bytes: [0u64; N],
            _phantom: PhantomData,
        };
        unsafe {
            init_inline_byte_buffer(&mut me.bytes[..], data);
        }
        me
    }

    /// Note: originally we implemented Drop for this type, but unfortunately the Drop API takes ownership and is not friendly for
    /// implementing custom Drop functionality for enclosing types.  So instead we are implementing this drop_inner method, which
    /// drops the inner type and causes the value to be unusable afterwards.  Use carefully!
    #[inline]
    pub fn drop_inner(&mut self) {
        // safe because we're just dropping it.  Also this would only be used if type fits in inline.
        let value = unsafe { std::ptr::read_unaligned(self.bytes.as_ptr() as *const T) };
        drop(value);
    }
}

impl<T: 'static, const N: usize> DowncastOps<T> for InlineBox<T, N> {
    #[inline]
    fn downcast_ref(&self) -> &T {
        // Safe because InlineBox has been created with a specific T and is only used when size of T is < N*8
        unsafe { mem::transmute(&self.bytes) }
    }

    #[inline]
    fn downcast_mut(&mut self) -> &mut T {
        // Safe because InlineBox has been created with a specific T and is only used when size of T is < N*8
        unsafe { mem::transmute(&mut self.bytes) }
    }
}

/// A Box with N u64's that actually just stores a pointer to the heap
/// This type should never be used directly; it is only safe to use it through [LeanBox] / [ErasedLeanBox] etc.
/// However, since it is created with a certain type, its accesses are safe so long as the same type is used for access.
struct PtrBox<T: 'static, const N: usize = 4> {
    bytes: [u64; N],
    _phantom: PhantomData<T>,
}

// Just like init_inline_byte_buffer, this fn also very unsafe ... it needs all the protections built into the various structs
// using it like PtrBox, ErasedBox and LeanBox.  Actually it needs every layer for safety.
#[inline]
unsafe fn init_ptr_box_buffer<T: 'static>(ptr_buf: &mut u64, value: T) {
    let boxed = Box::new(value);
    let ptr: *mut T = Box::into_raw(boxed);
    *ptr_buf = ptr as u64;
}

impl<T: 'static, const N: usize> PtrBox<T, N> {
    // Pointers should never be initialized to null
    #[allow(dead_code)]
    #[inline]
    pub fn new(value: T) -> Self {
        assert!(!is_inlinable::<T, N>());
        let mut bytes = [0u64; N];
        #[cfg(target_pointer_width = "64")]
        unsafe {
            init_ptr_box_buffer(&mut bytes[0], value);
        }
        Self {
            bytes,
            _phantom: PhantomData,
        }
    }

    /// Note: originally we implemented Drop for this type, but unfortunately the Drop API takes ownership and is not friendly for
    /// implementing custom Drop functionality for enclosing types.  So instead we are implementing this drop_inner method, which
    /// drops the inner type and causes the value to be unusable afterwards.  Use carefully!
    #[inline]
    pub fn drop_inner(&mut self) {
        let _ = unsafe { Box::from_raw(self.bytes[0] as *mut T) };
    }
}

impl<T: 'static, const N: usize> DowncastOps<T> for PtrBox<T, N> {
    #[inline]
    fn downcast_ref(&self) -> &T {
        // Safe because PtrBox has been created with a specific T and is only used when !is_inlinable::<T, N>()
        #[cfg(target_pointer_width = "64")]
        let t_ptr = self.bytes[0] as *const T;
        unsafe { &*t_ptr }
    }

    #[inline]
    fn downcast_mut(&mut self) -> &mut T {
        // Safe because PtrBox has been created with a specific T and is only used when !is_inlinable::<T, N>()
        #[cfg(target_pointer_width = "64")]
        let t_ptr = self.bytes[0] as *mut T;
        unsafe { &mut *t_ptr }
    }
}

/// This is a trait that is used for type-level programming - to determine whether to use an InlineBox or PtrBox depending
/// statically on the type of T.
#[allow(dead_code)]
trait IsBoxInlinable<const INLINABLE: bool, T: 'static, const N: usize> {
    type BoxType: DowncastOps<T>;
}

impl<T: 'static, const N: usize> IsBoxInlinable<true, T, N> for () {
    type BoxType = InlineBox<T, N>;
}

impl<T: 'static, const N: usize> IsBoxInlinable<false, T, N> for () {
    type BoxType = PtrBox<T, N>;
}

/// Magic macro that "computes" a type based on the size and alignment of T compared to N.
/// If T is less than or equal to N * 8 and aligned to at most 8 bytes, then it is inlinable.
/// We use the trait `IsBoxInlinable` to figure out the type we really need.
/// Unfortunately, unless you are on nightly T and N parameters cannot be generic right now.  Could try some
/// feature flags: #![feature(const_generics)]
/// #![feature(const_evaluatable_checked)]
#[macro_export]
macro_rules! get_box_type_for_T {
    ($typ:ty, $n:expr) => {
        <() as IsBoxInlinable<
            {
                std::mem::size_of::<$typ>() <= $n * 8
                    && std::mem::align_of::<$typ>() <= std::mem::align_of::<u64>()
            },
            $typ,
            $n,
        >>::BoxType
    };
}

#[cfg(test)]
mod tests {
    use assert2::{check, let_assert};
    use std::{collections::hash_map::DefaultHasher, hash::Hash, rc::Rc};

    use super::*;

    // Primitive, ie non Heap inline storage, plus over-aligned i128 heap fallback
    #[test]
    fn test_leanbox_inline_primitive() {
        let mut small: LeanBox = LeanBox::new(-11i64);
        let_assert!(Some(r64) = small.downcast_ref::<i64>());
        check!(r64.abs() == 11i64);
        // Verify inline: address of inner i64 lies within the LeanBox struct on the stack
        let box_start = &small as *const LeanBox as usize;
        let val_addr = r64 as *const i64 as usize;
        check!(val_addr >= box_start && val_addr < box_start + std::mem::size_of::<LeanBox>());
        *small.downcast_mut::<i64>().unwrap() = 23;
        check!(small.downcast_ref::<i64>() == Some(&23));

        // String fits in N=3 (24 bytes, align 8) and is stored inline
        let str_box: LeanBox = LeanBox::new("hello leanbox".to_string());
        let_assert!(Some(s_ref) = str_box.downcast_ref::<String>());
        let s_box_start = &str_box as *const LeanBox as usize;
        let s_addr = s_ref as *const String as usize;
        check!(s_addr >= s_box_start && s_addr < s_box_start + std::mem::size_of::<LeanBox>());

        // i128 has align 16 > 8 on modern 64-bit targets, so it falls back to PtrBox with 16-byte alignment
        let mut maybe: LeanBox = LeanBox::new(-11i128);

        let_assert!(Some(my_ref) = maybe.downcast_ref::<i128>());
        check!((my_ref as *const i128 as usize) % std::mem::align_of::<i128>() == 0);
        check!(my_ref.abs() == 11i128);

        let_assert!(Some(mut_ref) = maybe.downcast_mut::<i128>());
        *mut_ref = 23;

        // Try to access as u64, shouldn't work
        check!(maybe.downcast_ref::<u64>() == None);
    }

    // Inline storage of data with heap component.  This tests that drop and ownership rules are followed.
    #[test]
    fn test_leanbox_inline_heap() {
        // Create an RC object so we can check the reference count and dropping logic
        let rc_str = Rc::new("some_not_long_string");
        check!(Rc::strong_count(&rc_str) == 1);

        // After cloning the Rc count should now be 2
        let mut maybe: LeanBox = LeanBox::new(rc_str.clone());
        check!(Rc::strong_count(&rc_str) == 2);

        // Now, try mutating and replacing with a different Rc<&str>.  The strong count should go down for original one,
        // which indicates it was dropped properly
        let rc_str2 = Rc::new("second string");
        check!(Rc::strong_count(&rc_str2) == 1);

        let_assert!(Some(mut_ref) = maybe.downcast_mut::<Rc<&str>>());
        *mut_ref = rc_str2.clone();
        check!(Rc::strong_count(&rc_str2) == 2);
        check!(Rc::strong_count(&rc_str) == 1);

        // Now try calling Drop on LeanBox.  This should cause new Rc to get dropped and count to go down.
        drop(maybe);
        check!(Rc::strong_count(&rc_str2) == 1);
    }

    // Cloning a LeanBox should properly clone inside value... check here with an Rc
    #[test]
    fn test_leanbox_clone() {
        // Create an RC object so we can check the reference count and dropping logic
        let rc_str = Rc::new("some_not_long_string");
        check!(Rc::strong_count(&rc_str) == 1);

        // After cloning the Rc count should now be 2
        let maybe = LeanBox::<4>::new(rc_str.clone());
        check!(Rc::strong_count(&rc_str) == 2);
        dbg!(&maybe);

        // Now clone the LeanBox itself.  We should see strong count be 3
        let _maybe2 = maybe.clone();
        check!(Rc::strong_count(&rc_str) == 3);

        // Now try calling Drop on LeanBox.  This should cause new Rc to get dropped and count to go down.
        drop(maybe);
        check!(Rc::strong_count(&rc_str) == 2);

        let n: Option<i64> = None;
        let l: LeanBox = LeanBox::new(n);
        dbg!(l.downcast_ref::<Option<i64>>());
    }

    // Storage of data on the heap.  This tests drop and ownership etc for larger data, or at least data with larger
    // size (eg Vec doesn't count, becuase the Vec struct itself takes 24 bytes which fits in the default INLINE_SIZE)
    #[test]
    fn test_leanbox_boxptr() {
        let large_array = [0u64; 8];
        let mut maybe: LeanBox = LeanBox::new(large_array);

        let_assert!(Some(r) = maybe.downcast_ref::<[u64; 8]>());
        check!(r == &[0u64; 8]);

        let_assert!(Some(mut_ref) = maybe.downcast_mut::<[u64; 8]>());
        mut_ref[1] = 55;

        let_assert!(Some(r) = maybe.downcast_ref::<[u64; 8]>());
        check!(r[1] == 55);
        check!(r[0] == 0);
        check!(&r[2..8] == &[0u64; 6][..]);
    }

    struct MyCustomMeta {
        funny_value: u64,
    }

    #[test]
    fn test_leanbox_inline_with_custom_meta() {
        let custom = MyCustomMeta { funny_value: 5 };
        let maybe = LeanBoxWithMeta::<_, 3>::new_with_meta(-11i128, custom);

        let_assert!(Some(my_ref) = maybe.downcast_ref::<i128>());
        check!(my_ref.abs() == 11i128);

        check!(maybe.custom_meta().funny_value == 5);

        // There should be a drop here which is fine
    }

    #[test]
    fn test_leanbox_dispatch() {
        // Have two boxes with different types.  Dispatch fn should work for both of them, without us knowing
        // about the types - eg we want to hash both boxes contents.
        let box1: LeanBox = LeanBox::new(-11i128);

        let_assert!(Some(my_ref) = box1.downcast_ref::<i128>());
        check!(my_ref.abs() == 11i128);

        let box2: LeanBox = LeanBox::new("FooBar".to_string());

        // My hasher func
        let mut hasher = DefaultHasher::new();
        let mut func = typed_dispatcher!(|r| r.hash(&mut hasher), i128, String);

        // Now hash both
        box1.dispatch_mut(&mut func);
        box2.dispatch_mut(&mut func);
    }
}
