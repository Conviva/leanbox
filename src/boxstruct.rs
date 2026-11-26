//! A series of "dynamic struct" types that use ErasedBox/LeanBox under the hood
//! to implement a "dynamic struct" where each element could be a different type defined at runtime, and
//! there is type checking on each access to each "field".
//!

use core::fmt;
use std::{fmt::Formatter, mem, sync::Arc};

use shared_vector::AtomicSharedVector;

use crate::{
    field_fns_for, short_typeid::ShortTypeId, type_registry::TypeRegistry, DebuggableErasedBox,
    ErasedBox, ErasedRef, FieldFns, LeanBoxWithMeta, TypeMetadata, DEFAULT_N,
};

#[derive(Debug, Clone, PartialEq)]
pub enum BoxStructErr {
    InvalidIndex(usize),
    UnregisteredTypeId(ShortTypeId),
    /// (Expected TypeID, actual TypeID)
    TypeMismatch(ShortTypeId, ShortTypeId),
}

/// A "Dynamic Struct" where each element stores a 64-bit type ID adjacently for very fast type checking,
/// storing additional type metadata in a registry.
/// The tradeoffs are:
/// - Fast type-checked field access (eg `safe_get_ref()` and friends)
/// - Uses extra 8 bytes per field for type ID, but type metadata is stored globally once per type
/// - Slower metadata access (eg Clone, Drop, and extra custom metadata)
///
/// To use this struct, we need to create a global registry for the particular N and custom metadata type, then
/// pass it along to each instance of RegistryBoxStruct.
///
/// ```
/// use leanbox::{RegistryBoxStruct, BoxStructOps};
/// let registry = leanbox::default_type_registry();
/// let mut s = RegistryBoxStruct::new(registry.clone());
///
/// assert_eq!(s.init_new_field(2u64), 0);
/// assert_eq!(s.init_new_field("bar"), 1);
/// assert_eq!(s.safe_get_ref::<u64>(0).unwrap(), &2);
/// ```
pub struct RegistryBoxStruct<const N: usize = DEFAULT_N> {
    items: Vec<(ErasedBox<N>, ShortTypeId)>,
    registry: Arc<TypeRegistry<(), N>>,
}

impl<const N: usize> fmt::Debug for RegistryBoxStruct<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "RegistryBoxStruct<{}> ", N)?;
        // NOTE: the use of debug_map() allows for nice nested struct formatting, when you use pretty-print format
        //   eg "{:#?}" in the format string.
        f.debug_map()
            .entries((0..self.len()).filter_map(|i| debug_key_value_at(self, i, "")))
            .finish()
    }
}

// TODO: add custom metadata support
impl<const N: usize> RegistryBoxStruct<N> {
    /// Creates a new [RegistryBoxStruct] using the given type registry
    pub fn new(registry: Arc<TypeRegistry<(), N>>) -> Self {
        Self {
            items: Vec::new(),
            registry,
        }
    }

    /// Returns the static type name for each element, like a schema
    pub fn schema(&self) -> Vec<Option<&'static str>> {
        self.registry
            .type_names_from_ids(self.items.iter().map(|(_, type_id)| *type_id))
    }

    /// Returns the static type name at a particular slot.
    /// Panics if slot number is incorrect.
    /// Returns `"<Unknown>"` if the type ID is not in the registry.
    #[inline]
    pub fn expected_type_at(&self, slot: usize) -> &'static str {
        self.registry
            .type_name_from_id(self.items[slot].1)
            .unwrap_or("<Unknown>")
    }

    /// Returns index of new field of type T, from then on can only safely get values of type T
    #[inline]
    pub fn init_new_field<T: 'static + Clone + std::fmt::Debug>(&mut self, value: T) -> usize {
        let new_index = self.len();
        let type_id = ShortTypeId::of_for_n::<T, N>();
        self.registry.ensure_has_type::<T>(&());
        let erased = ErasedBox::new(value);
        self.items.push((erased, type_id));
        new_index
    }

    /// Returns index of new field of type T, initializing with a default value for T
    #[inline]
    pub fn new_field_with_default<T: Default + 'static + Clone + std::fmt::Debug>(
        &mut self,
    ) -> usize {
        self.init_new_field(T::default())
    }

    /// Initializes a new field from a [LeanBoxWithMeta], transferring its type and value directly to this BoxStruct.
    /// The LeanBox is consumed.  Its contents are not dropped, but transferred.
    /// Any heap usage of the value in the original LeanBox is preserved.
    /// This API allows a transfer or initialization without type specific handlers.
    #[inline]
    pub fn new_field_from_leanbox(&mut self, mut leanbox: LeanBoxWithMeta<(), N>) -> usize {
        let new_index = self.len();
        let type_id = leanbox.type_id;
        self.registry
            .ensure_has_id_and_meta(type_id, || leanbox.type_meta.clone());
        // NOTE: this is so we can move the value out of inner.  In theory we could just do a memcpy but then
        // we would need to write to an already existing area.
        let erased = mem::take(&mut leanbox.inner);
        self.items.push((erased, type_id));

        // IMPORTANT!  mem::forget() prevents leanbox from being dropped at the end of this function, because this
        // function consumes data.  If this is not done then non-Copy things that allocate, such as String, will drop
        // and deallocate their data at the end.  We don't want that, because we are transferring the value to here!
        mem::forget(leanbox);

        new_index
    }

    /// Gets two refs - one mutable, one immutable - to two items at two different indices.
    /// First index/type param is the immutable ref, second index/type param is the mutable ref.
    /// This allows something not normally possible - Rust allowing one immutable ref and one mutable ref to the same
    /// data structure, but we use split_at_mut() to let this happen since they are to different slots.
    ///
    /// Returns None if either index is out of bounds, or if the types do not match the expected types, or index1=index2
    #[inline]
    pub fn safe_get_ref_mut<S: 'static, T: 'static>(
        &mut self,
        index1: usize,
        index2: usize,
    ) -> Option<(&S, &mut T)> {
        if index1 == index2 {
            return None;
        }
        if index1 < self.len()
            && index2 < self.len()
            && self.type_id_at(index1) == ShortTypeId::of_for_n::<S, N>()
            && self.type_id_at(index2) == ShortTypeId::of_for_n::<T, N>()
        {
            // Split at mut for items to get around borrow checker.  Independent mutation is OK.
            // Safe because we are checking the type
            if index1 < index2 {
                let (s, t) = self.items.split_at_mut(index2);
                Some((unsafe { s[index1].0.downcast_ref::<S>() }, unsafe {
                    t[0].0.downcast_mut::<T>()
                }))
            } else {
                let (t, s) = self.items.split_at_mut(index1);
                Some((unsafe { s[0].0.downcast_ref::<S>() }, unsafe {
                    t[index2].0.downcast_mut::<T>()
                }))
            }
        } else {
            None
        }
    }
}

impl<const N: usize> BoxStructInternals<(), N> for RegistryBoxStruct<N> {
    #[inline]
    fn erased_box_at(&self, index: usize) -> &ErasedBox<N> {
        &self.items[index].0
    }

    #[inline]
    fn erased_box_mut(&mut self, index: usize) -> &mut ErasedBox<N> {
        &mut self.items[index].0
    }

    #[inline]
    fn erased_ref_at(&self, index: usize) -> ErasedRef<'_, N> {
        let (erased_box, type_id) = &self.items[index];
        ErasedRef::new(*type_id, erased_box)
    }

    #[inline]
    fn erased_ref_iter(&self) -> impl Iterator<Item = ErasedRef<'_, N>> {
        self.items
            .iter()
            .map(|(erased, id)| ErasedRef::new(*id, erased))
    }

    #[inline]
    fn cloned_box_and_id_at(&self, index: usize) -> (ErasedBox<N>, ShortTypeId) {
        let (erased_box, type_id) = &self.items[index];
        if type_id.is_copy() {
            // Safety: this is safe as we have checked the type is Copy, based on the type ID
            (unsafe { ErasedBox::copy_from(erased_box) }, *type_id)
        } else {
            self.registry
                .with_meta(*type_id, |meta| ((meta.fns.clone_fn)(erased_box), *type_id))
        }
    }
}

impl<const N: usize> BoxStructOps<(), N> for RegistryBoxStruct<N> {
    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    fn type_id_at(&self, index: usize) -> ShortTypeId {
        self.items[index].1
    }

    #[inline]
    fn type_meta_at(&self, index: usize) -> Option<TypeMetadata<(), N>> {
        self.registry.meta_from_id(self.type_id_at(index))
    }

    #[inline]
    fn new_field_from_struct<S: BoxStructOps<(), N>>(
        &mut self,
        other: &S,
        other_slot: usize,
    ) -> usize {
        let new_index = self.items.len();

        self.items.push(other.cloned_box_and_id_at(other_slot));
        new_index
    }

    #[inline]
    fn replace_from_struct<S: BoxStructOps<(), N>>(
        &mut self,
        my_index: usize,
        other: &S,
        other_slot: usize,
    ) -> Result<(), BoxStructErr> {
        if my_index >= self.len() {
            Err(BoxStructErr::InvalidIndex(my_index))
        } else {
            let (cloned_box, typeid) = other.cloned_box_and_id_at(other_slot);
            let (_, expected_typeid) = self.items[my_index];

            // We check whether the item from the other box is the expected type.
            if typeid != expected_typeid {
                return Err(BoxStructErr::TypeMismatch(expected_typeid, typeid));
            }

            // At this point, type ID is same as what we already have, so meta should be in TypeRegistry
            if typeid.is_drop_clone() {
                self.registry.with_meta(typeid, |meta| {
                    (meta.fns.drop_fn)(&mut self.items[my_index].0);
                });
            }
            self.items[my_index] = (cloned_box, typeid);

            Ok(())
        }
    }
}

/// Crate-private low-level `ErasedBox` operations backing [`BoxStructOps`].
pub(crate) trait BoxStructInternals<C: Clone, const N: usize> {
    fn erased_box_at(&self, index: usize) -> &ErasedBox<N>;

    fn erased_box_mut(&mut self, index: usize) -> &mut ErasedBox<N>;

    fn erased_ref_at(&self, index: usize) -> ErasedRef<'_, N>;

    fn erased_ref_iter(&self) -> impl Iterator<Item = ErasedRef<'_, N>>;

    /// Returns a clone of the Erased Box at index.  Intended for transfer to another BoxStruct or LeanBox itself.
    fn cloned_box_and_id_at(&self, index: usize) -> (ErasedBox<N>, ShortTypeId);
}

/// Common operations for every type of BoxStruct - get, set, dispatch.
/// Implementations have to implement the crate-private `BoxStructInternals` retrieval and iteration APIs (sealed so
/// low-level `ErasedBox` accessors stay crate-private) plus the core trait methods to get all the higher level methods.
#[allow(private_bounds)]
pub trait BoxStructOps<C: Clone, const N: usize>: BoxStructInternals<C, N> {
    /// The number of items in this BoxStruct
    fn len(&self) -> usize;

    /// Is this BoxStruct empty?
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn type_id_at(&self, index: usize) -> ShortTypeId;

    fn type_meta_at(&self, index: usize) -> Option<TypeMetadata<C, N>>;

    /// Initializes a new field from another field of any other BoxStruct that implements [BoxStructOps].
    /// Assumes they use the same registry, so we don't need to update the registry
    fn new_field_from_struct<S: BoxStructOps<C, N>>(
        &mut self,
        other: &S,
        other_slot: usize,
    ) -> usize;

    /// Replaces an existing field with a field of the same type from another BoxStruct that implements [BoxStructOps].
    /// Returns Ok if the replacement succeeded, and Err if it did not - probably because the types do not match.
    fn replace_from_struct<S: BoxStructOps<C, N>>(
        &mut self,
        my_index: usize,
        other: &S,
        other_slot: usize,
    ) -> Result<(), BoxStructErr>;

    /// Gets reference to item of type T at index, checking that the index is for type T
    /// Note the return value is only a pointer width sized due to Rust nullable enum optimization
    #[inline]
    fn safe_get_ref<T: 'static>(&self, index: usize) -> Option<&T> {
        if index < self.len() && self.type_id_at(index) == ShortTypeId::of_for_n::<T, N>() {
            // Safe because we are checking the type
            return Some(unsafe { self.erased_box_at(index).downcast_ref::<T>() });
        }
        None
    }

    /// Gets mutable reference to item of type T at index, checking that the index is for type T
    /// Note the return value is only a pointer width sized due to Rust nullable enum optimization
    #[inline]
    fn safe_get_mut<T: 'static>(&mut self, index: usize) -> Option<&mut T> {
        if index < self.len() && self.type_id_at(index) == ShortTypeId::of_for_n::<T, N>() {
            // Safe because we are checking the type
            return Some(unsafe { self.erased_box_mut(index).downcast_mut::<T>() });
        }
        None
    }

    /// Sets a new value of type T at index, checking that the index is for type T
    #[inline]
    fn safe_set<T: 'static>(&mut self, index: usize, value: T) -> Option<()> {
        if index < self.len() && self.type_id_at(index) == ShortTypeId::of_for_n::<T, N>() {
            // Safe because we are checking the type
            unsafe {
                let r = self.erased_box_mut(index).downcast_mut::<T>();
                *r = value;
            }
            Some(())
        } else {
            None
        }
    }

    /// Carries out dynamic dispatch on one field of this struct - using a function which can
    /// carry out type specific functionality based on the type ID.  For example, if the different values
    /// in this box should all implement some method or some trait (they don't all have to implement the same trait!)
    /// This is the variation for immutable functions.
    ///
    /// The function needs to return the same result for any ID.
    ///
    /// The easiest way to make this work is with the [`crate::typed_dispatcher!`] macro, which can call a method or do
    /// something with each underlying type when given a specific list of types, and generates the function input.
    /// Using this macro results in an extremely fast match-based dispatch, similar to enum_dispatch.
    ///
    /// See [`crate::LeanBox::dispatch`] for an example.
    #[inline]
    fn dispatch_at<F, O>(&self, f: F, index: usize) -> O
    where
        F: Fn(ErasedRef<'_, N>) -> O,
    {
        (f)(self.erased_ref_at(index))
    }

    /// Carries out dynamic dispatch on all fields of this struct - using a function which can carry out type
    /// specific functionality based on the type ID.   This is designed for immutable functions.
    /// This method returns an Iterator over results from this function - so in order for the dispatch to be carried
    /// out, the iterator needs to be `collect()`ed or at least do a `count()` or something.
    /// The reason why the Iterator is returned is to allow for flexibility and performance choices:
    /// - If the function returns a Result, we might want to collect and filter out Err's
    /// - We might be able to do something more optimal than collecting into a Vec, such as filtering or counting,
    ///   or joining into a string.
    ///
    /// The easiest way to make this work is with the [`crate::typed_dispatcher!`] macro, which can call a method or do
    /// something with each underlying type when given a specific list of types, and generates the function input.
    /// Using this macro results in an extremely fast match-based dispatch, similar to enum_dispatch.
    ///
    /// Example:
    /// ```
    ///     use leanbox::{RegistryBoxStruct, BoxStructOps};
    ///     let registry = leanbox::default_type_registry();
    ///     let mut s = RegistryBoxStruct::new(registry.clone());
    ///     assert_eq!(s.init_new_field(2u64), 0);
    ///     assert_eq!(s.init_new_field("bar"), 1);
    ///
    ///     let stringify = leanbox::typed_dispatcher!(|v| v.to_string(), u64, &'static str);
    ///     let joined_str = s.dispatch(stringify).fold(String::new(), |a, b| a + &b + ", ");
    ///
    /// ```
    #[inline]
    fn dispatch<'s, F, O>(&'s self, f: F) -> impl Iterator<Item = O> + 's
    where
        F: Fn(ErasedRef<'_, N>) -> O + 's,
        C: 's,
    {
        self.erased_ref_iter().map(f)
    }

    /// Carries out dynamic dispatch on all fields of this struct - using a function which can
    /// carry out type specific functionality based on the type ID.  For example, if the different values
    /// in this box should all implement some method or some trait (they don't all have to implement the same trait!)
    /// This is the variation for mutable functions.  Note, this does not mean this BoxStruct is mutated, rather that
    /// the passed function will mutate over some closed state, like a closure.
    ///
    /// This method returns an Iterator over results from this function - so in order for the dispatch to be carried
    /// out, the iterator needs to be `collect()`ed or at least do a `count()` or something.
    /// The reason why the Iterator is returned is to allow for flexibility and performance choices:
    /// - If the function returns a Result, we might want to collect and filter out Err's
    /// - We might be able to do something more optimal than collecting into a Vec, such as filtering or counting,
    ///   or checking a serializer function Result type for an Err.
    ///
    /// The easiest way to make this work is with the [`crate::typed_dispatcher!`] macro, which can call a method or do
    /// something with each underlying type when given a specific list of types, and generates the function input.
    /// Using this macro results in an extremely fast match-based dispatch, similar to enum_dispatch.
    #[inline]
    fn dispatch_mut<'s, F, O>(&'s self, f: &'s mut F) -> impl Iterator<Item = O> + 's
    where
        F: FnMut(ErasedRef<'_, N>) -> O + 's,
        C: 's,
    {
        self.erased_ref_iter().map(f)
    }

    /// Combines or zips fields from two structs together, calling a dynamic dispatch function to operate on
    /// both fields at the same time.
    /// This is a pretty advanced function. It could be used to implement, for example, PartialEq.
    /// The dynamic dispatch function takes in the [`ErasedRef`] from field i of struct 1, followed by
    /// the [`ErasedRef`] from field i of struct 2.
    ///
    /// Like the other dispatch functions, this returns an Iterator of the function output O.
    ///
    /// Example of implementing equality for two BoxStructs:
    /// ```
    ///     use leanbox::{RegistryBoxStruct, BoxStructOps};
    ///     let registry = leanbox::default_type_registry();
    ///     let mut s = RegistryBoxStruct::new(registry.clone());
    ///     assert_eq!(s.init_new_field(2u64), 0);
    ///     assert_eq!(s.init_new_field("bar"), 1);
    ///     let s2 = s.clone();
    ///
    ///     let eq_func = leanbox::typed_zip_dispatcher!(|v1, v2| v1 == v2, false, u64, &'static str);
    ///     assert_eq!(s.zip_dispatch(&s2, eq_func).all(|eq| eq), true);
    ///
    /// ```
    #[inline]
    fn zip_dispatch<'s, F, O>(&'s self, other: &'s Self, f: F) -> impl Iterator<Item = O> + 's
    where
        F: Fn(ErasedRef<'_, N>, ErasedRef<'_, N>) -> O + 's,
        C: 's,
    {
        self.erased_ref_iter()
            .zip(other.erased_ref_iter())
            .map(move |(my_ref, other_ref)| (f)(my_ref, other_ref))
    }
}

/// Outputs a key and DebuggableErasedBox, appropriate for implementing Debug/Display.
/// The key is in the format "{prefix} {index}: {type-name}", where prefix is an extra prefix string,
/// index is the slot or index number of the field, and type name is the type name of the field type.
#[inline]
fn debug_key_value_at<'a, C: Clone, const N: usize, S: BoxStructOps<C, N>>(
    s: &'a S,
    index: usize,
    prefix: &str,
) -> Option<(String, DebuggableErasedBox<'a, N>)> {
    let erased = s.erased_box_at(index);
    s.type_meta_at(index).map(|meta| {
        let key = format!("{} {}: {}", prefix, index, meta.type_name);
        // debug_fn is from meta attached to the type_id of this ErasedBox, and borrows erased without copying
        (key, DebuggableErasedBox(erased, meta.debug_fn))
    })
}

impl<const N: usize> Drop for RegistryBoxStruct<N> {
    fn drop(&mut self) {
        let types = self.registry.types.load();
        for (erased, type_id) in self.items.iter_mut() {
            // Call drop function but only if item is not inline-Copy
            if type_id.is_drop_clone() {
                let meta = types.get(type_id).expect("Unregistered type ID");
                (meta.fns.drop_fn)(erased)
            }
        }
    }
}

impl<const N: usize> Clone for RegistryBoxStruct<N> {
    fn clone(&self) -> Self {
        let types = self.registry.types.load();
        let new_items: Vec<_> = self
            .items
            .iter()
            .map(|(erased, type_id)| {
                if type_id.is_copy() {
                    (unsafe { ErasedBox::copy_from(erased) }, *type_id)
                } else {
                    let meta = types.get(type_id).expect("Unregistered type ID");
                    ((meta.fns.clone_fn)(erased), *type_id)
                }
            })
            .collect();
        Self {
            items: new_items,
            registry: self.registry.clone(),
        }
    }
}

struct ImBoxStructField<const N: usize = DEFAULT_N> {
    erased: ErasedBox<N>,
    type_id: ShortTypeId,
    fns: &'static FieldFns<N>,
}

impl<const N: usize> Clone for ImBoxStructField<N> {
    fn clone(&self) -> Self {
        if self.type_id.is_copy() {
            // OK to use unsafe because we have verified type is inline and Copy
            Self {
                erased: unsafe { ErasedBox::copy_from(&self.erased) },
                type_id: self.type_id,
                fns: self.fns,
            }
        } else {
            Self {
                erased: (self.fns.clone_fn)(&self.erased),
                type_id: self.type_id,
                fns: self.fns,
            }
        }
    }
}

impl<const N: usize> Drop for ImBoxStructField<N> {
    #[inline]
    fn drop(&mut self) {
        if self.type_id.is_drop_clone() {
            (self.fns.drop_fn)(&mut self.erased);
        }
    }
}

/// A "Dynamic Struct" where each element stores a 64-bit type ID adjacently for very fast type checking,
/// storing additional type metadata in a registry.
/// This is a variant on [RegistryBoxStruct] which stores the items in an immutable Vector, for instantaneous cloning.
/// An extra 8 bytes per field is needed for the clone fn pointer.
///
/// To summarize the performance characteristics:
/// - Access to individual fields: pretty much as fast as [RegistryBoxStruct] (Vec like speeds)
/// - Cloning entire structure for reading: as cheap as Rc ref count increase (much better than Vec based BoxStruct)
/// - Adding or removing fields: cheap if it is uniquely owned, but entire struct must be cloned if there is more than
///   one read reference.
///
/// NOTE: Internally this uses `AtomicSharedVector` from the shared_vector crate.  This was chosen over im::Vector
///       for a couple of reasons.  It has better performance as it is not a tree, but more Vec based.
///       The penalty is that, compared to im::Vector, modifying small parts of a large struct incurs a bigger
///       penalty as we would need to clone the whole structure.
///
/// NOTE2: Alternatives include just using `Arc<[(ErasedBox, ShortTypeID)]>` - which is read only.  Modifying would need
///        a much more complicated API.
#[derive(Clone)]
pub struct RegistryImBoxStruct<C: Clone, const N: usize = DEFAULT_N> {
    items: AtomicSharedVector<ImBoxStructField<N>>,
    registry: Arc<TypeRegistry<C, N>>,
}

impl<C: Clone, const N: usize> fmt::Debug for RegistryImBoxStruct<C, N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "RegistryImBoxStruct<{}> ", N)?;
        f.debug_map()
            .entries((0..self.len()).filter_map(|i| debug_key_value_at(self, i, "")))
            .finish()
    }
}

// TODO: find a way to abstract out creation methods which are basically identical to RegistryBoxStruct
impl<C: Clone, const N: usize> RegistryImBoxStruct<C, N> {
    /// Creates a new [RegistryImBoxStruct] using the given type registry
    pub fn new(registry: Arc<TypeRegistry<C, N>>) -> Self {
        Self {
            items: AtomicSharedVector::new(),
            registry,
        }
    }

    /// Returns the static type name for each element, like a schema
    pub fn schema(&self) -> Vec<Option<&'static str>> {
        self.registry.type_names_from_ids(
            self.items
                .iter()
                .map(|ImBoxStructField { type_id, .. }| *type_id),
        )
    }

    /// Returns the static type name at a particular slot.
    /// Panics if slot number is incorrect.
    /// Returns `"<Unknown>"` if the type ID is not in the registry.
    #[inline]
    pub fn expected_type_at(&self, slot: usize) -> &'static str {
        self.registry
            .type_name_from_id(self.items[slot].type_id)
            .unwrap_or("<Unknown>")
    }

    /// Is this ImBoxStruct a unique copy that can be modified without cloning?
    #[inline]
    pub fn is_unique(&self) -> bool {
        self.items.is_unique()
    }

    /// Returns index of new field of type T, from then on can only safely get values of type T
    #[inline]
    pub fn init_new_field<T: 'static + Clone + std::fmt::Debug>(
        &mut self,
        value: T,
        meta: &C,
    ) -> usize {
        let new_index = self.items.len();
        let type_id = ShortTypeId::of_for_n::<T, N>();
        self.registry.ensure_has_type::<T>(meta);
        let erased = ErasedBox::new(value);
        self.items.push(ImBoxStructField {
            erased,
            type_id,
            fns: field_fns_for::<T, N>(),
        });
        new_index
    }

    /// Clones the struct and replaces one field with a new value.
    /// From then on can only safely get values of type T.
    pub fn clone_but_replace_one_field<T: 'static + Clone + std::fmt::Debug>(
        &self,
        replace_index: usize,
        replace_value: T,
        meta: &C,
    ) -> Self {
        let mut result = Self::new(self.registry.clone());
        self.items.iter().enumerate().for_each(|(index, item)| {
            if index != replace_index {
                result.items.push(item.clone());
            } else {
                result.init_new_field(replace_value.clone(), meta);
            }
        });
        result
    }

    pub fn get_change_struct<T: 'static + Clone + Copy + std::fmt::Debug, F>(
        before: &Self,
        after: &Self,
        null: T,
        meta: &C,
        eq: F,
    ) -> Self
    where
        F: Fn(ErasedRef<'_, N>, ErasedRef<'_, N>) -> bool,
    {
        let len = before.len();
        if after.len() != len {
            panic!("Cannot get change struct, before and after have different lengths");
        }
        let mut result = Self::new(before.registry.clone());
        for i in 0..len {
            if eq(before.erased_ref_at(i), after.erased_ref_at(i)) {
                result.init_new_field(null, meta);
            } else {
                result.items.push(after.items[i].clone());
            }
        }
        result
    }

    /// Returns index of new field of type T, initializing with a default value for T
    #[inline]
    pub fn new_field_with_default<T: Default + 'static + Clone + std::fmt::Debug>(
        &mut self,
        meta: &C,
    ) -> usize {
        self.init_new_field(T::default(), meta)
    }

    /// Initializes a new field from a [LeanBoxWithMeta], transferring its type and value directly to this BoxStruct.
    /// The LeanBox is consumed.  Its contents are not dropped, but transferred.
    /// Any heap usage of the value in the original LeanBox is preserved.
    /// This API allows a transfer or initialization without type specific handlers.
    #[inline]
    pub fn new_field_from_leanbox(&mut self, mut leanbox: LeanBoxWithMeta<C, N>) -> usize {
        let new_index = self.items.len();
        let type_id = leanbox.type_id;
        let fns = leanbox.type_meta.fns;
        self.registry
            .ensure_has_id_and_meta(type_id, || leanbox.type_meta.clone());
        // NOTE: this is so we can move the value out of inner.  In theory we could just to a memcpy but then
        // we would need to write to an already existing area.
        let erased = mem::take(&mut leanbox.inner);
        self.items.push(ImBoxStructField {
            erased,
            type_id,
            fns,
        });

        // IMPORTANT!  mem::forget() prevents leanbox from being dropped at the end of this function, because this
        // function consumes data.  If this is not done then non-Copy things that allocate, such as String, will drop
        // and deallocate their data at the end.  We don't want that, because we are transferring the value to here!
        mem::forget(leanbox);

        new_index
    }
}

impl<C: Clone, const N: usize> BoxStructInternals<C, N> for RegistryImBoxStruct<C, N> {
    #[inline]
    fn erased_box_at(&self, index: usize) -> &ErasedBox<N> {
        &self.items[index].erased
    }

    #[inline]
    fn erased_box_mut(&mut self, index: usize) -> &mut ErasedBox<N> {
        &mut self.items[index].erased
    }

    #[inline]
    fn erased_ref_at(&self, index: usize) -> ErasedRef<'_, N> {
        let field = &self.items[index];
        ErasedRef::new(field.type_id, &field.erased)
    }

    #[inline]
    fn erased_ref_iter(&self) -> impl Iterator<Item = ErasedRef<'_, N>> {
        self.items
            .iter()
            .map(|f| ErasedRef::new(f.type_id, &f.erased))
    }

    #[inline]
    fn cloned_box_and_id_at(&self, index: usize) -> (ErasedBox<N>, ShortTypeId) {
        let field = &self.items[index];
        let cloned_erased = if field.type_id.is_copy() {
            unsafe { ErasedBox::copy_from(&field.erased) }
        } else {
            (field.fns.clone_fn)(&field.erased)
        };
        (cloned_erased, field.type_id)
    }
}

impl<C: Clone, const N: usize> BoxStructOps<C, N> for RegistryImBoxStruct<C, N> {
    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    fn type_id_at(&self, index: usize) -> ShortTypeId {
        self.items[index].type_id
    }

    #[inline]
    fn type_meta_at(&self, index: usize) -> Option<TypeMetadata<C, N>> {
        self.registry.meta_from_id(self.type_id_at(index))
    }

    #[inline]
    fn new_field_from_struct<S: BoxStructOps<C, N>>(
        &mut self,
        other: &S,
        other_slot: usize,
    ) -> usize {
        let new_index = self.items.len();
        let (cloned_box, typeid) = other.cloned_box_and_id_at(other_slot);
        let fns = self.registry.with_meta(typeid, |meta| meta.fns);
        self.items.push(ImBoxStructField {
            erased: cloned_box,
            type_id: typeid,
            fns,
        });
        new_index
    }

    #[inline]
    fn replace_from_struct<S: BoxStructOps<C, N>>(
        &mut self,
        my_index: usize,
        other: &S,
        other_slot: usize,
    ) -> Result<(), BoxStructErr> {
        if my_index >= self.len() {
            Err(BoxStructErr::InvalidIndex(my_index))
        } else {
            let (cloned_box, typeid) = other.cloned_box_and_id_at(other_slot);
            let expected_typeid = self.items[my_index].type_id;
            // We check whether the item from the other box is the expected type.
            if typeid != expected_typeid {
                return Err(BoxStructErr::TypeMismatch(expected_typeid, typeid));
            }
            // Here we check whether the type has registered functions in the registry; we only replace
            // this field if its metadata is available.
            if let Some(meta) = self.registry.types.load().get(&typeid) {
                // Assigning over self.items[my_index] detaches via Copy-on-Write if shared
                // and automatically drops the previous ImBoxStructField.
                self.items[my_index] = ImBoxStructField {
                    erased: cloned_box,
                    type_id: typeid,
                    fns: meta.fns,
                };
                Ok(())
            } else {
                Err(BoxStructErr::UnregisteredTypeId(typeid))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{ops::Deref, rc::Rc};

    use assert2::{check, let_assert};
    use flexstr::SharedStr;
    use once_cell::sync::Lazy;

    use crate::LeanBox;

    use super::*;

    static REGISTRY: Lazy<Arc<TypeRegistry<(), 3>>> = Lazy::new(|| Arc::new(TypeRegistry::new()));

    #[test]
    fn test_registry_struct_basic() {
        // Note: annotations needed if you want to elide the default N type
        let mut s: RegistryBoxStruct = RegistryBoxStruct::new(REGISTRY.clone());

        // Add two fields
        check!(s.init_new_field(2u64) == 0);
        check!(s.init_new_field("bar") == 1);
        dbg!(&s);

        // Read one, modify another
        check!(s.expected_type_at(0) == "u64");
        check!(s.safe_get_ref::<u64>(0).unwrap() == &2);

        let_assert!(Some(str_ref) = s.safe_get_mut::<&'static str>(1));
        *str_ref = "foo";

        check!(s.safe_get_ref::<&'static str>(1).unwrap() == &"foo");
    }

    #[test]
    fn test_registry_struct_duo_mut_ref() {
        let mut s: RegistryBoxStruct = RegistryBoxStruct::new(REGISTRY.clone());

        // Add two fields
        check!(s.init_new_field(2u64) == 0);
        check!(s.init_new_field("bar") == 1);

        // Get one regular and one mut ref at the SAME time, normally not possible!
        // First test the int as the read only ref and the string as the mutable ref
        let_assert!(Some((int_ref, str_ref)) = s.safe_get_ref_mut::<u64, &'static str>(0, 1));
        check!(*int_ref == 2);
        check!(*str_ref == "bar");

        *str_ref = "fooster";

        // Now, test reading the other way, check that str got updated
        let_assert!(Some((str_ref, int_ref)) = s.safe_get_ref_mut::<&'static str, u64>(1, 0));
        check!(*str_ref == "fooster");
        check!(*int_ref == 2);

        // Test reading wrong types or wrong indices, verify we get back None
        check!(s.safe_get_ref_mut::<&'static str, u64>(2, 0) == None);
        check!(s.safe_get_ref_mut::<&'static str, u64>(0, 2) == None);
        check!(s.safe_get_ref_mut::<&'static str, i64>(1, 0) == None);
        check!(s.safe_get_ref_mut::<SharedStr, u64>(1, 0) == None);
    }

    #[test]
    fn test_registry_struct_clone_drop() {
        // Note: annotations needed if you want to elide the default N type
        let mut s: RegistryBoxStruct = RegistryBoxStruct::new(REGISTRY.clone());

        // Add a couple fields
        let rc_str = Rc::new("from the river to the sea");
        check!(Rc::strong_count(&rc_str) == 1);

        check!(s.init_new_field(2u64) == 0);
        check!(s.init_new_field(rc_str.clone()) == 1);
        check!(s.init_new_field(rc_str.clone()) == 2);
        dbg!(&REGISTRY);
        // After two clones, strong count should be up to 3
        check!(Rc::strong_count(&rc_str) == 3);

        // Clone the entire struct.  We should see strong count go up.  Change a field value (not the shared str)
        let mut s2 = s.clone();
        check!(Rc::strong_count(&rc_str) == 5);

        check!(s.safe_set(0, 1001u64) == Some(()));
        check!(s2.safe_get_ref(0) == Some(&2u64));
        check!(s.safe_get_ref(0) == Some(&1001u64));
        check!(
            s2.safe_get_ref::<Rc<&'static str>>(2)
                .unwrap()
                .to_lowercase()
                == "from the river to the sea"
        );

        // Drop original struct.  See the strong counts go down.
        drop(s);
        check!(Rc::strong_count(&rc_str) == 3);

        // Replace a field with a new string. We should see original string strong count go down.
        let str2 = Rc::new("rafah rafah");
        s2.safe_set(1, str2.clone()).unwrap();
        check!(Rc::strong_count(&rc_str) == 2);
        check!(Rc::strong_count(&str2) == 2);
    }

    #[test]
    fn test_registry_struct_init_from_leanbox() {
        let rc_str = Rc::new("from the river to the sea");

        // Put an RC string into a LeanBox
        let b: LeanBox = LeanBox::new(rc_str.clone());
        check!(Rc::strong_count(&rc_str) == 2);

        // Now transfer it into a boxstruct, check RC count still the same, and check we can verify it
        let mut s: RegistryBoxStruct = RegistryBoxStruct::new(REGISTRY.clone());
        check!(s.new_field_from_leanbox(b) == 0);
        check!(Rc::strong_count(&rc_str) == 2);
        check!(s.len() == 1);
        let_assert!(Some(r) = s.safe_get_ref::<Rc<&str>>(0));
        check!(r.starts_with("from the river") == true);
    }

    #[test]
    fn test_registry_im_struct() {
        let rc_str = Rc::new("from the river to the sea");

        // Create a new ImBoxStruct, add fields to it.  Check strong ref count
        let b: LeanBox = LeanBox::new(rc_str.clone());
        check!(Rc::strong_count(&rc_str) == 2);

        let mut s: RegistryImBoxStruct<()> = RegistryImBoxStruct::new(REGISTRY.clone());
        check!(s.new_field_from_leanbox(b) == 0);
        check!(Rc::strong_count(&rc_str) == 2);
        check!(s.init_new_field(2.1, &()) == 1);
        check!(s.len() == 2);

        // Access and mutate fields
        let_assert!(Some(r) = s.safe_get_ref::<Rc<&str>>(0));
        check!(r.starts_with("from the river") == true);
        check!(s.safe_get_ref::<f64>(1) == Some(&2.1));

        let_assert!(Some(r) = s.safe_get_mut::<f64>(1));
        *r += 0.4;
        check!(s.safe_get_ref::<f64>(1) == Some(&2.5));

        // Clone it.  Verify original string ref count didn't go up (it's a cheap clone!)
        let s2 = s.clone();
        check!(Rc::strong_count(&rc_str) == 2);

        // Now, push another field to original struct. This should cause items to get cloned, since
        // more than one ref to original structure
        check!(s.init_new_field(10u128, &()) == 2);
        check!(s.len() == 3);
        check!(Rc::strong_count(&rc_str) == 3);

        // Make another clone, verify strong count stays the same. No deep cloning.
        let mut s3 = s.clone();
        check!(Rc::strong_count(&rc_str) == 3);

        // Add field to my new struct from older struct
        check!(s3.new_field_from_struct(&s, 1) == 3);
        check!(s.len() == 3);
        check!(s3.len() == 4);
        check!(s3.safe_get_ref::<f64>(3) == Some(&2.5));

        // Drop s3, ref count should stay the same (it's a shallow copy)
        drop(s3);
        check!(Rc::strong_count(&rc_str) == 3);
        let_assert!(Some(r) = s.safe_get_ref::<Rc<&str>>(0));
        check!(r.starts_with("from the river") == true);

        // Drop s2, which is only copy and unique. Ref count should go down
        drop(s2);
        check!(Rc::strong_count(&rc_str) == 2);

        // Drop s, which is only copy.  Ref count should go down again.
        drop(s);
        check!(Rc::strong_count(&rc_str) == 1);
    }

    #[test]
    fn test_registry_im_struct_set_replace() {
        let rc_str = Rc::new("from the river to the sea");
        let mut s: RegistryImBoxStruct<()> = RegistryImBoxStruct::new(REGISTRY.clone());

        check!(s.init_new_field(rc_str.clone(), &()) == 0);
        check!(s.init_new_field(2.6, &()) == 1);
        check!(Rc::strong_count(&rc_str) == 2); // Cloned once

        // Set to new string, check strong count goes down (no copies of original s, should be able to mutate)
        let str2 = Rc::new("free free free");
        s.safe_set(0, str2.clone());
        check!(Rc::strong_count(&rc_str) == 1); // original string should be dropped, strong count goes down
        check!(Rc::strong_count(&str2) == 2);

        // Create new struct so we can check replace from struct
        let mut s2: RegistryImBoxStruct<()> = RegistryImBoxStruct::new(REGISTRY.clone());
        check!(s2.init_new_field(true, &()) == 0);
        check!(s2.init_new_field(rc_str.clone(), &()) == 1);
        check!(Rc::strong_count(&rc_str) == 2);

        check!(Rc::strong_count(&str2) == 2);
        s.replace_from_struct(0, &s2, 1).unwrap();
        // Now, original str2 that was in slot 0, should be dropped and count should go down
        check!(Rc::strong_count(&str2) == 1);
        let_assert!(Some(new_str) = s.safe_get_ref::<Rc<&str>>(0));
        check!(new_str.deref() == &"from the river to the sea");
    }

    #[test]
    fn test_registry_struct_overaligned_and_large_copy() {
        // N=2 gives Vec<(ErasedBox<2>, ShortTypeId)> with 24-byte stride, so adjacent slots
        // cannot both be 16-byte aligned inline; PtrBox fallback must keep both i128s aligned.
        let reg2 = Arc::new(TypeRegistry::<(), 2>::new());
        let mut s2_align: RegistryBoxStruct<2> = RegistryBoxStruct::new(reg2);
        check!(s2_align.init_new_field(111i128) == 0);
        check!(s2_align.init_new_field(222i128) == 1);
        let r0 = s2_align.safe_get_ref::<i128>(0).unwrap();
        let r1 = s2_align.safe_get_ref::<i128>(1).unwrap();
        check!((r0 as *const i128 as usize) % std::mem::align_of::<i128>() == 0);
        check!((r1 as *const i128 as usize) % std::mem::align_of::<i128>() == 0);
        check!(*r0 == 111 && *r1 == 222);

        // Large Copy ([u64; 8]) and over-aligned Copy (i128) live in PtrBox: cloning a
        // RegistryBoxStruct or RegistryImBoxStruct must deep-clone the heap allocation, not alias it.
        let mut s: RegistryBoxStruct = RegistryBoxStruct::new(REGISTRY.clone());
        check!(s.init_new_field([7u64; 8]) == 0);
        check!(s.init_new_field(42i128) == 1);
        let s_clone = s.clone();

        s.safe_get_mut::<[u64; 8]>(0).unwrap()[0] = 999;
        *s.safe_get_mut::<i128>(1).unwrap() = -999;
        check!(s_clone.safe_get_ref::<[u64; 8]>(0).unwrap()[0] == 7);
        check!(s_clone.safe_get_ref::<i128>(1) == Some(&42));

        let mut im: RegistryImBoxStruct<()> = RegistryImBoxStruct::new(REGISTRY.clone());
        check!(im.init_new_field([7u64; 8], &()) == 0);
        check!(im.init_new_field(42i128, &()) == 1);
        let im_clone = im.clone();

        im.safe_get_mut::<[u64; 8]>(0).unwrap()[0] = 999;
        *im.safe_get_mut::<i128>(1).unwrap() = -999;
        check!(im_clone.safe_get_ref::<[u64; 8]>(0).unwrap()[0] == 7);
        check!(im_clone.safe_get_ref::<i128>(1) == Some(&42));
    }

    #[derive(Copy, Clone, Debug, PartialEq)]
    struct PaddedCopy(u8, u64);

    #[test]
    fn test_registry_im_struct_concurrent_drop_and_padded_copy() {
        use std::sync::Barrier;

        let tracked = Arc::new("concurrent_drop_payload".to_string());
        for _ in 0..50 {
            let mut base: RegistryImBoxStruct<()> = RegistryImBoxStruct::new(REGISTRY.clone());
            check!(base.init_new_field(tracked.clone(), &()) == 0);
            check!(base.init_new_field(PaddedCopy(3, 99), &()) == 1);

            let threads = 8;
            let barrier = Arc::new(Barrier::new(threads));
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let c = base.clone();
                    let b = barrier.clone();
                    std::thread::spawn(move || {
                        check!(c.safe_get_ref::<PaddedCopy>(1) == Some(&PaddedCopy(3, 99)));
                        b.wait();
                        drop(c);
                    })
                })
                .collect();
            drop(base);
            for h in handles {
                h.join().unwrap();
            }
            // Every clone must have dropped the underlying Arc exactly once when the last ref released
            check!(Arc::strong_count(&tracked) == 1);
        }
    }
}
