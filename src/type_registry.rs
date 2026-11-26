//! A registry for type metadata, for use with [crate::RegistryBoxStruct] and others.
//!
use std::any::type_name;
use std::collections::HashMap;
use std::fmt::Debug;

use arc_swap::ArcSwap;
use nohash_hasher::BuildNoHashHasher;
use tracing::info;

use crate::{short_typeid::ShortTypeId, TypeMetadata, DEFAULT_N};

/// A registry for type metadata, for use with [crate::RegistryBoxStruct] and others.
/// Basically, this is a really fast concurrent hashmap which only updates if a new type
/// is seen.  It is designed to retrieve the type metadata given a TypeID.
/// Given that a TypeID is already basically a hash, we don't really need a normal hasher,
/// instead we use a pass-through hasher for speed.
///
/// The original implementation used FlashMap, but we discovered that even for reads, FlashMap does atomic updates
/// to track reader count, and with a large number of threads this causes significant contention.  So, here we are
/// switching to arc-swap based method for lower contention reads.  arc-swap supports 8 "cheap" reads per thread, with
/// no cross-thread contention, and that is more than enough since almost all reads are quick.
///
/// Also, the way to really get good performance is to get a read guard and to look up multiple entries
/// at a time, as is done by [crate::RegistryBoxStruct].  See the Drop and Clone implementations for an example.
pub struct TypeRegistry<C: Clone, const N: usize = DEFAULT_N> {
    pub(crate) types:
        ArcSwap<HashMap<ShortTypeId, TypeMetadata<C, N>, BuildNoHashHasher<ShortTypeId>>>,
}

impl<C: Clone + Debug, const N: usize> Debug for TypeRegistry<C, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct(&format!(
            "TypeRegistry<{}, N = {}>",
            type_name::<C>(),
            stringify!(N)
        ));
        for (k, v) in self.types.load().iter() {
            s.field(&format!("{:#x} -> {}", k.0, v.type_name), &v.custom_meta);
        }
        s.finish()
    }
}

impl<C: Clone, const N: usize> TypeRegistry<C, N> {
    pub fn new() -> Self {
        let empty_map = HashMap::with_hasher(BuildNoHashHasher::default());
        Self {
            types: ArcSwap::from_pointee(empty_map),
        }
    }

    /// Given a list (or iter) of ShortTypeIDs, will return a corresponding list of type names. Good for debugging.
    /// None is returned if that ID cannot be looked up in the registry.
    pub fn type_names_from_ids(
        &self,
        ids: impl Iterator<Item = ShortTypeId>,
    ) -> Vec<Option<&'static str>> {
        let types = self.types.load();
        ids.map(|id| types.get(&id).map(|meta| meta.type_name))
            .collect()
    }

    /// Gives the type name from a single type ID, or None if it is not in the registry
    #[inline]
    pub fn type_name_from_id(&self, id: ShortTypeId) -> Option<&'static str> {
        let types = self.types.load();
        types.get(&id).map(|meta| meta.type_name)
    }

    /// Returns a clone of the TypeMetadata given an ID, if found
    #[inline]
    pub fn meta_from_id(&self, id: ShortTypeId) -> Option<TypeMetadata<C, N>> {
        let types = self.types.load();
        types.get(&id).cloned()
    }

    /// Does something with a reference to the TypeMetadata given an ID.
    /// Assumes the ID is present and panics if it is not, which fits most read use cases, as after insertion
    /// into a BoxStruct or initialization, the type should always be present.
    #[inline]
    pub fn with_meta<F, R>(&self, id: ShortTypeId, f: F) -> R
    where
        F: FnOnce(&TypeMetadata<C, N>) -> R,
    {
        let types = self.types.load();
        f(types.get(&id).expect("Type ID not found in registry"))
    }

    /// Ensures that, for the given type, a TypeMetadata entry with custom metadata is in the registry.
    /// If it is not, then a new TypeMetadata entry is added, and the changes are made visible to any readers.
    /// Note that custom metadata for a given type is supposed to remain static.  If a different custom metadata
    /// is passed for a type that already exists, it will not be updated.
    ///
    /// Updating is guarded by a Mutex and is thus expensive.  We don't expect new types to be added very often.
    #[inline]
    pub fn ensure_has_type<T: 'static + Clone + Debug>(&self, custom_meta: &C) {
        let id = ShortTypeId::of_for_n::<T, N>();
        self.ensure_has_id_and_meta(id, || {
            TypeMetadata::init_from_type::<T>(custom_meta.clone())
        })
    }

    /// Ensures this registry has the given type ID.  If not, then a new entry is added from the supplied TypeMetadata.
    /// Updating uses arc-swap's rcu method, which is lock-free and retries on conflict.  While this introduces write
    /// contention, updates are expected to be very rare, only happening at application start-up.
    #[inline]
    pub fn ensure_has_id_and_meta<F>(&self, id: ShortTypeId, meta_func: F)
    where
        F: Fn() -> TypeMetadata<C, N>,
    {
        let has_key = self.types.load().contains_key(&id);
        if !has_key {
            info!(
                "Adding ID 0x{:X} to Type registry with {} entries...",
                id.0,
                self.types.load().len()
            );
            // This will retry in case of multi threaded write conflicts
            self.types.rcu(|cur_types| {
                let mut new_types = HashMap::clone(cur_types);
                new_types.insert(id, (meta_func)());
                new_types
            });
        }
    }
}

impl<C: Clone, const N: usize> Default for TypeRegistry<C, N> {
    fn default() -> Self {
        Self::new()
    }
}
