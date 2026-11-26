use std::{
    any::TypeId,
    hash::{Hash, Hasher},
    mem,
};

const IS_DROP_NEEDS_CLONE: u64 = 0x8000_0000_0000_0000;

/// Minimal zero-cost XOR hasher to fold [`TypeId`] down to 64 bits in safe Rust without
/// relying on `TypeId`'s unstable internal memory layout.
struct TypeIdXorHasher(u64);

impl Hasher for TypeIdXorHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.0 ^= u64::from_ne_bytes(buf);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 ^= i;
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 ^= (i >> 64) as u64 ^ (i as u64);
    }
}

/// A "short" TypeID
/// The idea here is to fold the TypeID down to 64 bits to save space.
/// One saves space for a really really tiny risk of a collision in types.
/// In addition, we use the MSB to store whether the erased representation needs Drop/Clone
/// (either because `T` itself needs `Drop`, or because `T` is heap-allocated in a `PtrBox`).
/// From the Rust docs itself: Copy and Drop are exclusive.
/// <https://doc.rust-lang.org/std/ops/trait.Drop.html#copy-and-drop-are-exclusive>
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ShortTypeId(pub(crate) u64);

// We implement Hash manually to ensure we can use nohash_hash, ie directly write the u64 into the hasher
impl Hash for ShortTypeId {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        hasher.write_u64(self.0)
    }
}

impl nohash_hasher::IsEnabled for ShortTypeId {}

impl ShortTypeId {
    /// Computes the [`ShortTypeId`] for `T` assuming the default inline size [`crate::DEFAULT_N`].
    #[inline]
    pub fn of<T: 'static>() -> Self {
        Self::of_for_n::<T, { crate::DEFAULT_N }>()
    }

    /// Computes the [`ShortTypeId`] for `T` stored in an `ErasedBox<N>`.
    /// The MSB is set whenever `T` needs `Drop` OR `!is_inlinable::<T, N>()` (meaning `ErasedBox<N>`
    /// stores a heap `Box` pointer that must be cloned/dropped via `TypeMetadata` rather than `memcpy`).
    #[inline]
    pub fn of_for_n<T: 'static, const N: usize>() -> Self {
        let mut hasher = TypeIdXorHasher(0);
        TypeId::of::<T>().hash(&mut hasher);
        let short_bits = hasher.finish();
        if mem::needs_drop::<T>() || !crate::is_inlinable::<T, N>() {
            Self(short_bits | IS_DROP_NEEDS_CLONE)
        } else {
            Self(short_bits & !IS_DROP_NEEDS_CLONE)
        }
    }

    /// Helper used by dispatcher macros to infer `N` from `&ErasedBox<N>`.
    #[doc(hidden)]
    #[inline]
    pub fn of_erased<T: 'static, const N: usize>(_erased: &crate::ErasedBox<N>) -> Self {
        Self::of_for_n::<T, N>()
    }

    /// Returns true if the `ErasedBox` for this type requires calling `drop_fn` / `clone_fn`
    /// (either `T` implements `Drop` or `T` is heap-boxed).
    #[inline]
    pub fn is_drop_clone(&self) -> bool {
        (self.0 & IS_DROP_NEEDS_CLONE) != 0
    }

    /// Returns true if the `ErasedBox` for this type is stored inline and can be bitwise-copied.
    #[inline]
    pub fn is_copy(&self) -> bool {
        (self.0 & IS_DROP_NEEDS_CLONE) == 0
    }
}

#[cfg(test)]
mod tests {
    use assert2::check;

    use super::*;

    #[test]
    fn test_short_typeid_copy_clone() {
        let id_i64 = ShortTypeId::of::<i64>();
        check!(id_i64.is_copy());
        check!(id_i64.is_drop_clone() == false);

        let id_str = ShortTypeId::of::<String>();
        check!(id_str.is_copy() == false);
        check!(id_str.is_drop_clone() == true);
        check!(id_i64 != id_str);

        // Over-aligned Copy types (align 16 > 8) and oversized Copy types (> N * 8)
        // live on the heap, so their ErasedBox is NOT bitwise-Copy.
        let id_i128 = ShortTypeId::of::<i128>();
        check!(id_i128.is_copy() == false);
        check!(id_i128.is_drop_clone() == true);

        let id_large_arr = ShortTypeId::of::<[u64; 8]>();
        check!(id_large_arr.is_copy() == false);
        check!(id_large_arr.is_drop_clone() == true);

        // (u64, u64) is 16 bytes, align 8: inline-Copy at N=2, heap-boxed (needs drop/clone) at N=1
        let id_pair_n2 = ShortTypeId::of_for_n::<(u64, u64), 2>();
        check!(id_pair_n2.is_copy() == true);
        let id_pair_n1 = ShortTypeId::of_for_n::<(u64, u64), 1>();
        check!(id_pair_n1.is_copy() == false);
        check!(id_pair_n1.is_drop_clone() == true);
    }
}
