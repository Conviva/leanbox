use std::{any::TypeId, mem};

const IS_DROP_NEEDS_CLONE: u64 = 0x8000_0000_0000_0000;

/// A "short" TypeID
/// The idea here is to use just the first 64 bits of the 128-bit TypeID, to save space.
/// One saves space for a really really tiny risk of a collision in types.
/// In addition, we use the MSB to store whether a type needs Drop (ie is not Copy).
/// From the Rust docs itself: Copy and Drop are exclusive.
/// <https://doc.rust-lang.org/std/ops/trait.Drop.html#copy-and-drop-are-exclusive>
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ShortTypeId(pub(crate) u64);

// We implement Hash manually to ensure we can use nohash_hash, ie directly write the u64 into the hasher
impl std::hash::Hash for ShortTypeId {
    fn hash<H: std::hash::Hasher>(&self, hasher: &mut H) {
        hasher.write_u64(self.0)
    }
}

impl nohash_hasher::IsEnabled for ShortTypeId {}

impl ShortTypeId {
    #[inline]
    pub fn of<T: 'static>() -> Self {
        let full_typeid: u128 = unsafe { mem::transmute(TypeId::of::<T>()) };
        // XOR upper and lower 64 bits for more entropy and uniqueness
        let short_bits = (full_typeid >> 64) as u64 ^ (full_typeid as u64);
        if mem::needs_drop::<T>() {
            Self(short_bits | IS_DROP_NEEDS_CLONE)
        } else {
            Self(short_bits & !IS_DROP_NEEDS_CLONE)
        }
    }

    #[inline]
    pub fn is_drop_clone(&self) -> bool {
        (self.0 & IS_DROP_NEEDS_CLONE) != 0
    }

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
    }
}
