use crate::common::error::DatabaseError;
use bytemuck::{Pod, Zeroable};
use crc32fast::Hasher;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::marker::PhantomData;
use std::ptr::NonNull;
use dredge_simd::Platform;

pub const DATABASE_MAGIC: u32 = 0x4452_4544;
pub const DATABASE_VERSION: u32 = 1;
pub const SLAB_ALIGNMENT: usize = 64;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LiteralBackend {
    #[default]
    Auto = 0,
    Harry = 1,
    Legacy = 2,
    Fdr = 3,
    Sync = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AutomatonBackend {
    #[default]
    Auto = 0,
    Hyperflex = 1,
    Legacy = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModeTag {
    Block = 1,
    Streaming = 2,
    Vectored = 3,
}

impl ModeTag {
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Block),
            2 => Some(Self::Streaming),
            3 => Some(Self::Vectored),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct DatabaseHeader {
    pub magic: u32,
    pub version: u32,
    pub mode_raw: u32,
    pub platform_raw: u32,
    pub total_bytes: u32,
    pub root_offset: u32,
    pub crc32: u32,
    pub reserved: [u32; 9],
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offset<T> {
    raw: u32,
    marker: PhantomData<fn() -> T>,
}

unsafe impl<T: Pod> Zeroable for Offset<T> {}
unsafe impl<T: Pod> Pod for Offset<T> {}

impl<T> Offset<T> {
    pub const fn null() -> Self {
        Self {
            raw: 0,
            marker: PhantomData,
        }
    }

    pub const fn from_raw(raw: u32) -> Self {
        Self {
            raw,
            marker: PhantomData,
        }
    }

    pub const fn raw_offset(self) -> u32 {
        self.raw
    }

    pub const fn is_null(self) -> bool {
        self.raw == 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceOffset<T> {
    raw_offset: u32,
    len: u32,
    marker: PhantomData<fn() -> T>,
}

unsafe impl<T: Pod> Zeroable for SliceOffset<T> {}
unsafe impl<T: Pod> Pod for SliceOffset<T> {}

impl<T> SliceOffset<T> {
    pub const fn empty() -> Self {
        Self {
            raw_offset: 0,
            len: 0,
            marker: PhantomData,
        }
    }

    pub const fn new(raw_offset: u32, len: u32) -> Self {
        Self {
            raw_offset,
            len,
            marker: PhantomData,
        }
    }

    pub const fn len(self) -> usize {
        self.len as usize
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub const fn raw_offset(self) -> u32 {
        self.raw_offset
    }
}

pub struct AlignedSlab {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedSlab {}
unsafe impl Sync for AlignedSlab {}

impl AlignedSlab {
    pub fn zeroed(len: usize) -> Self {
        let alloc_len = len.max(SLAB_ALIGNMENT).next_multiple_of(SLAB_ALIGNMENT);
        let layout = Layout::from_size_align(alloc_len, SLAB_ALIGNMENT).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("aligned slab allocation failed");
        Self { ptr, len, layout }
    }

    pub fn from_unaligned_bytes(bytes: &[u8]) -> Self {
        let mut slab = Self::zeroed(bytes.len());
        slab.as_bytes_mut().copy_from_slice(bytes);
        slab
    }

    pub fn from_serialized(
        bytes: &[u8],
        expected_mode: ModeTag,
        runtime_platform: Platform,
    ) -> Result<Self, DatabaseError> {
        let header_size = size_of::<DatabaseHeader>();
        if bytes.len() < header_size {
            return Err(DatabaseError::TruncatedBuffer);
        }
        let slab = Self::from_unaligned_bytes(bytes);
        let header = slab.header()?;
        if header.magic != DATABASE_MAGIC {
            return Err(DatabaseError::InvalidMagic);
        }
        if header.version != DATABASE_VERSION {
            return Err(DatabaseError::UnsupportedVersion(header.version));
        }
        if header.total_bytes as usize != bytes.len() {
            return Err(DatabaseError::TruncatedBuffer);
        }
        let actual_mode = ModeTag::from_raw(header.mode_raw as u8)
            .ok_or(DatabaseError::InvalidModeTag(header.mode_raw))?;
        if actual_mode != expected_mode {
            return Err(DatabaseError::ModeMismatch {
                expected: expected_mode,
                actual: actual_mode,
            });
        }
        let db_platform =
            Platform::decode(header.platform_raw).ok_or(DatabaseError::UnsupportedPlatform)?;
        if !db_platform.is_supported_on(runtime_platform) {
            return Err(DatabaseError::UnsupportedPlatform);
        }

        let mut hasher = Hasher::new();
        hasher.update(&slab.as_bytes()[header_size..]);
        if hasher.finalize() != header.crc32 {
            return Err(DatabaseError::ChecksumMismatch);
        }
        Ok(slab)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn header(&self) -> Result<&DatabaseHeader, DatabaseError> {
        let hdr_len = size_of::<DatabaseHeader>();
        if self.len < hdr_len {
            return Err(DatabaseError::TruncatedBuffer);
        }
        bytemuck::try_from_bytes(&self.as_bytes()[..hdr_len])
            .map_err(|_| DatabaseError::MisalignedAccess)
    }

    #[inline]
    pub fn get_pod<T: Pod>(&self, offset: Offset<T>) -> Result<&T, DatabaseError> {
        if offset.is_null() {
            return Err(DatabaseError::NullOffset);
        }
        let start = offset.raw_offset() as usize;
        let end = start
            .checked_add(size_of::<T>())
            .ok_or(DatabaseError::OutOfBoundsOffset)?;
        if end > self.len {
            return Err(DatabaseError::OutOfBoundsOffset);
        }
        bytemuck::try_from_bytes(&self.as_bytes()[start..end])
            .map_err(|_| DatabaseError::MisalignedAccess)
    }

    #[inline]
    pub fn get_slice<T: Pod>(&self, slice: SliceOffset<T>) -> Result<&[T], DatabaseError> {
        if slice.is_empty() {
            return Ok(&[]);
        }
        let byte_len = slice
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(DatabaseError::OutOfBoundsOffset)?;
        let start = slice.raw_offset() as usize;
        let end = start
            .checked_add(byte_len)
            .ok_or(DatabaseError::OutOfBoundsOffset)?;
        if end > self.len {
            return Err(DatabaseError::OutOfBoundsOffset);
        }
        bytemuck::try_cast_slice(&self.as_bytes()[start..end])
            .map_err(|_| DatabaseError::MisalignedAccess)
    }
}

impl Clone for AlignedSlab {
    fn clone(&self) -> Self {
        Self::from_unaligned_bytes(self.as_bytes())
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

pub struct BytecodeBuilder {
    mode: ModeTag,
    platform: Platform,
    literal_backend: LiteralBackend,
    automaton_backend: AutomatonBackend,
    compact_mphf: bool,
    buf: Vec<u8>,
}

impl BytecodeBuilder {
    pub fn new(mode: ModeTag, platform: Platform) -> Self {
        Self::new_with_backends(mode, platform, LiteralBackend::Auto, AutomatonBackend::Auto)
    }

    pub fn new_with_backend(
        mode: ModeTag,
        platform: Platform,
        literal_backend: LiteralBackend,
    ) -> Self {
        Self::new_with_backends(mode, platform, literal_backend, AutomatonBackend::Auto)
    }

    pub fn new_with_backends(
        mode: ModeTag,
        platform: Platform,
        literal_backend: LiteralBackend,
        automaton_backend: AutomatonBackend,
    ) -> Self {
        assert_eq!(size_of::<DatabaseHeader>(), SLAB_ALIGNMENT);
        Self {
            mode,
            platform,
            literal_backend,
            automaton_backend,
            compact_mphf: false,
            buf: vec![0u8; size_of::<DatabaseHeader>()],
        }
    }

    #[inline]
    pub const fn with_compact_mphf(mut self, enable: bool) -> Self {
        self.compact_mphf = enable;
        self
    }

    #[inline]
    pub const fn compact_mphf(&self) -> bool {
        self.compact_mphf
    }

    #[inline]
    pub const fn literal_backend(&self) -> LiteralBackend {
        self.literal_backend
    }

    #[inline]
    pub const fn automaton_backend(&self) -> AutomatonBackend {
        self.automaton_backend
    }

    #[inline]
    pub const fn mode(&self) -> ModeTag {
        self.mode
    }

    #[inline]
    pub const fn platform(&self) -> Platform {
        self.platform
    }

    pub fn align_to(&mut self, align: usize) {
        assert!(align.is_power_of_two() && align <= SLAB_ALIGNMENT);
        let next = self.buf.len().next_multiple_of(align);
        self.buf.resize(next, 0);
    }

    pub fn push_pod<T: Pod>(&mut self, value: &T) -> Offset<T> {
        self.align_to(align_of::<T>());
        let offset = u32::try_from(self.buf.len()).expect("bytecode exceeds 4 GiB");
        self.buf.extend_from_slice(bytemuck::bytes_of(value));
        Offset::from_raw(offset)
    }

    pub fn read_pod<T: Pod>(&self, offset: Offset<T>) -> T {
        let start = offset.raw_offset() as usize;
        let end = start + size_of::<T>();
        bytemuck::pod_read_unaligned(&self.buf[start..end])
    }

    pub fn peek_pod<T: Pod>(&self, offset: Offset<T>) -> &T {
        let start = offset.raw_offset() as usize;
        let end = start + size_of::<T>();
        bytemuck::from_bytes(&self.buf[start..end])
    }

    pub fn push_slice<T: Pod>(&mut self, slice: &[T]) -> SliceOffset<T> {
        if slice.is_empty() {
            return SliceOffset::empty();
        }
        self.align_to(align_of::<T>());
        let offset = u32::try_from(self.buf.len()).expect("bytecode exceeds 4 GiB");
        let len = u32::try_from(slice.len()).expect("slice length exceeds u32");
        self.buf.extend_from_slice(bytemuck::cast_slice(slice));
        SliceOffset::new(offset, len)
    }

    pub fn push_aligned_bytes(&mut self, align: usize, bytes: &[u8]) -> SliceOffset<u8> {
        if bytes.is_empty() {
            return SliceOffset::empty();
        }
        self.align_to(align);
        let offset = u32::try_from(self.buf.len()).expect("bytecode exceeds 4 GiB");
        let len = u32::try_from(bytes.len()).expect("bytes length exceeds u32");
        self.buf.extend_from_slice(bytes);
        SliceOffset::new(offset, len)
    }

    pub fn finish(mut self, root_offset: u32) -> AlignedSlab {
        self.align_to(SLAB_ALIGNMENT);
        let total_bytes = u32::try_from(self.buf.len()).expect("bytecode exceeds 4 GiB");
        let header_size = size_of::<DatabaseHeader>();
        let mut hasher = Hasher::new();
        hasher.update(&self.buf[header_size..]);
        let crc32 = hasher.finalize();

        let header = DatabaseHeader {
            magic: DATABASE_MAGIC,
            version: DATABASE_VERSION,
            mode_raw: self.mode as u32,
            platform_raw: self.platform.encode(),
            total_bytes,
            root_offset,
            crc32,
            reserved: [0; 9],
        };
        self.buf[..header_size].copy_from_slice(bytemuck::bytes_of(&header));
        AlignedSlab::from_unaligned_bytes(&self.buf)
    }
}
