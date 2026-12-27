const MAX_LEVELS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmBitLayout {
    bit_count: u32,
    level_count: usize,
    level_word_offsets: [usize; MAX_LEVELS],
    level_word_lens: [usize; MAX_LEVELS],
    total_words: usize,
}

impl MmBitLayout {
    pub const fn new(bit_count: u32) -> Self {
        if bit_count == 0 {
            return Self {
                bit_count: 0,
                level_count: 0,
                level_word_offsets: [0; MAX_LEVELS],
                level_word_lens: [0; MAX_LEVELS],
                total_words: 0,
            };
        }

        let mut leaf_sizes = [0usize; MAX_LEVELS];
        let mut n = bit_count as usize;
        let mut count = 0usize;
        loop {
            let words = n.div_ceil(64);
            leaf_sizes[count] = words;
            count += 1;
            if words <= 1 {
                break;
            }
            n = words;
        }

        let mut level_word_offsets = [0usize; MAX_LEVELS];
        let mut level_word_lens = [0usize; MAX_LEVELS];
        let mut cur_offset = 0usize;
        let mut lvl = 0usize;
        while lvl < count {
            let src_idx = count - 1 - lvl;
            level_word_offsets[lvl] = cur_offset;
            level_word_lens[lvl] = leaf_sizes[src_idx];
            cur_offset += leaf_sizes[src_idx];
            lvl += 1;
        }

        Self {
            bit_count,
            level_count: count,
            level_word_offsets,
            level_word_lens,
            total_words: cur_offset,
        }
    }

    #[inline]
    pub const fn bit_count(&self) -> u32 {
        self.bit_count
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.total_words * 8
    }
}

#[inline]
fn read_u64(buf: &[u8], word_index: usize) -> u64 {
    let base = word_index * 8;
    u64::from_le_bytes(buf[base..base + 8].try_into().unwrap())
}

#[inline]
fn write_u64(buf: &mut [u8], word_index: usize, val: u64) {
    let base = word_index * 8;
    buf[base..base + 8].copy_from_slice(&val.to_le_bytes());
}

#[derive(Clone, Copy)]
pub struct MmBitView<'a> {
    layout: MmBitLayout,
    bytes: &'a [u8],
}

impl<'a> MmBitView<'a> {
    pub fn new(layout: MmBitLayout, bytes: &'a [u8]) -> Self {
        assert!(bytes.len() >= layout.byte_len());
        Self { layout, bytes }
    }

    #[inline]
    pub fn any(&self) -> bool {
        if self.layout.level_count == 0 {
            return false;
        }
        read_u64(self.bytes, 0) != 0
    }

    #[inline]
    pub fn contains(&self, key: u32) -> bool {
        let levels = self.layout.level_count;
        if key >= self.layout.bit_count || levels == 0 {
            return false;
        }
        let k = key as usize;
        for lvl in 0..levels {
            let shift = (levels - 1 - lvl) * 6;
            let idx = k >> shift;
            let word_pos = idx >> 6;
            let bit_mask = 1u64 << (idx & 63);
            let word = read_u64(self.bytes, self.layout.level_word_offsets[lvl] + word_pos);
            if (word & bit_mask) == 0 {
                return false;
            }
        }
        true
    }

    pub fn iter_ones(&self) -> MmBitIter<'a> {
        let mut stack_words = [0u64; MAX_LEVELS];
        let mut stack_indices = [0usize; MAX_LEVELS];
        let active = if self.layout.level_count > 0 {
            let root = read_u64(self.bytes, 0);
            stack_words[0] = root;
            stack_indices[0] = 0;
            root != 0
        } else {
            false
        };
        MmBitIter {
            view: *self,
            stack_words,
            stack_indices,
            depth: 0,
            active,
        }
    }
}

pub struct MmBitIter<'a> {
    view: MmBitView<'a>,
    stack_words: [u64; MAX_LEVELS],
    stack_indices: [usize; MAX_LEVELS],
    depth: usize,
    active: bool,
}

impl<'a> Iterator for MmBitIter<'a> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        if !self.active {
            return None;
        }
        let last_lvl = self.view.layout.level_count - 1;
        loop {
            let w = self.stack_words[self.depth];
            if w == 0 {
                if self.depth == 0 {
                    self.active = false;
                    return None;
                }
                self.depth -= 1;
                continue;
            }
            let bit = w.trailing_zeros() as usize;
            self.stack_words[self.depth] = w & (w - 1);
            let child_idx = (self.stack_indices[self.depth] << 6) + bit;
            if self.depth == last_lvl {
                return Some(child_idx as u32);
            }
            let next_depth = self.depth + 1;
            let word_offset = self.view.layout.level_word_offsets[next_depth] + child_idx;
            self.stack_indices[next_depth] = child_idx;
            self.stack_words[next_depth] = read_u64(self.view.bytes, word_offset);
            self.depth = next_depth;
        }
    }
}

pub struct MmBitMut<'a> {
    layout: MmBitLayout,
    bytes: &'a mut [u8],
}

impl<'a> MmBitMut<'a> {
    pub fn new(layout: MmBitLayout, bytes: &'a mut [u8]) -> Self {
        assert!(bytes.len() >= layout.byte_len());
        Self { layout, bytes }
    }

    pub fn as_view(&self) -> MmBitView<'_> {
        MmBitView {
            layout: self.layout,
            bytes: self.bytes,
        }
    }

    #[inline]
    pub fn any(&self) -> bool {
        self.as_view().any()
    }

    #[inline]
    pub fn contains(&self, key: u32) -> bool {
        self.as_view().contains(key)
    }

    pub fn clear_all(&mut self) {
        if self.layout.level_count == 0 {
            return;
        }
        write_u64(self.bytes, 0, 0);
    }

    pub fn set(&mut self, key: u32) {
        assert!(key < self.layout.bit_count);
        let levels = self.layout.level_count;
        let mut word_indices = [0usize; MAX_LEVELS];
        let mut bit_masks = [0u64; MAX_LEVELS];
        let mut idx = key as usize;
        for lvl in (0..levels).rev() {
            let word_pos = idx >> 6;
            word_indices[lvl] = word_pos;
            bit_masks[lvl] = 1u64 << (idx & 63);
            idx = word_pos;
        }

        let mut parent_was_active = true;
        for lvl in 0..levels {
            let abs_word = self.layout.level_word_offsets[lvl] + word_indices[lvl];
            if !parent_was_active {
                write_u64(self.bytes, abs_word, bit_masks[lvl]);
                parent_was_active = false;
            } else {
                let prev = read_u64(self.bytes, abs_word);
                parent_was_active = (prev & bit_masks[lvl]) != 0;
                if !parent_was_active {
                    write_u64(self.bytes, abs_word, prev | bit_masks[lvl]);
                }
            }
        }
    }

    pub fn unset(&mut self, key: u32) -> bool {
        if !self.contains(key) {
            return false;
        }
        let mut idx = key as usize;
        for lvl in (0..self.layout.level_count).rev() {
            let word_pos = idx >> 6;
            let bit_mask = 1u64 << (idx & 63);
            let abs_word = self.layout.level_word_offsets[lvl] + word_pos;
            let updated = read_u64(self.bytes, abs_word) & !bit_mask;
            write_u64(self.bytes, abs_word, updated);
            if updated != 0 {
                break;
            }
            idx = word_pos;
        }
        true
    }
}
