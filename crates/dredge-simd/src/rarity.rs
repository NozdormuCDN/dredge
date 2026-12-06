pub static BYTE_RANK: [u8; 256] = [
    55, 52, 51, 50, 49, 48, 47, 46, 45, 195, 242, 44, 43, 210, 42, 41,
    40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25,
    255, 128, 164, 140, 120, 122, 136, 152, 175, 174, 144, 130, 200, 205, 215, 212,
    208, 206, 198, 190, 185, 182, 178, 176, 179, 180, 188, 168, 156, 184, 158, 126,
    118, 192, 154, 181, 172, 204, 162, 155, 165, 191, 102, 116, 177, 170, 186, 183,
    173, 88, 189, 194, 196, 160, 132, 148, 110, 138, 92, 142, 134, 143, 98, 197,
    96, 248, 199, 224, 222, 254, 202, 201, 220, 244, 104, 150, 232, 216, 240, 246,
    214, 90, 238, 236, 250, 218, 166, 187, 135, 193, 106, 146, 139, 147, 108, 24,
    60, 59, 58, 57, 56, 54, 53, 23, 22, 21, 20, 19, 18, 17, 16, 15,
    14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 61,
    62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 89, 91, 93, 94, 95, 97,
    99, 100, 101, 103, 105, 107, 109, 111, 112, 113, 114, 115, 117, 119, 121, 123,
    124, 125, 127, 129, 131, 133, 137, 141, 145, 149, 151, 153, 157, 159, 161, 163,
    167, 169, 171, 203, 110, 108, 106, 104, 102, 100, 98, 96, 94, 92, 90, 88,
    86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56,
];

#[inline]
pub fn byte_rank(b: u8, caseless: bool) -> u8 {
    if caseless && b.is_ascii_alphabetic() {
        BYTE_RANK[b.to_ascii_lowercase() as usize].max(BYTE_RANK[b.to_ascii_uppercase() as usize])
    } else {
        BYTE_RANK[b as usize]
    }
}

pub fn select_rare_pair(needle: &[u8], caseless: bool) -> (usize, usize) {
    assert!(needle.len() >= 2);
    let max_idx = needle.len().min(256);
    let mut rare1 = 0usize;
    let mut rank1 = byte_rank(needle[0], caseless);
    for (i, &b) in needle[..max_idx].iter().enumerate().skip(1) {
        let r = byte_rank(b, caseless);
        if r < rank1 {
            rare1 = i;
            rank1 = r;
        }
    }

    let mut rare2 = if rare1 == 0 { 1 } else { 0 };
    let mut rank2 = byte_rank(needle[rare2], caseless);
    let mut best_dist = rare1.abs_diff(rare2);
    for (i, &b) in needle[..max_idx].iter().enumerate() {
        if i == rare1 {
            continue;
        }
        let r = byte_rank(b, caseless);
        let dist = rare1.abs_diff(i);
        if r < rank2 || (r == rank2 && dist > best_dist) {
            rare2 = i;
            rank2 = r;
            best_dist = dist;
        }
    }

    if rare1 < rare2 {
        (rare1, rare2)
    } else {
        (rare2, rare1)
    }
}
