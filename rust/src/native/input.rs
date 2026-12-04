//! Host-side layout shared with the embedding, attention and readout kernels.
use super::{Picture, MAX, MAX_LOGITS};

pub(super) const VOCAB: u32 = 128_000;

/// Tokens carry a question number (zero for shared state). Each read selects
/// a hidden row and either a vocabulary ID or a complemented local state row.
#[derive(Default)]
pub struct Sequence {
    pub pictures: Vec<(usize, std::sync::Arc<Picture>)>,
    pub tokens: Vec<[u32; 2]>,
    pub reads: Vec<[u32; 2]>,
}

// One count, four words per padded token and a pair per requested logit.
pub(super) const fn words(rows: usize, reads: usize) -> usize {
    1 + 4 * rows + 2 * reads
}

pub(super) struct Input {
    pub rows: usize,
    pub reads: usize,
    pub words: Vec<u32>,
    pub has_images: bool,
}

impl Input {
    pub fn pack(seqs: &[&Sequence]) -> Self {
        let len: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        let count: usize = seqs.iter().map(|s| s.reads.len()).sum();
        assert!((1..=MAX).contains(&len) && (1..=MAX_LOGITS).contains(&count));
        let m = if len < 512 {
            len.next_multiple_of(16).max(48)
        } else {
            len.next_multiple_of(128)
        };
        let mut input = Vec::with_capacity(words(m, count));
        input.push(count as u32);
        let mut start = 0;
        for seq in seqs {
            let end = start + seq.tokens.len() as u32;
            for &[id, group] in &seq.tokens {
                assert!(id < VOCAB);
                input.extend([id, start, end, group]);
            }
            start = end;
        }
        for _ in len..m {
            input.extend([0, len as u32, m as u32, 0]);
        }
        start = 0;
        for seq in seqs {
            for &[row, id] in &seq.reads {
                assert!((row as usize) < seq.tokens.len());
                let target = if id < VOCAB {
                    id
                } else {
                    let local = !id;
                    assert!((local as usize) < seq.tokens.len());
                    !(start + local)
                };
                input.extend([start + row, target]);
            }
            start += seq.tokens.len() as u32;
        }

        Self {
            rows: m,
            reads: count,
            words: input,
            has_images: seqs.iter().any(|s| !s.pictures.is_empty()),
        }
    }
}
