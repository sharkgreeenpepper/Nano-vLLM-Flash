use std::collections::{HashMap, HashSet, VecDeque};
use xxhash_rust::xxh64::Xxh64;

use crate::sequence::Sequence;

#[derive(Debug, Clone)]
pub struct Block {
    pub block_id: usize,
    pub ref_count: usize,
    pub hash: Option<u64>,
    pub token_ids: Vec<u32>,
}

impl Block {
    pub fn new(block_id: usize) -> Self {
        Self {
            block_id,
            ref_count: 0,
            hash: None,
            token_ids: Vec::new(),
        }
    }

    pub fn update(&mut self, hash: u64, token_ids: &[u32]) {
        self.hash = Some(hash);
        self.token_ids.clear();
        self.token_ids.extend_from_slice(token_ids);
    }

    pub fn reset(&mut self) {
        self.ref_count = 1;
        self.hash = None;
        self.token_ids.clear();
    }
}

pub struct BlockManager {
    pub block_size: usize,
    pub blocks: Vec<Block>,
    pub hash_to_block_id: HashMap<u64, usize>,
    pub free_block_ids: VecDeque<usize>,
    pub used_block_ids: HashSet<usize>,
}

impl BlockManager {
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        let blocks = (0..num_blocks).map(Block::new).collect();
        let free_block_ids = (0..num_blocks).collect();
        Self {
            block_size,
            blocks,
            hash_to_block_id: HashMap::with_capacity(num_blocks),
            free_block_ids,
            used_block_ids: HashSet::with_capacity(num_blocks),
        }
    }

    /// Chained xxHash64 matching Python `BlockManager.compute_hash` (int64 LE token bytes).
    pub fn compute_hash(token_ids: &[u32], prefix: Option<u64>) -> u64 {
        let mut hasher = Xxh64::new(0);
        if let Some(p) = prefix {
            hasher.update(&p.to_le_bytes());
        }
        for &tok in token_ids {
            hasher.update(&(tok as i64).to_le_bytes());
        }
        hasher.digest()
    }

    fn allocate_block(&mut self) -> usize {
        let block_id = self
            .free_block_ids
            .pop_front()
            .expect("No free KV blocks available");
        let block = &mut self.blocks[block_id];
        assert_eq!(block.ref_count, 0);
        if let Some(h) = block.hash {
            if self.hash_to_block_id.get(&h) == Some(&block_id) {
                self.hash_to_block_id.remove(&h);
            }
        }
        block.reset();
        self.used_block_ids.insert(block_id);
        block_id
    }

    fn deallocate_block(&mut self, block_id: usize) {
        assert_eq!(self.blocks[block_id].ref_count, 0);
        self.used_block_ids.remove(&block_id);
        self.free_block_ids.push_back(block_id);
    }

    /// Return (num_cached_blocks, num_new_free_blocks_needed) for the planned prefill.
    pub fn allocation_requirement(
        &self,
        seq: &Sequence,
        num_tokens: Option<usize>,
    ) -> (usize, usize) {
        let mut h: Option<u64> = None;
        let mut num_cached_blocks = 0usize;
        let mut num_shared_blocks = 0usize;
        // Last block is always recomputed for logits (range 0..num_blocks - 1).
        for i in 0..seq.num_blocks().saturating_sub(1) {
            let token_ids = seq.block(i);
            let next_h = Self::compute_hash(token_ids, h);
            h = Some(next_h);
            match self.hash_to_block_id.get(&next_h).copied() {
                Some(block_id) if self.blocks[block_id].token_ids.as_slice() == token_ids => {
                    num_cached_blocks += 1;
                    if self.used_block_ids.contains(&block_id) {
                        num_shared_blocks += 1;
                    }
                }
                _ => break,
            }
        }
        let num_reserved_tokens = match num_tokens {
            Some(n) => seq.len().min(num_cached_blocks * self.block_size + n),
            None => seq.len(),
        };
        let num_blocks = num_reserved_tokens.div_ceil(self.block_size);
        (num_cached_blocks, num_blocks - num_shared_blocks)
    }

    pub fn can_allocate(&self, seq: &Sequence, num_tokens: Option<usize>) -> Option<usize> {
        let (num_cached_blocks, num_new_blocks) = self.allocation_requirement(seq, num_tokens);
        if self.free_block_ids.len() < num_new_blocks {
            None
        } else {
            Some(num_cached_blocks)
        }
    }

    pub fn allocate(
        &mut self,
        seq: &mut Sequence,
        num_cached_blocks: usize,
        num_tokens: Option<usize>,
    ) {
        assert!(seq.block_table.is_empty());
        let mut h: Option<u64> = None;
        for i in 0..num_cached_blocks {
            let token_ids = seq.block(i);
            let next_h = Self::compute_hash(token_ids, h);
            h = Some(next_h);
            let block_id = self.hash_to_block_id[&next_h];
            if self.used_block_ids.contains(&block_id) {
                self.blocks[block_id].ref_count += 1;
            } else {
                self.blocks[block_id].ref_count = 1;
                if let Some(pos) = self.free_block_ids.iter().position(|&id| id == block_id) {
                    self.free_block_ids.remove(pos);
                }
                self.used_block_ids.insert(block_id);
            }
            seq.block_table.push(block_id);
        }
        seq.num_cached_tokens = num_cached_blocks * self.block_size;
        let remaining_tokens = seq.len() - seq.num_cached_tokens;
        let reserve_tokens = match num_tokens {
            Some(n) => n.min(remaining_tokens),
            None => remaining_tokens,
        };
        self.reserve(seq, reserve_tokens);
    }

    pub fn blocks_needed(&self, seq: &Sequence, num_tokens: usize) -> usize {
        let total = seq.num_cached_tokens + num_tokens;
        let num_blocks = total.div_ceil(self.block_size);
        num_blocks.saturating_sub(seq.block_table.len())
    }

    /// Reserve a chunk's writable blocks without advancing cached progress.
    pub fn reserve(&mut self, seq: &mut Sequence, num_tokens: usize) {
        let needed = self.blocks_needed(seq, num_tokens);
        for _ in 0..needed {
            let bid = self.allocate_block();
            seq.block_table.push(bid);
        }
    }

    pub fn deallocate(&mut self, seq: &mut Sequence) {
        for &block_id in seq.block_table.iter().rev() {
            let block = &mut self.blocks[block_id];
            block.ref_count -= 1;
            if block.ref_count == 0 {
                self.deallocate_block(block_id);
            }
        }
        seq.num_cached_tokens = 0;
        seq.block_table.clear();
    }

    pub fn can_append(&self, seq: &Sequence) -> bool {
        let needs_new_block = (seq.len() % self.block_size) == 1;
        self.free_block_ids.len() >= usize::from(needs_new_block)
    }

    pub fn may_append(&mut self, seq: &mut Sequence) {
        if (seq.len() % self.block_size) == 1 {
            let bid = self.allocate_block();
            seq.block_table.push(bid);
        }
    }

    pub fn hash_blocks(&mut self, seq: &Sequence) {
        let start = seq.num_cached_tokens / self.block_size;
        let end = (seq.num_cached_tokens + seq.num_scheduled_tokens) / self.block_size;
        if start == end {
            return;
        }
        let mut h = if start > 0 {
            self.blocks[seq.block_table[start - 1]].hash
        } else {
            None
        };
        for i in start..end {
            let block_id = seq.block_table[i];
            let token_ids = seq.block(i);
            let next_h = Self::compute_hash(token_ids, h);
            h = Some(next_h);
            self.blocks[block_id].update(next_h, token_ids);
            self.hash_to_block_id.insert(next_h, block_id);
        }
    }
}
