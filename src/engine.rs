//! What a generation loop needs from a model, whichever backend runs it.
use crate::model::{LlmModel, ModelArch};
use crate::profiler::RunStats;
use crate::tokenizer::Tokenizer;

pub trait Engine {
    /// Append `tokens` at `pos()`. With `is_decode` every row gets logits, otherwise only the last.
    /// Returns the argmax of the last row when `greedy_only` lets the backend skip the logits copy.
    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        greedy_only: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String>;
    fn argmax_row(&self, row: usize) -> u32;
    fn logits_row_mut(&mut self, row: usize) -> &mut [f32];
    /// Forget every position from `new_pos` on.
    fn rollback_kv(&mut self, new_pos: usize);
    fn reset_cache(&mut self) -> Result<(), String>;
    fn pos(&self) -> usize;
    fn max_seq(&self) -> usize;
    fn max_batch(&self) -> usize;
    fn tokenizer(&self) -> &Tokenizer;
    fn update_peak_mem(&self, stats: &mut RunStats);

    /// Recurrent state that `rollback_kv` cannot rewind (LFM2 short convolutions).
    fn recurrent_snapshot(&self) -> Result<Option<Vec<Vec<u8>>>, String> {
        Ok(None)
    }
    fn restore_recurrent(&self, _snapshot: &[Vec<u8>]) -> Result<(), String> {
        Ok(())
    }
    /// True when dropping a suffix with `rollback_kv` alone restores the exact earlier state.
    fn can_rewind(&self) -> bool {
        true
    }

    /// Conversations the engine holds at once. Every method above works on the one in use.
    fn slots(&self) -> usize {
        1
    }
    fn use_slot(&mut self, _slot: usize) {}
    /// One more token for each of several slots; row `i` gets the logits of `next[i]`.
    fn forward_slots(&mut self, _next: &[(usize, u32)], _stats: &mut RunStats) -> Result<(), String> {
        Err("this backend has one slot".into())
    }

    /// True when reading a prompt of `total` tokens from the start beats keeping the first `keep`.
    fn rather_restart(&mut self, _keep: usize, _total: usize) -> bool {
        false
    }

    /// Keys and values of the first `n` positions, or `None` if the backend cannot copy them.
    fn save_kv(&self, _n: usize) -> Option<Vec<u8>> {
        None
    }
    /// Takes back the first `keep` of the `n` positions that `save_kv` returned.
    fn load_kv(&mut self, _saved: &[u8], _n: usize, _keep: usize) {}
    /// Size of what `save_kv(n)` returns.
    fn kv_bytes(&self, _n: usize) -> usize {
        0
    }
}

impl Engine for LlmModel {
    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        greedy_only: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        LlmModel::forward_tokens(self, tokens, is_decode, greedy_only, stats)
    }
    fn argmax_row(&self, row: usize) -> u32 {
        LlmModel::argmax_row(self, row)
    }
    fn logits_row_mut(&mut self, row: usize) -> &mut [f32] {
        LlmModel::logits_row_mut(self, row)
    }
    fn rollback_kv(&mut self, new_pos: usize) {
        LlmModel::rollback_kv(self, new_pos)
    }
    fn reset_cache(&mut self) -> Result<(), String> {
        LlmModel::reset_cache(self)
    }
    fn pos(&self) -> usize {
        self.kv.pos
    }
    fn max_seq(&self) -> usize {
        self.kv.max_seq
    }
    fn max_batch(&self) -> usize {
        self.scratch.max_batch
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn update_peak_mem(&self, stats: &mut RunStats) {
        LlmModel::update_peak_mem(self, stats)
    }
    fn recurrent_snapshot(&self) -> Result<Option<Vec<Vec<u8>>>, String> {
        if self.cfg.arch == ModelArch::Lfm2Moe {
            self.snapshot_conv_states().map(Some)
        } else {
            Ok(None)
        }
    }
    fn restore_recurrent(&self, snapshot: &[Vec<u8>]) -> Result<(), String> {
        self.restore_conv_states(snapshot)
    }
    fn can_rewind(&self) -> bool {
        self.cfg.arch != ModelArch::Lfm2Moe
    }
}
