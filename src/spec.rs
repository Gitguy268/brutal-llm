// Changed for brutal-llm in 2026; see NOTICE.
use std::time::Instant;

use crate::engine::Engine;
use crate::profiler::{RunStats, dur_s};
use crate::reflex::{AdaptiveK, Input, MAX_K, Outcome, Route};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    None,
    Ngram { n: usize, k: usize },
    Draft { k: usize },
    Mtp { k: usize },
    DFlash2 { k: usize },
    /// Draft depth picked every round from measured cost and acceptance (`reflex.rs`).
    Auto,
}

/// A mode plus what `Auto` has learned; keep one per loaded model so later requests start tuned.
pub struct Speculator {
    pub mode: SpecMode,
    policy: AdaptiveK,
}

impl Speculator {
    pub fn new(mode: SpecMode, has_draft_model: bool) -> Self {
        Self { mode, policy: AdaptiveK::new(has_draft_model) }
    }
}

/// Greedy tokens from the draft model, after bringing its cache level with the target's.
#[allow(clippy::too_many_arguments)]
fn draft_tokens(
    d: &mut dyn Engine,
    target: &dyn Engine,
    kv_offset: usize,
    history: &[u32],
    cur_tok: u32,
    cap: usize,
    sampler: &mut Sampler,
) -> Result<Vec<u32>, String> {
    let mut props = Vec::with_capacity(cap);
    let mut d_stats = RunStats::default();
    let target_sync_pos = target.pos() + kv_offset;
    if d.pos() > target_sync_pos {
        d.rollback_kv(target_sync_pos);
    }
    while d.pos() < target_sync_pos {
        let from = d.pos() - kv_offset;
        let to = (from + d.max_batch()).min(target.pos());
        d.forward_tokens(&history[from..to], false, true, &mut d_stats)?;
    }
    let mut dt = cur_tok;
    for _ in 0..cap {
        if d.pos() + 1 >= d.max_seq() {
            break;
        }
        let (next_d, _) = d.forward_tokens(&[dt], true, true, &mut d_stats)?;
        let nt = next_d.unwrap_or_else(|| sampler.sample(d.logits_row_mut(0), history));
        props.push(nt);
        dt = nt;
        if target.tokenizer().is_stop(nt) {
            break;
        }
    }
    Ok(props)
}

/// Zero-VRAM Multi-Order Prompt & Suffix N-Gram Lookup Speculator
/// Tries exact 4-gram -> 3-gram -> 2-gram (longest match first for highest acceptance rate!).
pub fn propose_ngram(history: &[u32], n: usize, k: usize) -> Vec<u32> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut try_n = n.max(4);
    while try_n >= 2 {
        if history.len() > try_n + 1 {
            let needle = &history[history.len() - try_n..];
            let end_search = history.len() - try_n - 1;
            let lim_k = if try_n >= 3 { k } else { k.min(2) };
            for pos in (0..=end_search).rev() {
                if &history[pos..pos + try_n] == needle {
                    let avail = (history.len() - (pos + try_n)).min(lim_k);
                    if avail > 0 {
                        return history[pos + try_n..pos + try_n + avail].to_vec();
                    }
                }
            }
        }
        if try_n <= 2 {
            break;
        }
        try_n -= 1;
    }
    Vec::new()
}

/// Unified high-throughput generation loop supporting:
/// - Standard autoregressive decode (with zero-copy GPU argmax fast path for greedy!)
/// - N-Gram prompt/suffix speculative decoding (zero extra VRAM, works on ANY model!)
/// - VRAM-pinned Draft-Model speculative decoding (e.g., Qwen3-0.6B drafting for Qwen3-30B-A3B!)
pub fn generate(
    target: &mut dyn Engine,
    draft: Option<&mut dyn Engine>,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampler: &mut Sampler,
    spec: &mut Speculator,
    on_token: impl FnMut(u32, &Tokenizer) -> bool,
) -> Result<(Vec<u32>, RunStats), String> {
    let mut history = Vec::new();
    generate_incremental(
        target,
        draft,
        prompt_tokens,
        &mut history,
        true,
        max_new_tokens,
        sampler,
        spec,
        on_token,
    )
}

/// `on_token` returns false to stop early.
///
/// Incremental generation loop: when `reset_kv == false`, preserves existing KV cache & ShortConv
/// state for instant multi-turn interactive chat while keeping Tier 0 VRAM experts 100% hot!
#[allow(clippy::too_many_arguments)]
pub fn generate_incremental(
    target: &mut dyn Engine,
    mut draft: Option<&mut dyn Engine>,
    prompt_tokens: &[u32],
    history: &mut Vec<u32>,
    reset_kv: bool,
    max_new_tokens: usize,
    sampler: &mut Sampler,
    spec: &mut Speculator,
    mut on_token: impl FnMut(u32, &Tokenizer) -> bool,
) -> Result<(Vec<u32>, RunStats), String> {
    let mut stats = RunStats::default();
    if prompt_tokens.is_empty() {
        return Err("Prompt tokenized to 0 tokens".into());
    }

    if reset_kv {
        target.reset_cache()?;
        if let Some(d) = draft.as_mut() {
            d.reset_cache()?;
        }
        history.clear();
    }

    // 1. Prompt Prefill (batched in chunks up to max_batch)
    let t_prompt = Instant::now();
    let max_b = target.max_batch();
    let greedy_fast = sampler.cfg.temperature <= 1e-6 && sampler.cfg.repeat_penalty <= 1.0001;
    let mut first_tok: u32 = 0;

    // Include prompt tokens in history BEFORE sampling first_tok so repeat_penalty sees prompt tokens consistently!
    history.extend_from_slice(prompt_tokens);

    let mut idx = 0;
    while idx < prompt_tokens.len() {
        let end = (idx + max_b).min(prompt_tokens.len());
        let chunk = &prompt_tokens[idx..end];
        let is_last_chunk = end == prompt_tokens.len();
        let (gpu_arg, _) = target.forward_tokens(chunk, false, greedy_fast && is_last_chunk, &mut stats)?;
        if is_last_chunk {
            first_tok = if let Some(t) = gpu_arg {
                t
            } else {
                let logits = target.logits_row_mut(0);
                sampler.sample(logits, history)
            };
        }
        idx = end;
    }

    // Prefill draft model if provided (auto-align thinking draft with non-thinking target!)
    let mut draft_kv_offset: usize = 0;
    if let Some(d) = draft.as_mut() {
        let mut d_prompt = prompt_tokens.to_vec();
        if d.tokenizer().has_think_template && !target.tokenizer().has_think_template {
            let extra = d.tokenizer().encode("<think>\n\n</think>\n\n", Some(false));
            draft_kv_offset = extra.len();
            d_prompt.extend_from_slice(&extra);
        }
        let mut d_stats = RunStats::default();
        let d_max_b = d.max_batch();
        let mut di = 0;
        while di < d_prompt.len() {
            let end = (di + d_max_b).min(d_prompt.len());
            let _ = d.forward_tokens(&d_prompt[di..end], false, true, &mut d_stats)?;
            di = end;
        }
    }

    let prompt_dt = dur_s(t_prompt.elapsed());
    stats.prompt_tokens = prompt_tokens.len();
    stats.prompt_time_s = prompt_dt;
    stats.ttft_ms = prompt_dt * 1000.0;

    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens.min(target.max_seq()));
    spec.policy.begin_request();

    if max_new_tokens == 0 {
        target.update_peak_mem(&mut stats);
        return Ok((generated, stats));
    }

    // Emit first generated token from prompt eval
    history.push(first_tok);
    generated.push(first_tok);
    let go = on_token(first_tok, target.tokenizer());
    if !go || target.tokenizer().is_stop(first_tok) || generated.len() >= max_new_tokens {
        target.update_peak_mem(&mut stats);
        return Ok((generated, stats));
    }

    // 2. Autoregressive / Speculative Decode Loop
    let t_decode = Instant::now();
    let mut cur_tok = first_tok;
    let mut first5_recorded = false;
    let mut t_steady_start = t_decode;
    let mut steady_start_toks = 0usize;

    while generated.len() < max_new_tokens {
        let rem = max_new_tokens - generated.len();
        if target.pos() + 2 >= target.max_seq() {
            break;
        }

        // Propose draft tokens if speculation is enabled
        let t_round = Instant::now();
        // A verify batch holds the current token plus the drafts and must fit the context.
        let room = (rem - 1).min(target.max_batch() - 1).min(target.max_seq() - target.pos() - 2);
        let mut route = Route::Model;
        let proposed: Vec<u32> = match spec.mode {
            SpecMode::None | SpecMode::Mtp { .. } | SpecMode::DFlash2 { .. } => Vec::new(),
            SpecMode::Ngram { n, k } => propose_ngram(history, n, k.min(room)),
            SpecMode::Draft { k } => match draft.as_mut() {
                Some(d) => {
                    let t_d = Instant::now();
                    let p = draft_tokens(&mut **d, &*target, draft_kv_offset, history, cur_tok, k.min(room), sampler)?;
                    stats.t_spec_draft_s += dur_s(t_d.elapsed());
                    p
                }
                None => Vec::new(),
            },
            SpecMode::Auto => {
                let mut copy = propose_ngram(history, 3, MAX_K.min(room));
                // Without a draft model, n-gram lookup is the main drafter.
                let (max_k, copy_len) = if draft.is_some() { (MAX_K.min(room), copy.len()) } else { (copy.len(), 0) };
                let c = spec.policy.decide(&Input { max_k, base_k: 4, copy_len, max_drafts: room });
                route = c.route;
                match draft.as_mut() {
                    Some(d) if c.route == Route::Model => {
                        let t_d = Instant::now();
                        let p = draft_tokens(&mut **d, &*target, draft_kv_offset, history, cur_tok, c.k.min(room), sampler)?;
                        stats.t_spec_draft_s += dur_s(t_d.elapsed());
                        p
                    }
                    _ => {
                        copy.truncate(c.k);
                        copy
                    }
                }
            }
        };
        let emitted_before = generated.len();

        if proposed.is_empty() {
            // Standard single-token decode step (with GPU argmax fast path!)
            let (gpu_arg, _) = target.forward_tokens(&[cur_tok], true, greedy_fast, &mut stats)?;
            let next_tok = if let Some(t) = gpu_arg {
                t
            } else {
                let logits = target.logits_row_mut(0);
                sampler.sample(logits, history)
            };
            cur_tok = next_tok;
            history.push(next_tok);
            generated.push(next_tok);
            stats.decode_tokens += 1;
            if !first5_recorded && stats.decode_tokens >= 5 {
                stats.first5_tokens = stats.decode_tokens;
                stats.first5_time_s = dur_s(t_decode.elapsed());
                t_steady_start = Instant::now();
                steady_start_toks = stats.decode_tokens;
                first5_recorded = true;
            }
            let go = on_token(next_tok, target.tokenizer());
            if spec.mode == SpecMode::Auto {
                let round_ms = dur_s(t_round.elapsed()) as f32 * 1e3;
                spec.policy.observe(&Outcome { route: Route::Mono, offered: 0, matched: 0, emitted: 1, round_ms });
            }
            if !go || target.tokenizer().is_stop(next_tok) {
                break;
            }
        } else {
            // Batched Speculative Verification Step:
            // Feed `[cur_tok, proposed[0], ..., proposed[m-1]]` in ONE batched forward pass!
            let m = proposed.len();
            let kv_before = target.pos();
            let conv_snap = target.recurrent_snapshot()?;

            let mut batch_in = Vec::with_capacity(m + 1);
            batch_in.push(cur_tok);
            batch_in.extend_from_slice(&proposed);

            let (_, n_rows) = target.forward_tokens(&batch_in, true, greedy_fast, &mut stats)?;
            debug_assert_eq!(n_rows, m + 1);

            stats.spec_steps += 1;
            stats.spec_drafted += m as u64;

            // Lossless greedy / deterministic verification across all m+1 rows
            // (Uses 20-byte GPU argmax fast path when greedy_fast == true -> ZERO 3 MB logit D2H!)
            let mut accepted = 0usize;
            let mut final_next: Option<u32> = None;
            let mut stopped = false;

            for i in 0..m {
                let target_tok = if greedy_fast {
                    target.argmax_row(i)
                } else {
                    let logits = target.logits_row_mut(i);
                    sampler.sample(logits, history)
                };
                if target_tok == proposed[i] {
                    accepted += 1;
                    history.push(target_tok);
                    generated.push(target_tok);
                    stats.decode_tokens += 1;
                    let go = on_token(target_tok, target.tokenizer());
                    if !go || target.tokenizer().is_stop(target_tok) || generated.len() >= max_new_tokens {
                        stopped = true;
                        break;
                    }
                } else {
                    // Mismatch at position i: accept target's correction token and discard remaining draft!
                    final_next = Some(target_tok);
                    break;
                }
            }

            stats.spec_accepted += accepted as u64;

            if !stopped {
                let bonus_tok = if let Some(corr) = final_next {
                    corr
                } else {
                    // All `m` draft tokens accepted! Sample free bonus (m+1)-th token from row `m`!
                    if greedy_fast {
                        target.argmax_row(m)
                    } else {
                        let logits = target.logits_row_mut(m);
                        sampler.sample(logits, history)
                    }
                };

                // Roll back KV cache to exact accepted length: `kv_before + accepted + 1`
                // (Notice `cur_tok` was at `kv_before`, `proposed[0..accepted]` were at `kv_before+1..kv_before+accepted`)
                target.rollback_kv(kv_before + accepted + 1);

                // If LFM2 shortconv had a partial rejection, cleanly replay accepted tokens from conv snapshot
                if let Some(snap) = conv_snap {
                    if accepted < m {
                        target.restore_recurrent(&snap)?;
                        // Re-sync conv state for accepted prefix on next turn via lightweight step
                        let mut dummy = RunStats::default();
                        target.rollback_kv(kv_before);
                        let _ = target.forward_tokens(&batch_in[..accepted + 1], false, true, &mut dummy)?;
                    }
                }

                history.push(bonus_tok);
                generated.push(bonus_tok);
                stats.decode_tokens += 1;
                if !first5_recorded && stats.decode_tokens >= 5 {
                    stats.first5_tokens = stats.decode_tokens;
                    stats.first5_time_s = dur_s(t_decode.elapsed());
                    t_steady_start = Instant::now();
                    steady_start_toks = stats.decode_tokens;
                    first5_recorded = true;
                }
                cur_tok = bonus_tok;
                let go = on_token(bonus_tok, target.tokenizer());
                if spec.mode == SpecMode::Auto {
                    spec.policy.observe(&Outcome {
                        route,
                        offered: m,
                        matched: accepted,
                        emitted: generated.len() - emitted_before,
                        round_ms: dur_s(t_round.elapsed()) as f32 * 1e3,
                    });
                }
                if !go || target.tokenizer().is_stop(bonus_tok) {
                    break;
                }
            } else {
                target.rollback_kv(kv_before + accepted);
                break;
            }
        }
    }

    stats.decode_time_s = dur_s(t_decode.elapsed());
    if first5_recorded {
        stats.steady_tokens = stats.decode_tokens.saturating_sub(steady_start_toks);
        stats.steady_time_s = dur_s(t_steady_start.elapsed());
    } else {
        stats.first5_tokens = stats.decode_tokens;
        stats.first5_time_s = stats.decode_time_s;
    }
    target.update_peak_mem(&mut stats);
    Ok((generated, stats))
}
