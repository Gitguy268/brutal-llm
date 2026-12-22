//! Self-tuning draft depth for speculative decoding.
//!
//! Ported to Rust from NeuralSplice (`layer-splice/native/splice-core/src/adaptive_k.zig`,
//! Copyright 2026 Joshua Warren, Apache-2.0). Changes: no saved state file, and drafters that
//! keep no state of their own (n-gram lookup) skip the catch-up accounting, and plain steps are
//! measured on purpose, because here nothing else would price them. The probe interval also grows
//! after a probe that was accepted but did not pay.
//!
//! Each round picks K in 0..=max_k by expected emitted tokens per measured millisecond.
//! A K-draft round emits (1 - a^(K+1)) / (1 - a) tokens when each draft is accepted with
//! probability a, and costs the measured wall time of a K-draft round; K=0 emits one token.
//! `a` is this request's acceptance, decayed over about five rounds. When speculation loses even
//! at one standard error above its acceptance, the request parks on K=0 and probes again at
//! exponentially longer intervals. The policy only picks a depth: every emitted token is still
//! the target model's own choice.

pub const MAX_K: usize = 12;

const FAST_DECAY: f32 = 0.8;
const PRIOR_TRIALS: f32 = 2.0;
const POOL_DECAY: f32 = 0.995;
/// Interference only ever adds wall time, so a faster round is stronger evidence than a slower one.
const COST_EMA_UP: f32 = 0.2;
const COST_EMA_DOWN: f32 = 0.5;
/// Switching speculation on or off must pay this much more than staying.
const SWITCH_MARGIN: f32 = 0.06;
const DEPTH_MARGIN: f32 = 0.03;
const PROBE_MIN: u32 = 16;
const PROBE_MAX: u32 = 128;
const MAX_ALPHA: f32 = 0.98;
/// Decisions between re-pricing the least recently priced depth.
const REPRICE_EVERY: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Plain single-token step.
    Mono,
    /// The main drafter: the draft model, or n-gram lookup when there is none.
    Model,
    /// Text copied from the context while a draft model is the main drafter.
    Copy,
}

pub struct Input {
    pub max_k: usize,
    pub base_k: usize,
    /// Tokens of context continuation available to copy (0 = none).
    pub copy_len: usize,
    /// Most drafts this round can carry.
    pub max_drafts: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Choice {
    pub k: usize,
    pub route: Route,
}

pub struct Outcome {
    pub route: Route,
    pub offered: usize,
    pub matched: usize,
    pub emitted: usize,
    pub round_ms: f32,
}

#[derive(Clone)]
pub struct AdaptiveK {
    /// False for n-gram lookup, which never has to catch up with the target.
    drafter_has_state: bool,
    rounds: u64,
    acc_hits: f32,
    acc_trials: f32,
    /// Wall ms of a round by executed depth; index 0 is a single-row step. 0 = unmeasured.
    cost_ms: [f32; MAX_K + 1],
    copy_cost_ms: [f32; MAX_K + 1],
    req_hits: f32,
    req_trials: f32,
    copy_hits: f32,
    copy_trials: f32,
    cur_k: usize,
    parked: u32,
    probe_interval: u32,
    probe_left: u8,
    probe_hits: usize,
    probe_k: usize,
    /// Price of `probe_k` when the probe began.
    probe_price: f32,
    /// Tokens emitted since the drafter last drafted. Past one, the next round includes a
    /// catch-up, so its wall time is not the steady cost of its depth.
    drafter_lag: usize,
    pending_probe: bool,
    priced_round: [u64; MAX_K + 1],
    since_reprice: u32,
}

fn ema(slot: &mut f32, v: f32) {
    *slot = if *slot <= 0.0 {
        v
    } else {
        *slot + if v < *slot { COST_EMA_DOWN } else { COST_EMA_UP } * (v - *slot)
    };
}

pub fn expected_tokens(a: f32, k: usize) -> f32 {
    if a >= 0.9999 {
        return (k + 1) as f32;
    }
    (1.0 - a.powi(k as i32 + 1)) / (1.0 - a)
}

impl AdaptiveK {
    pub fn new(drafter_has_state: bool) -> Self {
        Self {
            drafter_has_state,
            rounds: 0,
            acc_hits: 0.0,
            acc_trials: 0.0,
            cost_ms: [0.0; MAX_K + 1],
            copy_cost_ms: [0.0; MAX_K + 1],
            req_hits: 0.0,
            req_trials: 0.0,
            copy_hits: 0.0,
            copy_trials: 0.0,
            cur_k: 0,
            parked: 0,
            probe_interval: PROBE_MIN,
            probe_left: 0,
            probe_hits: 0,
            probe_k: 0,
            probe_price: 0.0,
            drafter_lag: 0,
            pending_probe: false,
            priced_round: [0; MAX_K + 1],
            since_reprice: 0,
        }
    }

    pub fn begin_request(&mut self) {
        self.req_hits = PRIOR_TRIALS * self.pooled_alpha();
        self.req_trials = PRIOR_TRIALS;
        self.copy_hits = 0.6;
        self.copy_trials = 1.0;
        self.parked = 0;
        self.probe_interval = PROBE_MIN;
        self.probe_left = 0;
        self.drafter_lag = 2;
        self.pending_probe = false;
    }

    /// Acceptance over the last few hundred rounds (Laplace-smoothed).
    fn pooled_alpha(&self) -> f32 {
        (self.acc_hits + 1.0) / (self.acc_trials + 2.0)
    }

    fn alpha(&self) -> f32 {
        (self.req_hits / self.req_trials).clamp(0.0, MAX_ALPHA)
    }

    fn alpha_upper(&self) -> f32 {
        let a = self.alpha();
        (a + (a * (1.0 - a) / self.req_trials.max(1.0)).sqrt()).clamp(0.0, MAX_ALPHA)
    }

    /// Tokens per ms at depth k; 0 while unmeasured. Cost does not grow smoothly with depth, so
    /// an unmeasured depth is priced by running it, never by extrapolation.
    fn rate(&self, a: f32, k: usize) -> f32 {
        let c = self.cost_ms[k];
        if c > 0.0 { expected_tokens(a, k) / c } else { 0.0 }
    }

    fn best_depth(&self, a: f32, max_k: usize) -> (usize, f32) {
        let mut best = (0, 0.0);
        for k in 1..=max_k {
            let r = self.rate(a, k);
            if r > best.1 {
                best = (k, r);
            }
        }
        best
    }

    fn choose(&mut self, k: usize, route: Route) -> Choice {
        self.cur_k = k;
        if k > 0 {
            self.parked = 0;
        }
        Choice { k, route }
    }

    pub fn decide(&mut self, inp: &Input) -> Choice {
        let max_k = inp.max_k.min(MAX_K);
        let base_k = inp.base_k.min(max_k);
        self.pending_probe = false;
        if max_k == 0 {
            return self.choose(0, Route::Mono);
        }
        if self.probe_left > 0 {
            self.pending_probe = true;
            return Choice { k: self.probe_k, route: Route::Model };
        }
        let mono_ms = self.cost_ms[0];
        // Nothing to compare yet: run the configured depth, as static speculation would.
        if self.cost_ms[base_k] <= 0.0 {
            return self.choose(base_k, if base_k == 0 { Route::Mono } else { Route::Model });
        }
        // A drafter that always has a proposal would otherwise never be compared with not drafting.
        if mono_ms <= 0.0 {
            return Choice { k: 0, route: Route::Mono };
        }
        // Price outward from the best priced depth while a neighbour is unpriced.
        let upper = self.best_depth(self.alpha_upper(), max_k);
        let lim = max_k.min(inp.max_drafts);
        for k in [upper.0 + 1, upper.0.saturating_sub(1)] {
            if k >= 1 && k <= lim && self.cost_ms[k] <= 0.0 {
                return self.choose(k, Route::Model);
            }
        }
        let mono_rate = 1.0 / mono_ms;
        self.since_reprice = self.since_reprice.saturating_add(1);
        if inp.copy_len > 0 {
            // Copied text costs no draft passes and has its own acceptance and price table.
            let ac = (self.copy_hits / self.copy_trials).clamp(0.0, MAX_ALPHA);
            let (mut ck, mut copy_rate) = (0, 0.0);
            for k in 1..=max_k.min(inp.max_drafts).min(inp.copy_len) {
                let measured = self.copy_cost_ms[k] > 0.0;
                let r = expected_tokens(ac, k) / if measured { self.copy_cost_ms[k] } else { mono_ms * 1.15 };
                if !measured || r > copy_rate {
                    ck = k;
                    copy_rate = r;
                    if !measured {
                        break;
                    }
                }
            }
            if copy_rate > mono_rate.max(upper.1) {
                return self.choose(ck, Route::Copy);
            }
        }
        let speculate = if self.cur_k == 0 {
            upper.1 > mono_rate * (1.0 + SWITCH_MARGIN)
        } else {
            upper.1 * (1.0 + SWITCH_MARGIN) >= mono_rate
        };
        if speculate {
            if self.since_reprice >= REPRICE_EVERY {
                self.since_reprice = 0;
                let k = self.stalest_depth(0, lim);
                return if k == 0 { Choice { k, route: Route::Mono } } else { self.choose(k, Route::Model) };
            }
            let a = self.alpha();
            let depth = self.best_depth(a, max_k);
            let keep = self.cur_k > 0 && self.cur_k <= max_k && self.rate(a, self.cur_k) >= depth.1 * (1.0 - DEPTH_MARGIN);
            let k = if keep { self.cur_k } else { depth.0 };
            return self.choose(k, Route::Model);
        }
        self.parked += 1;
        if self.parked >= self.probe_interval {
            // Two rounds: the first pays the change of shape, the second prices a steady round.
            self.parked = 0;
            self.probe_left = 2;
            self.probe_hits = 0;
            self.probe_k = self.best_depth(self.pooled_alpha(), max_k).0;
            if self.since_reprice >= REPRICE_EVERY && lim > 0 {
                self.since_reprice = 0;
                self.probe_k = self.stalest_depth(1, lim);
            }
            self.probe_price = self.cost_ms[self.probe_k];
            self.pending_probe = true;
            return Choice { k: self.probe_k, route: Route::Model };
        }
        self.choose(0, Route::Mono)
    }

    fn stalest_depth(&self, from: usize, to: usize) -> usize {
        (from..=to).min_by_key(|&k| self.priced_round[k]).unwrap_or(from)
    }

    pub fn observe(&mut self, o: &Outcome) {
        let probing = std::mem::take(&mut self.pending_probe);
        if o.emitted == 0 || !o.round_ms.is_finite() || o.round_ms <= 0.0 {
            return;
        }
        let m = o.matched.min(o.offered);
        let hits = m as f32;
        let trials = hits + if m < o.offered { 1.0 } else { 0.0 };
        self.rounds += 1;
        match o.route {
            Route::Mono => {
                ema(&mut self.cost_ms[0], o.round_ms);
                self.priced_round[0] = self.rounds;
                self.drafter_lag += o.emitted;
            }
            Route::Copy => {
                if (1..=MAX_K).contains(&o.offered) {
                    ema(&mut self.copy_cost_ms[o.offered], o.round_ms);
                }
                self.copy_hits = FAST_DECAY * self.copy_hits + hits;
                self.copy_trials = FAST_DECAY * self.copy_trials + trials;
                self.drafter_lag += o.emitted;
            }
            Route::Model => {
                if (1..=MAX_K).contains(&o.offered) && (self.drafter_lag <= 1 || !self.drafter_has_state) {
                    ema(&mut self.cost_ms[o.offered], o.round_ms);
                    self.priced_round[o.offered] = self.rounds;
                }
                self.drafter_lag = 0;
                if o.offered > 0 {
                    self.req_hits = FAST_DECAY * self.req_hits + hits;
                    self.req_trials = FAST_DECAY * self.req_trials + trials;
                    self.acc_hits = POOL_DECAY * self.acc_hits + hits;
                    self.acc_trials = POOL_DECAY * self.acc_trials + trials;
                }
                if probing && self.probe_left > 0 {
                    self.probe_left -= 1;
                    self.probe_hits += m;
                    if self.probe_left == 0 {
                        // A draft model can be right and still too slow, and each probe makes it catch up.
                        // Probe less often once its price has settled; a falling price is worth following.
                        let settled = self.cost_ms[self.probe_k] > self.probe_price * (1.0 - SWITCH_MARGIN);
                        let upper = self.best_depth(self.alpha_upper(), MAX_K).1;
                        let too_slow = self.drafter_has_state && settled && upper * self.cost_ms[0] <= 1.0 + SWITCH_MARGIN;
                        self.probe_interval = if self.probe_hits == 0 || too_slow {
                            PROBE_MAX.min(self.probe_interval * 2)
                        } else {
                            PROBE_MIN
                        };
                        // The probe's verdict decides the next round, not the depth it probed at.
                        self.cur_k = 0;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Costs measured by NeuralSplice on an RTX 5060 Ti: speculation pays above ~0.8 acceptance.
    const REAL_MS: [f32; 4] = [7.3, 14.3, 20.3, 20.9];

    fn calibrated() -> AdaptiveK {
        let mut ak = AdaptiveK::new(true);
        ak.cost_ms[..4].copy_from_slice(&REAL_MS);
        ak.acc_hits = 210.0;
        ak.acc_trials = 250.0;
        ak
    }

    fn input(max_k: usize) -> Input {
        Input { max_k, base_k: 3, copy_len: 0, max_drafts: usize::MAX }
    }

    fn run(ak: &mut AdaptiveK, rounds: usize, pattern: &[usize]) -> [u32; MAX_K + 1] {
        let mut hist = [0; MAX_K + 1];
        for i in 0..rounds {
            let c = ak.decide(&input(3));
            hist[c.k] += 1;
            let m = pattern[i % pattern.len()].min(c.k);
            ak.observe(&Outcome { route: c.route, offered: c.k, matched: m, emitted: m + 1, round_ms: REAL_MS[c.k] });
        }
        hist
    }

    #[test]
    fn expected_tokens_is_geometric_and_capped() {
        assert!((expected_tokens(0.0, 3) - 1.0).abs() < 1e-6);
        assert!((expected_tokens(0.5, 2) - 1.75).abs() < 1e-6);
        assert!((expected_tokens(1.0, 3) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn rejected_drafts_park_and_probes_back_off() {
        let mut ak = calibrated();
        ak.begin_request();
        let hist = run(&mut ak, 256, &[0]);
        assert!(hist[0] >= 240, "{hist:?}");
        assert_eq!(ak.probe_interval, PROBE_MAX);
    }

    #[test]
    fn accepting_request_keeps_full_depth() {
        let mut ak = calibrated();
        ak.begin_request();
        assert_eq!(run(&mut ak, 64, &[3])[3], 64);
    }

    #[test]
    fn short_runs_of_rejections_do_not_park() {
        let mut ak = calibrated();
        ak.begin_request();
        let hist = run(&mut ak, 64, &[3, 3, 1, 3, 0, 3, 0, 0, 3, 3, 2, 3, 3, 3, 1, 3]);
        assert_eq!(hist[0], 0);
    }

    #[test]
    fn parked_request_resumes_when_a_probe_is_accepted() {
        let mut ak = calibrated();
        ak.begin_request();
        run(&mut ak, 40, &[0]);
        assert_eq!(ak.cur_k, 0);
        assert!(run(&mut ak, 80, &[3])[3] >= 60);
    }

    #[test]
    fn cost_learned_during_a_load_spike_does_not_stick() {
        let mut ak = calibrated();
        ak.cost_ms[1..4].copy_from_slice(&[25.0, 30.0, 34.0]);
        ak.begin_request();
        let hist = run(&mut ak, 192, &[3]);
        assert!(ak.cost_ms[3] < 24.0);
        assert!(hist[3] >= 150);
    }

    #[test]
    fn short_replies_with_rejected_drafts_still_park() {
        let mut ak = AdaptiveK::new(true);
        let (mut spec_late, mut rounds_late) = (0, 0);
        for req in 0..50 {
            ak.begin_request();
            for rem in (1..=8usize).rev() {
                let c = ak.decide(&Input { max_k: 12, base_k: 4, copy_len: 0, max_drafts: rem - 1 });
                let k = c.k.min(rem - 1);
                ak.observe(&Outcome {
                    route: if k == 0 { Route::Mono } else { c.route },
                    offered: k,
                    matched: 0,
                    emitted: 1,
                    round_ms: if k == 0 { 7.3 } else { 12.0 + 3.0 * k as f32 },
                });
                if req >= 25 {
                    rounds_late += 1;
                    spec_late += (k > 0) as usize;
                }
            }
        }
        assert!(spec_late * 5 <= rounds_late, "{spec_late}/{rounds_late}");
    }

    #[test]
    fn copied_text_is_drafted_as_deep_as_it_pays() {
        let mut ak = calibrated();
        ak.begin_request();
        let mut deep = 0;
        for _ in 0..48 {
            let c = ak.decide(&Input { max_k: 3, base_k: 3, copy_len: 8, max_drafts: usize::MAX });
            let copy = c.route == Route::Copy;
            deep += (copy && c.k == 3) as usize;
            let m = if copy { c.k } else { 0 };
            let ms = if copy { 9.2 } else { REAL_MS[c.k] };
            ak.observe(&Outcome { route: c.route, offered: c.k, matched: m, emitted: m + 1, round_ms: ms });
        }
        assert!(deep >= 40, "{deep}");
    }

    #[test]
    fn a_drafter_that_costs_more_than_it_saves_is_dropped() {
        // Every draft is accepted, but a round of four costs more than five plain steps.
        let mut ak = AdaptiveK::new(true);
        ak.begin_request();
        let mut late = 0;
        for i in 0..200 {
            let c = ak.decide(&Input { max_k: 12, base_k: 4, copy_len: 0, max_drafts: usize::MAX });
            let round_ms = if c.k == 0 { 22.0 } else { 30.0 * (c.k + 1) as f32 };
            ak.observe(&Outcome { route: c.route, offered: c.k, matched: c.k, emitted: c.k + 1, round_ms });
            late += (i >= 100 && c.k > 0) as usize;
        }
        assert!(late <= 12, "{late}");
    }

    #[test]
    fn round_after_a_catch_up_does_not_price_its_depth() {
        let mut ak = calibrated();
        ak.begin_request();
        let mono = Outcome { route: Route::Mono, offered: 0, matched: 0, emitted: 1, round_ms: 7.3 };
        let model = |ms| Outcome { route: Route::Model, offered: 3, matched: 3, emitted: 4, round_ms: ms };
        ak.observe(&mono);
        ak.observe(&mono);
        ak.observe(&model(90.0));
        assert!((ak.cost_ms[3] - 20.9).abs() < 1e-4);
        ak.observe(&model(25.9));
        assert!((ak.cost_ms[3] - 21.9).abs() < 1e-4);
    }
}
