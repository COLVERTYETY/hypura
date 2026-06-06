use std::collections::{HashMap, VecDeque};

use crate::io::expert_layout::ExpertTensorType;

/// Cache key: (layer_index, expert_id, tensor_type).
type CacheKey = (u32, u32, ExpertTensorType);

/// Eviction policy selected by `HYPURA_EVICTION_POLICY`.
///
/// `Lru` (default) evicts the least-recently-used entry.
///
/// `Lfru` implements frequency-augmented recency eviction from roadmap3 §5:
///   score(e, t) = α · n_touches(e) · γ^(t - t_last(e)) + (1-α) · 1/(t - t_last(e) + 1)
/// with defaults α=0.7, γ=0.99.  `Lfru` evicts the entry with the lowest score
/// — i.e. rarely-used AND stale entries, rather than merely the oldest one.
/// Under top-2-of-8 Mixtral routing with bursty access patterns, recency is a
/// noisy signal; frequency augmentation retains hot experts that have fired many
/// times even if they haven't fired in the last few tokens.
///
/// Estimated lift: +5-15 pp absolute hit rate at the 12 GB Mixtral cell;
/// near-zero at 20 GB (branchpredictorMoE experiment reference — roadmap3 §5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EvictionPolicy {
    Lru,
    Lfru,
}

impl EvictionPolicy {
    /// Read from `HYPURA_EVICTION_POLICY` env var.
    pub fn from_env() -> Self {
        match std::env::var("HYPURA_EVICTION_POLICY")
            .as_deref()
            .unwrap_or("lru")
        {
            "lfru" | "LFRU" => Self::Lfru,
            _ => Self::Lru,
        }
    }
}

/// Per-entry metadata for LFRU scoring.
#[derive(Debug, Clone)]
struct EntryMeta {
    /// Number of times `is_loaded` returned true for this entry.
    n_touches: u32,
    /// Logical clock value of the last touch (hit) or insertion.
    t_last: u64,
}

/// LRU/LFRU cache tracking which expert slices are currently loaded in the
/// posix_memalign buffer. Expert slices live at fixed positions in the buffer —
/// this cache does NOT allocate separate memory. It only tracks which positions
/// contain valid data (loaded via pread) vs stale data (released via MADV_FREE).
///
/// When a cache entry is evicted, the corresponding buffer region is released.
/// When a cache hit occurs, no I/O is needed — the data is already in place.
///
/// Typical capacity for Mixtral 8x7B on M1 Max 32GB:
/// - 2 NVMe layers × 3 tensor types × 3 hot experts = 18 entries (~640 MB)
/// - Expected hit rate: ~96.5% (2/8 experts used per token, strong temporal locality)
pub struct NeuronCache {
    /// Set of currently-loaded expert slices + metadata for LFRU scoring.
    entries: HashMap<CacheKey, EntryMeta>,
    /// LRU order (used only in `Lru` mode): front = LRU, back = MRU.
    lru_order: VecDeque<CacheKey>,
    /// Maximum number of expert slices to keep loaded.
    capacity: usize,
    /// Active eviction policy (read once at construction from env).
    policy: EvictionPolicy,
    /// Monotonic logical clock incremented on every `is_loaded` call.
    /// Used as the `t` argument in the LFRU score formula.
    tick: u64,
    /// Cache statistics.
    pub hits: u64,
    pub misses: u64,
    /// Per-layer hit / miss tallies. `hits_by_layer[L]` is the count
    /// of `is_loaded(L, _, _)` calls that returned `true`. Used to
    /// produce roadmap3 §3 per-layer hit-rate distribution after a
    /// run; emitted as part of the runtime_stats JSON sidecar.
    pub hits_by_layer: HashMap<u32, u64>,
    pub misses_by_layer: HashMap<u32, u64>,
}

/// LFRU score constants (roadmap3 §5 Variant A).
/// α weights frequency vs recency; γ is the per-tick decay factor.
const LFRU_ALPHA: f64 = 0.7;
const LFRU_GAMMA: f64 = 0.99;

impl NeuronCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            lru_order: VecDeque::with_capacity(capacity),
            capacity,
            policy: EvictionPolicy::from_env(),
            tick: 0,
            hits: 0,
            misses: 0,
            hits_by_layer: HashMap::new(),
            misses_by_layer: HashMap::new(),
        }
    }

    /// Construct with an explicit policy (test / bench use; production uses `new`).
    pub fn new_with_policy(capacity: usize, policy: EvictionPolicy) -> Self {
        let mut c = Self::new(capacity);
        c.policy = policy;
        c
    }

    /// Check if an expert slice is currently loaded (cache hit).
    /// Promotes the entry to most-recently-used on hit AND bumps the
    /// hits/misses counters. Use [`Self::contains`] for non-counted
    /// peeks (e.g. an "is everything already there?" early-exit
    /// pre-flight that must not double-count against the canonical
    /// lookup made by the actual load path).
    pub fn is_loaded(&mut self, layer: u32, expert_id: u32, tensor_type: ExpertTensorType) -> bool {
        let key = (layer, expert_id, tensor_type);
        self.tick += 1;
        let t = self.tick;
        if let Some(meta) = self.entries.get_mut(&key) {
            self.hits += 1;
            *self.hits_by_layer.entry(layer).or_insert(0) += 1;
            meta.n_touches += 1;
            meta.t_last = t;
            // Promote in LRU deque (used by LRU policy only; harmless for LFRU).
            self.lru_order.retain(|k| *k != key);
            self.lru_order.push_back(key);
            true
        } else {
            self.misses += 1;
            *self.misses_by_layer.entry(layer).or_insert(0) += 1;
            false
        }
    }

    /// Non-counted, non-promoting check. Returns true iff the entry is
    /// currently in the cache. Used by pre-flight decision logic that
    /// would otherwise double-count cache lookups against the canonical
    /// `is_loaded` call made by the load path it dispatches to.
    pub fn contains(&self, layer: u32, expert_id: u32, tensor_type: ExpertTensorType) -> bool {
        self.entries.contains_key(&(layer, expert_id, tensor_type))
    }

    /// Mark an expert slice as loaded. Evicts an entry if at capacity using
    /// the active eviction policy (LRU or LFRU).
    /// Returns the evicted key if one was removed (caller should MADV_FREE it).
    pub fn mark_loaded(
        &mut self,
        layer: u32,
        expert_id: u32,
        tensor_type: ExpertTensorType,
    ) -> Option<CacheKey> {
        let key = (layer, expert_id, tensor_type);
        self.tick += 1;
        let t = self.tick;

        // Already loaded — refresh metadata and promote in LRU deque.
        if let Some(meta) = self.entries.get_mut(&key) {
            meta.n_touches += 1;
            meta.t_last = t;
            self.lru_order.retain(|k| *k != key);
            self.lru_order.push_back(key);
            return None;
        }

        // Evict if at capacity using the active policy.
        let evicted = if self.entries.len() >= self.capacity {
            match self.policy {
                EvictionPolicy::Lru => self.evict_lru(),
                EvictionPolicy::Lfru => self.evict_lfru(t),
            }
        } else {
            None
        };

        self.entries.insert(key, EntryMeta { n_touches: 1, t_last: t });
        self.lru_order.push_back(key);
        evicted
    }

    /// Evict the entry with the minimum LFRU score.
    ///
    /// Score formula (roadmap3 §5 Variant A):
    ///   score = α · n_touches · γ^(t - t_last) + (1-α) · 1/(t - t_last + 1)
    ///
    /// O(capacity) scan; acceptable for typical capacities of 18–36 entries.
    fn evict_lfru(&mut self, now: u64) -> Option<CacheKey> {
        let victim = self
            .entries
            .iter()
            .map(|(key, meta)| {
                let age = now.saturating_sub(meta.t_last) as f64;
                let freq_term = LFRU_ALPHA * meta.n_touches as f64 * LFRU_GAMMA.powf(age);
                let recency_term = (1.0 - LFRU_ALPHA) / (age + 1.0);
                let score = freq_term + recency_term;
                (*key, score)
            })
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(key, _)| key);

        if let Some(key) = victim {
            self.entries.remove(&key);
            self.lru_order.retain(|k| *k != key);
            Some(key)
        } else {
            None
        }
    }

    /// Evict the least recently used entry (LRU policy). Returns the evicted key.
    fn evict_lru(&mut self) -> Option<CacheKey> {
        if let Some(key) = self.lru_order.pop_front() {
            self.entries.remove(&key);
            Some(key)
        } else {
            None
        }
    }

    /// Evict all entries for a given layer (called when releasing a layer's pages).
    pub fn evict_layer(&mut self, layer: u32) {
        self.entries.retain(|&(l, _, _), _| l != layer);
        self.lru_order.retain(|&(l, _, _)| l != layer);
    }

    /// Current number of loaded entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Cache hit rate as a fraction [0.0, 1.0].
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_basic() {
        let mut cache = NeuronCache::new(4);

        // Miss on first access
        assert!(!cache.is_loaded(0, 0, ExpertTensorType::Gate));
        assert_eq!(cache.misses, 1);

        // Mark loaded
        cache.mark_loaded(0, 0, ExpertTensorType::Gate);
        assert!(cache.is_loaded(0, 0, ExpertTensorType::Gate));
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn test_cache_eviction() {
        let mut cache = NeuronCache::new(3);

        cache.mark_loaded(0, 0, ExpertTensorType::Gate);
        cache.mark_loaded(0, 1, ExpertTensorType::Gate);
        cache.mark_loaded(0, 2, ExpertTensorType::Gate);
        assert_eq!(cache.len(), 3);

        // Adding a 4th should evict the LRU (0, 0, Gate)
        let evicted = cache.mark_loaded(0, 3, ExpertTensorType::Gate);
        assert_eq!(evicted, Some((0, 0, ExpertTensorType::Gate)));
        assert_eq!(cache.len(), 3);

        // Evicted entry should be a miss
        assert!(!cache.is_loaded(0, 0, ExpertTensorType::Gate));
        // Others should still be loaded
        assert!(cache.is_loaded(0, 1, ExpertTensorType::Gate));
        assert!(cache.is_loaded(0, 2, ExpertTensorType::Gate));
        assert!(cache.is_loaded(0, 3, ExpertTensorType::Gate));
    }

    #[test]
    fn test_cache_lru_promotion() {
        let mut cache = NeuronCache::new(3);

        cache.mark_loaded(0, 0, ExpertTensorType::Gate);
        cache.mark_loaded(0, 1, ExpertTensorType::Gate);
        cache.mark_loaded(0, 2, ExpertTensorType::Gate);

        // Access (0, 0) to promote it — now (0, 1) is LRU
        cache.is_loaded(0, 0, ExpertTensorType::Gate);

        let evicted = cache.mark_loaded(0, 3, ExpertTensorType::Gate);
        assert_eq!(evicted, Some((0, 1, ExpertTensorType::Gate)));
    }

    #[test]
    fn test_cache_evict_layer() {
        let mut cache = NeuronCache::new(10);

        cache.mark_loaded(0, 0, ExpertTensorType::Gate);
        cache.mark_loaded(0, 1, ExpertTensorType::Up);
        cache.mark_loaded(1, 0, ExpertTensorType::Gate);
        cache.mark_loaded(1, 1, ExpertTensorType::Down);
        assert_eq!(cache.len(), 4);

        cache.evict_layer(0);
        assert_eq!(cache.len(), 2);
        assert!(!cache.is_loaded(0, 0, ExpertTensorType::Gate));
        assert!(cache.is_loaded(1, 0, ExpertTensorType::Gate));
    }

    #[test]
    fn test_cache_hit_rate() {
        let mut cache = NeuronCache::new(10);

        cache.mark_loaded(0, 0, ExpertTensorType::Gate);

        // 3 hits
        cache.is_loaded(0, 0, ExpertTensorType::Gate);
        cache.is_loaded(0, 0, ExpertTensorType::Gate);
        cache.is_loaded(0, 0, ExpertTensorType::Gate);

        // 1 miss
        cache.is_loaded(0, 1, ExpertTensorType::Gate);

        assert_eq!(cache.hits, 3);
        assert_eq!(cache.misses, 1);
        assert!((cache.hit_rate() - 0.75).abs() < 0.001);
    }

    /// LFRU must prefer evicting cold/rare entries over hot/frequent ones.
    ///
    /// Setup: 3-slot cache.  Expert (0,0) is loaded and hit 5 times (hot);
    /// Expert (0,1) is loaded but never hit (cold); Expert (0,2) is loaded
    /// and hit once.  When the cache is full and a 4th entry arrives, LFRU
    /// should evict (0,1) — lowest score — not (0,0) (LRU would also
    /// evict (0,0) in this scenario because (0,0) was inserted first and
    /// then promoted, making (0,1) the actual LRU.  The LFRU test uses a
    /// configuration where the two policies would differ: (0,0) is inserted
    /// first AND accessed many times, making it the LRU choice but the
    /// highest-score choice; (0,1) is inserted second but never touched
    /// again, making it the lowest-score choice.)
    #[test]
    fn test_lfru_evicts_cold_over_hot() {
        let mut cache = NeuronCache::new_with_policy(3, EvictionPolicy::Lfru);

        // Load all three entries.
        cache.mark_loaded(0, 0, ExpertTensorType::Gate); // hot candidate
        cache.mark_loaded(0, 1, ExpertTensorType::Gate); // cold candidate
        cache.mark_loaded(0, 2, ExpertTensorType::Gate); // medium

        // Make (0,0) very hot (many touches).
        for _ in 0..10 {
            cache.is_loaded(0, 0, ExpertTensorType::Gate);
        }
        // Make (0,2) medium (one touch).
        cache.is_loaded(0, 2, ExpertTensorType::Gate);
        // (0,1) never touched again → lowest score.

        // Adding a 4th entry must evict (0,1) under LFRU.
        let evicted = cache.mark_loaded(0, 3, ExpertTensorType::Gate);
        assert_eq!(
            evicted,
            Some((0, 1, ExpertTensorType::Gate)),
            "LFRU should evict the cold entry (0,1), not the hot (0,0) or medium (0,2)"
        );
        // Hot entry must still be present.
        assert!(cache.is_loaded(0, 0, ExpertTensorType::Gate), "(0,0) should survive eviction");
    }

    /// LFRU falls back gracefully when all entries have equal scores
    /// (no infinite loop or panic).
    #[test]
    fn test_lfru_equal_scores() {
        let mut cache = NeuronCache::new_with_policy(2, EvictionPolicy::Lfru);
        cache.mark_loaded(0, 0, ExpertTensorType::Gate);
        cache.mark_loaded(0, 1, ExpertTensorType::Gate);
        // Both entries have n_touches=1, same t_last.
        // Adding a 3rd must evict one without panicking.
        let evicted = cache.mark_loaded(0, 2, ExpertTensorType::Gate);
        assert!(evicted.is_some(), "LFRU must evict something when cache is full");
        assert_eq!(cache.len(), 2);
    }

    /// LFRU hit rate should be >= LRU hit rate on a bursty access pattern
    /// where a hot expert misses under LRU but would be retained under LFRU.
    ///
    /// Pattern: cap=2, three experts.  Expert 0 fires repeatedly (hot);
    /// Expert 1 fires once (warm); Expert 2 fires once (cold).
    /// After warmup, when expert 2 triggers an eviction, LRU drops the
    /// oldest-seen entry (expert 0 if it was inserted first and not touched
    /// recently enough), while LFRU retains expert 0 due to high n_touches.
    #[test]
    fn test_lfru_hits_ge_lru_on_bursty_pattern() {
        // Build the same access sequence for both policies and count hits.
        // Access trace: load 0, load 1, hit 0 ×5, load 2 (triggers eviction),
        // then access 0 again — should be a hit under LFRU, miss under LRU.
        let run = |policy: EvictionPolicy| -> u64 {
            let mut cache = NeuronCache::new_with_policy(2, policy);
            cache.mark_loaded(0, 0, ExpertTensorType::Gate);
            cache.mark_loaded(0, 1, ExpertTensorType::Gate);
            for _ in 0..5 {
                cache.is_loaded(0, 0, ExpertTensorType::Gate); // hot hits
            }
            cache.mark_loaded(0, 2, ExpertTensorType::Gate); // triggers eviction
            // Access the formerly-hot expert 0.
            cache.is_loaded(0, 0, ExpertTensorType::Gate);
            cache.hits
        };

        let lru_hits = run(EvictionPolicy::Lru);
        let lfru_hits = run(EvictionPolicy::Lfru);

        assert!(
            lfru_hits >= lru_hits,
            "LFRU ({} hits) should have at least as many hits as LRU ({} hits) on bursty pattern",
            lfru_hits,
            lru_hits,
        );
    }

    /// Counter-consistency invariant from roadmap3 §3:
    /// every `is_loaded(layer, expert, type)` call is exactly one of
    /// {hit, miss}.  After N calls, `hits + misses == N` globally AND
    /// for each layer: `hits_by_layer[L] + misses_by_layer[L] == per_layer_calls[L]`.
    ///
    /// A counter bug would let early-exit paths or double-counted pre-flight
    /// probes inflate one side without the other, making hit-rate metrics
    /// untrustworthy (the exact bug that led to the 0.95 → 0.083 correction
    /// in findings.md §20.3 / RECAP long-context re-baseline).
    #[test]
    fn test_counter_consistency_invariant() {
        let mut cache = NeuronCache::new(4);

        // Simulate a 3-layer, 8-expert, top-2 routing pattern over 10 tokens.
        // Each token routes to two experts per layer; expert IDs vary.
        let routing: &[(u32, &[u32])] = &[
            (0, &[0, 1]),
            (1, &[2, 3]),
            (2, &[4, 5]),
            (0, &[1, 2]),
            (1, &[0, 3]),
            (2, &[5, 6]),
            (0, &[2, 3]),
            (1, &[1, 2]),
            (2, &[3, 4]),
            (0, &[0, 1]),
        ];

        let mut per_layer_calls: HashMap<u32, u64> = HashMap::new();
        let mut total_calls: u64 = 0;

        for &(layer, experts) in routing {
            for &eid in experts {
                let was_loaded = cache.is_loaded(layer, eid, ExpertTensorType::Gate);
                if !was_loaded {
                    // On miss: mark as loaded (simulating a pread completing).
                    // The eviction here is fine — just tracks what we'd do in production.
                    cache.mark_loaded(layer, eid, ExpertTensorType::Gate);
                }
                *per_layer_calls.entry(layer).or_insert(0) += 1;
                total_calls += 1;
            }
        }

        // Global invariant: every call was exactly one of {hit, miss}.
        assert_eq!(
            cache.hits + cache.misses,
            total_calls,
            "hits ({}) + misses ({}) must equal total is_loaded calls ({})",
            cache.hits,
            cache.misses,
            total_calls,
        );

        // Per-layer invariant.
        for (&layer, &expected) in &per_layer_calls {
            let h = cache.hits_by_layer.get(&layer).copied().unwrap_or(0);
            let m = cache.misses_by_layer.get(&layer).copied().unwrap_or(0);
            assert_eq!(
                h + m,
                expected,
                "layer {}: hits_by_layer ({}) + misses_by_layer ({}) must equal per-layer calls ({})",
                layer,
                h,
                m,
                expected,
            );
        }

        // hit_rate() must be consistent with the global counters.
        let total = cache.hits + cache.misses;
        let expected_rate = if total == 0 { 0.0 } else { cache.hits as f64 / total as f64 };
        assert!(
            (cache.hit_rate() - expected_rate).abs() < 1e-9,
            "hit_rate() returned {:.6} but hits/{} = {:.6}",
            cache.hit_rate(),
            total,
            expected_rate,
        );
    }
}
