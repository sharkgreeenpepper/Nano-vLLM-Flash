use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use nanovllm_core::block_manager::BlockManager;
use nanovllm_core::config::{Config, KvAllocation, SchedulerPolicy};
use nanovllm_core::ipc::{ShmChannel, TpBatchPayload, TpCommandKind};
use nanovllm_core::sampling_params::SamplingParams;
use nanovllm_core::scheduler::{Clock, ManualClock, Scheduler};
use nanovllm_core::sequence::{Sequence, SequenceStatus};

fn assert_consistent(bm: &BlockManager, sequences: &[&Sequence]) {
    let mut refs: HashMap<usize, usize> = HashMap::new();
    for i in 0..bm.blocks.len() {
        let count: usize = sequences
            .iter()
            .map(|s| s.block_table.iter().filter(|&&b| b == i).count())
            .sum();
        refs.insert(i, count);
    }
    let free_set: HashSet<usize> = bm.free_block_ids.iter().copied().collect();
    assert_eq!(free_set.len(), bm.free_block_ids.len());
    assert!(free_set.is_disjoint(&bm.used_block_ids));
    let union: HashSet<usize> = free_set.union(&bm.used_block_ids).copied().collect();
    let expected: HashSet<usize> = (0..bm.blocks.len()).collect();
    assert_eq!(union, expected);
    for block in &bm.blocks {
        assert_eq!(block.ref_count, refs[&block.block_id]);
        assert_eq!(
            bm.used_block_ids.contains(&block.block_id),
            block.ref_count > 0
        );
    }
}

fn assert_scheduler_consistent(scheduler: &Scheduler, tracked: &[u64]) {
    let seqs: Vec<&Sequence> = tracked
        .iter()
        .filter_map(|id| scheduler.seq(*id))
        .collect();
    assert_consistent(&scheduler.block_manager, &seqs);
}

fn finish_step(scheduler: &mut Scheduler, expected_prefill: Option<bool>) -> Vec<u64> {
    let (seqs, prefill) = scheduler.schedule().unwrap();
    if let Some(exp) = expected_prefill {
        assert_eq!(prefill, exp);
    }
    let tokens = vec![999u32; seqs.len()];
    scheduler.postprocess(&seqs, &tokens, prefill).unwrap();
    seqs
}

fn step_with_clock(scheduler: &mut Scheduler, clock: &ManualClock, seconds: f64) -> bool {
    let (seqs, prefill) = scheduler.schedule().unwrap();
    clock.advance(seconds);
    let tokens = vec![123u32; seqs.len()];
    scheduler.postprocess(&seqs, &tokens, prefill).unwrap();
    prefill
}

fn fill(bm: &mut BlockManager, seq: &mut Sequence) {
    let cached = bm.can_allocate(seq, None).unwrap();
    bm.allocate(seq, cached, None);
    seq.num_scheduled_tokens = seq.len() - seq.num_cached_tokens;
    bm.hash_blocks(seq);
    seq.num_cached_tokens += seq.num_scheduled_tokens;
}

// ---------- BlockManager tests ----------

#[test]
fn test_allocation_release_and_block_boundary() {
    let mut bm = BlockManager::new(3, 4);
    let mut seq = Sequence::new(vec![1, 2, 3, 4], SamplingParams::default(), 4);
    let cached = bm.can_allocate(&seq, None).unwrap();
    bm.allocate(&mut seq, cached, None);
    assert_consistent(&bm, &[&seq]);
    seq.append_token(9);
    assert!(bm.can_append(&seq));
    bm.may_append(&mut seq);
    assert_eq!(seq.block_table.len(), 2);
    assert_consistent(&bm, &[&seq]);
    bm.deallocate(&mut seq);
    assert_consistent(&bm, &[]);
    assert_eq!(bm.free_block_ids.len(), 3);
}

#[test]
fn test_full_prompt_reservation_requires_entire_prompt() {
    let bm = BlockManager::new(2, 4);
    let seq = Sequence::new((0..12).collect(), SamplingParams::default(), 4);
    assert!(bm.can_allocate(&seq, None).is_none());
}

#[test]
fn test_incremental_reservation_tracks_chunk_and_block_boundaries() {
    for chunk in [3usize, 4, 5] {
        let mut bm = BlockManager::new(3, 4);
        let mut seq = Sequence::new((0..12).collect(), SamplingParams::default(), 4);
        assert_eq!(bm.can_allocate(&seq, Some(chunk)), Some(0));
        bm.allocate(&mut seq, 0, Some(chunk));
        assert_eq!(seq.block_table.len(), chunk.div_ceil(4));
        assert_eq!(seq.num_cached_tokens, 0);
        assert_consistent(&bm, &[&seq]);

        seq.num_scheduled_tokens = chunk;
        bm.hash_blocks(&seq);
        seq.num_cached_tokens = chunk;
        let remaining = seq.len() - chunk;
        assert_eq!(bm.blocks_needed(&seq, remaining), 3 - seq.block_table.len());
        bm.reserve(&mut seq, remaining);
        assert_eq!(seq.block_table.len(), 3);
        assert_eq!(seq.num_cached_tokens, chunk);
        seq.num_scheduled_tokens = remaining;
        bm.hash_blocks(&seq);
        seq.num_cached_tokens += remaining;
        for (i, &bid) in seq.block_table.iter().enumerate() {
            assert_eq!(bm.blocks[bid].token_ids.as_slice(), seq.block(i));
        }
        bm.deallocate(&mut seq);
        assert_consistent(&bm, &[]);
    }
}

// ---------- Prefix cache tests ----------

#[test]
fn test_prefix_refcount_and_reclaim() {
    let mut bm = BlockManager::new(5, 4);
    let mut first = Sequence::new((0..8).collect(), SamplingParams::default(), 4);
    let mut second = Sequence::new((0..8).collect(), SamplingParams::default(), 4);
    fill(&mut bm, &mut first);
    assert_eq!(bm.can_allocate(&second, None), Some(1));
    fill(&mut bm, &mut second);
    assert_eq!(first.block_table[0], second.block_table[0]);
    assert_consistent(&bm, &[&first, &second]);
    bm.deallocate(&mut first);
    assert_consistent(&bm, &[&second]);
    bm.deallocate(&mut second);
    assert_consistent(&bm, &[]);
}

#[test]
fn test_partial_chunk_never_publishes_unwritten_block() {
    let mut bm = BlockManager::new(6, 4);
    let mut first = Sequence::new((0..8).collect(), SamplingParams::default(), 4);
    bm.allocate(&mut first, 0, None);
    first.num_scheduled_tokens = 3;
    bm.hash_blocks(&first);
    assert!(bm.hash_to_block_id.is_empty());
    first.num_cached_tokens = 3;
    first.num_scheduled_tokens = 1;
    bm.hash_blocks(&first);
    assert_eq!(
        bm.can_allocate(
            &Sequence::new((0..8).collect(), SamplingParams::default(), 4),
            None
        ),
        Some(1)
    );
    let mut diff: Vec<u32> = vec![99];
    diff.extend(1..8);
    assert_eq!(
        bm.can_allocate(&Sequence::new(diff, SamplingParams::default(), 4), None),
        Some(0)
    );
}

#[test]
fn test_eviction_removes_stale_hash() {
    let mut bm = BlockManager::new(2, 4);
    let mut first = Sequence::new((0..8).collect(), SamplingParams::default(), 4);
    fill(&mut bm, &mut first);
    bm.deallocate(&mut first);
    let mut replacement = Sequence::new((20..28).collect(), SamplingParams::default(), 4);
    fill(&mut bm, &mut replacement);
    bm.deallocate(&mut replacement);
    assert_eq!(
        bm.can_allocate(
            &Sequence::new((0..8).collect(), SamplingParams::default(), 4),
            None
        ),
        Some(0)
    );
    assert_consistent(&bm, &[]);
}

#[test]
fn test_incremental_allocation_reuses_shared_and_free_prefix() {
    for release_prefix in [false, true] {
        let mut bm = BlockManager::new(5, 4);
        let mut prefix = Sequence::new((0..12).collect(), SamplingParams::default(), 4);
        fill(&mut bm, &mut prefix);
        let prefix_blocks = prefix.block_table.clone();
        if release_prefix {
            bm.deallocate(&mut prefix);
        }
        let mut seq = Sequence::new((0..20).collect(), SamplingParams::default(), 4);
        assert_eq!(
            bm.allocation_requirement(&seq, Some(2)),
            (3, if release_prefix { 4 } else { 1 })
        );
        assert_eq!(bm.can_allocate(&seq, Some(2)), Some(3));
        bm.allocate(&mut seq, 3, Some(2));
        assert_eq!(&seq.block_table[..3], prefix_blocks.as_slice());
        assert_eq!(seq.block_table.len(), 4);
        assert_eq!(seq.num_cached_tokens, 12);
        if release_prefix {
            assert_consistent(&bm, &[&seq]);
        } else {
            assert_consistent(&bm, &[&prefix, &seq]);
        }

        seq.num_scheduled_tokens = 2;
        bm.hash_blocks(&seq);
        assert!(bm.blocks[seq.block_table[3]].hash.is_none());
        seq.num_cached_tokens += 2;
        assert_eq!(bm.blocks_needed(&seq, 3), 1);
        bm.reserve(&mut seq, 3);
        seq.num_scheduled_tokens = 3;
        bm.hash_blocks(&seq);
        assert_eq!(bm.blocks[seq.block_table[3]].token_ids.as_slice(), seq.block(3));
        assert!(bm.blocks[seq.block_table[4]].hash.is_none());
        if release_prefix {
            assert_consistent(&bm, &[&seq]);
            bm.deallocate(&mut seq);
        } else {
            assert_consistent(&bm, &[&prefix, &seq]);
            bm.deallocate(&mut prefix);
            bm.deallocate(&mut seq);
        }
        assert_consistent(&bm, &[]);
    }
}

// ---------- Scheduler tests ----------

#[test]
fn test_original_policy_reproduces_decode_starvation() {
    let config = Config::for_test();
    let mut scheduler = Scheduler::new(&config);
    let incumbent = scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 100, false).unwrap(),
            4,
        ))
        .unwrap();
    finish_step(&mut scheduler, Some(true));
    for i in 0..20u32 {
        scheduler
            .add(Sequence::new(vec![10 + i; 8], SamplingParams::default(), 4))
            .unwrap();
        finish_step(&mut scheduler, Some(true));
        assert_eq!(scheduler.seq(incumbent).unwrap().num_completion_tokens(), 1);
    }
}

#[test]
fn test_decode_bound_and_prefill_starvation_guard() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::DecodeAware;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock);
    let incumbent = scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 100, false).unwrap(),
            4,
        ))
        .unwrap();
    finish_step(&mut scheduler, Some(true));
    let long = scheduler
        .add(Sequence::new((0..20).collect(), SamplingParams::default(), 4))
        .unwrap();
    for i in 0..3 {
        finish_step(&mut scheduler, Some(false));
        finish_step(&mut scheduler, Some(false));
        let seqs = finish_step(&mut scheduler, Some(true));
        assert!(seqs.contains(&long));
        assert_eq!(scheduler.seq(long).unwrap().num_cached_tokens, 4 * (i + 1));
    }
    assert_eq!(scheduler.seq(incumbent).unwrap().num_completion_tokens(), 7);
    assert_eq!(scheduler.snapshot().stats.prefill_streak_guards, 3);
}

#[test]
fn test_continuous_arrivals_cannot_starve_prefill() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::DecodeAware;
    config.max_consecutive_decodes = 1;
    let mut scheduler = Scheduler::new(&config);
    let incumbent = scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 100, false).unwrap(),
            4,
        ))
        .unwrap();
    finish_step(&mut scheduler, Some(true));
    let long = scheduler
        .add(Sequence::new((0..40).collect(), SamplingParams::default(), 4))
        .unwrap();
    for i in 0..10u32 {
        scheduler
            .add(Sequence::new(vec![100 + i; 4], SamplingParams::default(), 4))
            .unwrap();
        finish_step(&mut scheduler, Some(false));
        assert!(finish_step(&mut scheduler, Some(true)).contains(&long));
    }
    assert_eq!(scheduler.seq(long).unwrap().num_cached_tokens, 40);
    assert_eq!(scheduler.seq(incumbent).unwrap().num_completion_tokens(), 11);
}

#[test]
fn test_budget_changes_with_decode_backlog() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::DecodeAware;
    let mut scheduler = Scheduler::new(&config);
    let first = scheduler
        .add(Sequence::new((0..12).collect(), SamplingParams::default(), 4))
        .unwrap();
    finish_step(&mut scheduler, Some(true));
    assert_eq!(scheduler.seq(first).unwrap().num_cached_tokens, 8);
    finish_step(&mut scheduler, Some(true));
    let second = scheduler
        .add(Sequence::new((20..32).collect(), SamplingParams::default(), 4))
        .unwrap();
    scheduler.decode_streak = config.max_consecutive_decodes;
    finish_step(&mut scheduler, Some(true));
    assert_eq!(scheduler.seq(second).unwrap().num_cached_tokens, 4);
}

#[test]
fn test_chunk_does_not_emit_early_tokens() {
    for policy in [
        SchedulerPolicy::PrefillFirst,
        SchedulerPolicy::DecodeAware,
        SchedulerPolicy::Adaptive,
        SchedulerPolicy::AdaptiveV2,
    ] {
        let mut config = Config::for_test();
        config.scheduler_policy = policy;
        let mut scheduler = Scheduler::new(&config);
        let id = scheduler
            .add(Sequence::new(
                (0..12).collect(),
                SamplingParams::new(1.0, 2, false).unwrap(),
                4,
            ))
            .unwrap();
        finish_step(&mut scheduler, Some(true));
        assert_eq!(scheduler.seq(id).unwrap().num_completion_tokens(), 0);
        finish_step(&mut scheduler, Some(true));
        assert_eq!(scheduler.seq(id).unwrap().num_completion_tokens(), 1);
        finish_step(&mut scheduler, Some(false));
        assert_eq!(scheduler.seq(id).unwrap().status, SequenceStatus::Finished);
        assert!(scheduler.block_manager.used_block_ids.is_empty());
    }
}

#[test]
fn test_decode_round_robin_when_batch_is_capped() {
    for policy in [
        SchedulerPolicy::DecodeAware,
        SchedulerPolicy::Adaptive,
        SchedulerPolicy::AdaptiveV2,
    ] {
        let mut config = Config::for_test();
        config.scheduler_policy = policy;
        let mut scheduler = Scheduler::new(&config);
        let ids: Vec<u64> = [1u32, 5, 9]
            .into_iter()
            .map(|i| {
                scheduler
                    .add(Sequence::new(vec![i, i + 1], SamplingParams::default(), 4))
                    .unwrap()
            })
            .collect();
        finish_step(&mut scheduler, Some(true));
        scheduler.max_num_seqs = 1;
        let served: Vec<u64> = (0..3)
            .map(|_| finish_step(&mut scheduler, Some(false))[0])
            .collect();
        assert_eq!(served, ids);
    }
}

// ---------- Adaptive & AdaptiveV2 tests ----------

#[test]
fn test_feedback_reduces_budget_after_long_token_gap() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::Adaptive;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock.clone());
    scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 20, false).unwrap(),
            4,
        ))
        .unwrap();
    assert!(step_with_clock(&mut scheduler, &clock, 0.01));
    assert!(!step_with_clock(&mut scheduler, &clock, 0.01));
    assert!(!step_with_clock(&mut scheduler, &clock, 0.01));
    assert_eq!(scheduler.chunk_index, 2);
    clock.advance(0.5);
    assert!(!step_with_clock(&mut scheduler, &clock, 0.01));
    assert_eq!(scheduler.chunk_index, 1);
    assert!(scheduler.decode_gap_s > config.target_tpot_s);
}

#[test]
fn test_v2_slack_accounts_for_elapsed_time_and_next_token() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::AdaptiveV2;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock.clone());
    let id = scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 20, false).unwrap(),
            4,
        ))
        .unwrap();
    step_with_clock(&mut scheduler, &clock, 0.02);
    step_with_clock(&mut scheduler, &clock, 0.01);
    step_with_clock(&mut scheduler, &clock, 0.01);
    scheduler.step_started_at = clock.now();
    assert_eq!(scheduler.seq(id).unwrap().num_completion_tokens(), 3);
    assert!((scheduler.tpot_slack() - 0.27).abs() < 1e-6);
    clock.advance(0.05);
    scheduler.step_started_at = clock.now();
    assert!((scheduler.tpot_slack() - 0.22).abs() < 1e-6);
}

#[test]
fn test_v2_new_decoder_does_not_inherit_old_slack() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::AdaptiveV2;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock.clone());
    let old = scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(1.0, 20, false).unwrap(),
            4,
        ))
        .unwrap();
    step_with_clock(&mut scheduler, &clock, 0.01);
    for _ in 0..5 {
        step_with_clock(&mut scheduler, &clock, 0.01);
    }
    scheduler.step_started_at = clock.now();
    assert!((scheduler.tpot_slack() - 0.54).abs() < 1e-6);
    let new_id = scheduler
        .add(Sequence::new(
            vec![10, 11],
            SamplingParams::new(1.0, 20, false).unwrap(),
            4,
        ))
        .unwrap();
    assert!(step_with_clock(&mut scheduler, &clock, 0.01));
    scheduler.step_started_at = clock.now();
    assert!((scheduler.first_token_at[&old] - 0.01).abs() < 1e-6);
    assert!((scheduler.first_token_at[&new_id] - 0.07).abs() < 1e-6);
    assert!((scheduler.tpot_slack() - 0.08).abs() < 1e-6);
}

#[test]
fn test_v2_fast_decode_earns_a_larger_prefill_chunk() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::AdaptiveV2;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock.clone());
    scheduler
        .add(Sequence::new(
            vec![1, 2, 3, 4],
            SamplingParams::new(1.0, 20, false).unwrap(),
            4,
        ))
        .unwrap();
    step_with_clock(&mut scheduler, &clock, 0.08);
    scheduler.step_started_at = clock.now();
    assert_eq!(scheduler.slack_budget(), 4);
    let waiting = scheduler
        .add(Sequence::new(
            (20..40).collect(),
            SamplingParams::new(1.0, 2, false).unwrap(),
            4,
        ))
        .unwrap();
    assert!(!step_with_clock(&mut scheduler, &clock, 0.01));
    assert!(step_with_clock(&mut scheduler, &clock, 0.16));
    assert_eq!(scheduler.selected_budget, 8);
    assert_eq!(scheduler.seq(waiting).unwrap().num_cached_tokens, 8);
    assert_eq!(scheduler.seq(waiting).unwrap().num_completion_tokens(), 0);
}

// ---------- Preemption & Admission tests ----------

#[test]
fn test_preemption_resume_preserves_history_and_frees_all_blocks() {
    for policy in [
        SchedulerPolicy::PrefillFirst,
        SchedulerPolicy::DecodeAware,
        SchedulerPolicy::Adaptive,
        SchedulerPolicy::AdaptiveV2,
    ] {
        let mut config = Config::for_test();
        config.scheduler_policy = policy;
        config.num_kvcache_blocks = 3;
        let mut scheduler = Scheduler::new(&config);
        let first = scheduler
            .add(Sequence::new(
                vec![1, 2, 3, 4],
                SamplingParams::new(1.0, 3, false).unwrap(),
                4,
            ))
            .unwrap();
        let second = scheduler
            .add(Sequence::new(
                vec![5, 6, 7, 8],
                SamplingParams::new(1.0, 3, false).unwrap(),
                4,
            ))
            .unwrap();
        finish_step(&mut scheduler, Some(true));
        let history = scheduler.seq(second).unwrap().token_ids.clone();
        let first_token_at = scheduler.first_token_at.get(&second).copied();
        finish_step(&mut scheduler, Some(false));
        assert_eq!(scheduler.stats.preemptions, 1);
        assert_eq!(scheduler.seq(second).unwrap().token_ids, history);
        assert!(scheduler.seq(second).unwrap().block_table.is_empty());
        if policy == SchedulerPolicy::AdaptiveV2 {
            assert_eq!(scheduler.first_token_at.get(&second).copied(), first_token_at);
        }
        assert_scheduler_consistent(&scheduler, &[first, second]);
        for _ in 0..20 {
            if scheduler.is_finished() {
                break;
            }
            finish_step(&mut scheduler, None);
        }
        assert!(scheduler.is_finished());
        assert_eq!(scheduler.seq(first).unwrap().num_completion_tokens(), 3);
        assert_eq!(scheduler.seq(second).unwrap().num_completion_tokens(), 3);
        assert_eq!(&scheduler.seq(second).unwrap().token_ids[..history.len()], history.as_slice());
        assert_scheduler_consistent(&scheduler, &[]);
        assert!(scheduler.first_token_at.is_empty());
    }
}

#[test]
fn test_partial_prefill_cannot_block_only_decoder_from_growing() {
    for allocation in [KvAllocation::Full, KvAllocation::Incremental] {
        for admission in [false, true] {
            let mut config = Config::for_test();
            config.kv_allocation = allocation;
            config.kv_admission = admission;
            config.scheduler_policy = SchedulerPolicy::DecodeAware;
            config.num_kvcache_blocks = 3;
            config.max_num_batched_tokens = 2;
            config.decode_prefill_token_budget = 2;
            config.max_consecutive_decodes = 1;
            let clock = Arc::new(ManualClock::new(0.0));
            let mut scheduler = Scheduler::with_clock(&config, clock.clone());
            let first = scheduler
                .add(Sequence::new(
                    vec![1, 2, 3],
                    SamplingParams::new(1.0, 7, false).unwrap(),
                    4,
                ))
                .unwrap();
            finish_step(&mut scheduler, Some(true));
            finish_step(&mut scheduler, Some(true));
            let second = scheduler
                .add(Sequence::new(
                    (10..18).collect(),
                    SamplingParams::new(1.0, 2, false).unwrap(),
                    4,
                ))
                .unwrap();

            for _ in 0..100 {
                if scheduler.is_finished() {
                    break;
                }
                let (seqs, prefill) = scheduler.schedule().unwrap();
                for &id in &seqs {
                    let s = scheduler.seq(id).unwrap();
                    let end = s.num_cached_tokens + s.num_scheduled_tokens;
                    assert!(end <= s.block_table.len() * config.kvcache_block_size);
                }
                clock.advance(0.01);
                let toks = vec![999u32; seqs.len()];
                scheduler.postprocess(&seqs, &toks, prefill).unwrap();
                assert_scheduler_consistent(&scheduler, &[first, second]);
            }
            assert!(scheduler.is_finished());
            assert_eq!(scheduler.seq(first).unwrap().token_ids, [1, 2, 3, 999, 999, 999, 999, 999, 999, 999]);
            assert_eq!(scheduler.seq(second).unwrap().token_ids, [10, 11, 12, 13, 14, 15, 16, 17, 999, 999]);
            assert_scheduler_consistent(&scheduler, &[]);
            if !admission {
                assert!(scheduler.stats.preemptions >= 1);
            }
        }
    }
}

#[test]
fn test_admission_leaves_space_for_new_decoder_first_append() {
    for allocation in [KvAllocation::Full, KvAllocation::Incremental] {
        let mut config = Config::for_test();
        config.kv_allocation = allocation;
        config.kv_admission = true;
        config.scheduler_policy = SchedulerPolicy::DecodeAware;
        config.num_kvcache_blocks = 2;
        let mut scheduler = Scheduler::new(&config);
        let first = scheduler
            .add(Sequence::new(
                vec![1, 2, 3, 4],
                SamplingParams::new(1.0, 2, false).unwrap(),
                4,
            ))
            .unwrap();
        let second = scheduler
            .add(Sequence::new(
                vec![5, 6, 7, 8],
                SamplingParams::new(1.0, 2, false).unwrap(),
                4,
            ))
            .unwrap();
        assert_eq!(finish_step(&mut scheduler, Some(true)), vec![first]);
        assert!(scheduler.seq(second).unwrap().block_table.is_empty());
        assert_eq!(scheduler.block_manager.free_block_ids.len(), 1);
        finish_step(&mut scheduler, Some(false));
        assert!(scheduler.seq(first).unwrap().is_finished());
        finish_step(&mut scheduler, Some(true));
        finish_step(&mut scheduler, Some(false));
        assert!(scheduler.is_finished());
        assert_eq!(scheduler.stats.preemptions, 0);
        assert_scheduler_consistent(&scheduler, &[]);
    }
}

// ---------- Zero-copy SHM IPC & regression tests ----------

#[test]
fn test_shm_ipc_roundtrip() {
    let name = format!("nanovllm-test-rt-{}", std::process::id());
    let mut master = ShmChannel::create(&name, 2).unwrap();
    let mut worker = ShmChannel::open(&name, 1, 2).unwrap();
    master.unlink_now();

    let payload = TpBatchPayload {
        kind: TpCommandKind::RunPrefill,
        num_seqs: 2,
        num_tokens: 5,
        max_seqlen_q: 3,
        max_seqlen_k: 3,
        max_blocks_per_seq: 1,
        input_ids: vec![10, 11, 12, 20, 21],
        positions: vec![0, 1, 2, 0, 1],
        slot_mapping: vec![0, 1, 2, 4, 5],
        cu_seqlens_q: vec![0, 3, 5],
        cu_seqlens_k: vec![0, 3, 5],
        context_lens: vec![],
        block_tables: vec![0, 1],
    };

    let worker_handle = std::thread::spawn(move || {
        let got = worker.recv().unwrap();
        worker.ack();
        let exit = worker.recv().unwrap();
        worker.ack();
        (got, exit)
    });

    master.broadcast(&payload).unwrap();
    master.broadcast(&TpBatchPayload::exit()).unwrap();
    let (got, exit) = worker_handle.join().unwrap();
    assert_eq!(got, payload);
    assert_eq!(exit.kind, TpCommandKind::Exit);
}

#[test]
fn test_shm_ipc_bounds_and_abort() {
    let name = format!("nanovllm-test-abort-{}", std::process::id());
    let master = ShmChannel::create(&name, 2).unwrap();
    // Invalid rank / world_size must be rejected before mmap/indexing.
    assert!(ShmChannel::open(&name, 0, 2).is_err());
    assert!(ShmChannel::open(&name, 2, 2).is_err());
    assert!(ShmChannel::open(&name, 8, 8).is_err());
    assert!(ShmChannel::open(&name, 1, 9).is_err());

    let mut worker = ShmChannel::open(&name, 1, 2).unwrap();
    let h = std::thread::spawn(move || worker.recv());
    std::thread::sleep(std::time::Duration::from_millis(5));
    master.signal_abort();
    assert!(h.join().unwrap().is_err());
}

#[test]
fn test_scheduler_cancel_reclaims_sequences_and_blocks() {
    let config = Config::for_test();
    let mut scheduler = Scheduler::new(&config);
    let waiting_id = scheduler
        .add(Sequence::new(
            vec![1, 2, 3, 4],
            SamplingParams::new(0.0, 4, false).unwrap(),
            4,
        ))
        .unwrap();
    let running_id = scheduler
        .add(Sequence::new(
            vec![5, 6, 7, 8],
            SamplingParams::new(0.0, 4, false).unwrap(),
            4,
        ))
        .unwrap();

    // Schedule both into running
    finish_step(&mut scheduler, Some(true));
    assert_eq!(scheduler.sequences.len(), 2);
    assert!(!scheduler.block_manager.used_block_ids.is_empty());

    // Add a third that stays waiting
    let third_id = scheduler
        .add(Sequence::new(
            vec![9, 10],
            SamplingParams::new(0.0, 4, false).unwrap(),
            4,
        ))
        .unwrap();

    assert!(scheduler.cancel(third_id));
    assert!(scheduler.seq(third_id).is_none());
    assert!(scheduler.cancel(waiting_id));
    assert!(scheduler.seq(waiting_id).is_none());
    assert!(scheduler.cancel(running_id));
    assert!(scheduler.seq(running_id).is_none());
    assert!(!scheduler.cancel(running_id));

    assert!(scheduler.sequences.is_empty());
    assert!(scheduler.block_manager.used_block_ids.is_empty());
    assert_eq!(
        scheduler.block_manager.free_block_ids.len(),
        scheduler.block_manager.blocks.len()
    );
    assert_eq!(scheduler.stats.cancellations, 3);
}

#[test]
fn test_tpot_slack_no_panic_after_reset_stats() {
    let mut config = Config::for_test();
    config.scheduler_policy = SchedulerPolicy::AdaptiveV2;
    let clock = Arc::new(ManualClock::new(0.0));
    let mut scheduler = Scheduler::with_clock(&config, clock.clone());
    scheduler
        .add(Sequence::new(
            vec![1, 2],
            SamplingParams::new(0.0, 10, false).unwrap(),
            4,
        ))
        .unwrap();
    step_with_clock(&mut scheduler, &clock, 0.01);
    scheduler.reset_stats();
    scheduler.step_started_at = clock.now();
    // Previously panicked indexing `self.first_token_at[id]`.
    let slack = scheduler.tpot_slack();
    assert!(slack.is_finite());
}

#[test]
fn test_config_validation_non_finite_and_empty_rope_parameters() {
    let mut cfg = Config::for_test();
    cfg.target_tpot_s = f64::NAN;
    assert!(cfg.validate_common().is_err());

    let mut cfg = Config::for_test();
    cfg.prefill_max_wait_s = f64::INFINITY;
    assert!(cfg.validate_common().is_err());

    let mut cfg = Config::for_test();
    cfg.gpu_memory_utilization = f64::NAN;
    assert!(cfg.validate_common().is_err());

    // Empty rope_parameters: {} must not shadow rope_scaling (matching Python truthiness).
    let mut cfg = Config::for_test();
    cfg.hf_config.rope_parameters = Some(serde_json::json!({}));
    cfg.hf_config.rope_scaling = Some(serde_json::json!({"type": "yarn", "factor": 2.0}));
    assert!(cfg.validate_common().is_err());

    let mut cfg = Config::for_test();
    cfg.hf_config.rope_parameters = Some(serde_json::json!({}));
    cfg.hf_config.rope_scaling = Some(serde_json::json!({"rope_theta": 500000.0}));
    assert_eq!(cfg.hf_config.resolved_rope_theta(), 500000.0);
}
