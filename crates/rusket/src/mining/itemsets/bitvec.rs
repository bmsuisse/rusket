use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::Transactions;
use crate::error::{Error, Result};
use crate::mining::itemsets::{SENTINEL, rank_frequent, tally_items};
use crate::mining::result::FrequentItemsets;

const MAX_PEP_UNBOUNDED: usize = 64;

#[derive(Clone, Debug)]
struct BitVec {
    words: Vec<u128>,
}

impl BitVec {
    fn zeros(n_bits: usize) -> Self {
        Self {
            words: vec![0u128; n_bits.div_ceil(128)],
        }
    }

    #[inline]
    fn set(&mut self, bit: usize) {
        self.words[bit >> 7] |= 1u128 << (bit & 127);
    }

    #[inline]
    fn popcount(&self) -> u64 {
        self.words.iter().map(|w| w.count_ones() as u64).sum()
    }

    #[inline]
    fn is_subset_of(&self, sup: &Self) -> bool {
        self.words.iter().zip(&sup.words).all(|(&a, &b)| (a & !b) == 0)
    }

    /// Computes `self & other` into `dst`, returning `0` early if remaining words cannot reach `min_count`.
    #[inline]
    fn and_into(&self, other: &Self, dst: &mut Self, min_count: u64) -> u64 {
        const STEP: usize = 8;
        let len = self.words.len();
        let mut total = 0u64;
        let mut pos = 0usize;
        while pos < len {
            let stop = (pos + STEP).min(len);
            let mut acc = 0u64;
            for k in pos..stop {
                let v = self.words[k] & other.words[k];
                dst.words[k] = v;
                acc += v.count_ones() as u64;
            }
            total += acc;
            let max_rem = ((len - stop) << 7) as u64;
            if total + max_rem < min_count {
                return 0;
            }
            pos = stop;
        }
        total
    }
}

fn vertical_bitsets(txns: &Transactions, to_local: &[u32], n_freq: usize) -> Vec<BitVec> {
    let mut cols = vec![BitVec::zeros(txns.n_transactions()); n_freq];
    for (tid, row) in txns.iter().enumerate() {
        for &orig in row {
            let loc = to_local[orig as usize];
            if loc != SENTINEL {
                cols[loc as usize].set(tid);
            }
        }
    }
    cols
}

fn eclat_expand(
    prefix: &[u32],
    candidates: &[(u32, u64, BitVec)],
    min_count: u64,
    max_len: Option<usize>,
    out: &mut Vec<(u64, Vec<u32>)>,
) {
    let depth = prefix.len() + 1;
    let can_go_deeper = max_len.is_none_or(|ml| depth < ml);
    let n_words = candidates.first().map_or(0, |(_, _, b)| b.words.len());
    let mut scratch = if can_go_deeper {
        BitVec {
            words: vec![0u128; n_words],
        }
    } else {
        BitVec { words: Vec::new() }
    };

    for (idx, (item, cnt, bs)) in candidates.iter().enumerate() {
        if *cnt < min_count {
            continue;
        }
        let mut iset = Vec::with_capacity(depth);
        iset.extend_from_slice(prefix);
        iset.push(*item);
        out.push((*cnt, iset.clone()));

        if can_go_deeper && idx + 1 < candidates.len() {
            let mut next = Vec::with_capacity(candidates.len() - idx - 1);
            for (other_item, _, other_bs) in &candidates[idx + 1..] {
                let c = bs.and_into(other_bs, &mut scratch, min_count);
                if c >= min_count {
                    let taken = std::mem::replace(
                        &mut scratch,
                        BitVec {
                            words: vec![0u128; n_words],
                        },
                    );
                    next.push((*other_item, c, taken));
                }
            }
            if !next.is_empty() {
                eclat_expand(&iset, &next, min_count, max_len, out);
            }
        }
    }
}

pub(crate) fn run_eclat(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> Result<FrequentItemsets> {
    let n_txns = txns.n_transactions() as u64;
    let freq = tally_items(txns);
    let Some((to_local, orig_ids)) = rank_frequent(&freq, min_count, true) else {
        return Ok(FrequentItemsets::empty(n_txns));
    };

    let cols = vertical_bitsets(txns, &to_local, orig_ids.len());
    let items: Vec<(u32, u64, BitVec)> = orig_ids
        .into_iter()
        .zip(cols)
        .map(|(id, b)| {
            let c = b.popcount();
            (id, c, b)
        })
        .collect();

    let run_root = |i: usize| {
        let mut sub = Vec::new();
        let (item, cnt, ref bs) = items[i];
        if cnt < min_count {
            return sub;
        }
        let iset = vec![item];
        sub.push((cnt, iset.clone()));
        if max_len.is_none_or(|ml| ml > 1) && i + 1 < items.len() {
            let n_words = bs.words.len();
            let mut scratch = BitVec {
                words: vec![0u128; n_words],
            };
            let mut next = Vec::with_capacity(items.len() - i - 1);
            for (b_item, _, b_bs) in &items[i + 1..] {
                let c = bs.and_into(b_bs, &mut scratch, min_count);
                if c >= min_count {
                    let taken = std::mem::replace(
                        &mut scratch,
                        BitVec {
                            words: vec![0u128; n_words],
                        },
                    );
                    next.push((*b_item, c, taken));
                }
            }
            if !next.is_empty() {
                eclat_expand(&iset, &next, min_count, max_len, &mut sub);
            }
        }
        sub
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..items.len()).into_par_iter().flat_map_iter(run_root).collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..items.len()).flat_map(run_root).collect();

    Ok(FrequentItemsets::from_pairs(n_txns, pairs))
}

fn emit_equiv_subsets(
    base: &[u32],
    equiv: &[u32],
    count: u64,
    max_len: Option<usize>,
    aborted: &AtomicBool,
    out: &mut Vec<(u64, Vec<u32>)>,
) -> Result<()> {
    if aborted.load(Ordering::Relaxed) || max_len.is_some_and(|ml| base.len() > ml) {
        return Ok(());
    }
    let max_pick = match max_len {
        Some(ml) => (ml - base.len()).min(equiv.len()),
        None => {
            if equiv.len() >= MAX_PEP_UNBOUNDED {
                aborted.store(true, Ordering::Relaxed);
                return Err(Error::CapacityExceeded(format!(
                    "NegFIN encountered {} equivalent (PEP) items without max_len; set max_len to bound output",
                    equiv.len()
                )));
            }
            equiv.len()
        }
    };

    out.push((count, base.to_vec()));
    if max_pick == 0 {
        return Ok(());
    }

    struct ChooseCtx<'a> {
        base: &'a [u32],
        count: u64,
        aborted: &'a AtomicBool,
        buf: Vec<u32>,
        out: &'a mut Vec<(u64, Vec<u32>)>,
    }

    impl ChooseCtx<'_> {
        fn choose(&mut self, pool: &[u32], k: usize) -> bool {
            if self.aborted.load(Ordering::Relaxed) {
                return false;
            }
            if k == 0 {
                let mut full = Vec::with_capacity(self.base.len() + self.buf.len());
                full.extend_from_slice(self.base);
                full.extend_from_slice(&self.buf);
                self.out.push((self.count, full));
                return true;
            }
            for pos in 0..=pool.len() - k {
                self.buf.push(pool[pos]);
                let ok = self.choose(&pool[pos + 1..], k - 1);
                self.buf.pop();
                if !ok {
                    return false;
                }
            }
            true
        }
    }

    let mut ctx = ChooseCtx {
        base,
        count,
        aborted,
        buf: Vec::with_capacity(max_pick),
        out,
    };
    for r in 1..=max_pick {
        ctx.buf.clear();
        if !ctx.choose(equiv, r) {
            return Ok(());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn negfin_expand_item(
    base: &[u32],
    base_count: u64,
    base_bs: &BitVec,
    tail: &[(u32, u64, BitVec)],
    min_count: u64,
    max_len: Option<usize>,
    aborted: &AtomicBool,
    out: &mut Vec<(u64, Vec<u32>)>,
) -> Result<()> {
    if aborted.load(Ordering::Relaxed) || base_count < min_count {
        return Ok(());
    }
    if max_len.is_some_and(|ml| base.len() >= ml) {
        return emit_equiv_subsets(base, &[], base_count, max_len, aborted, out);
    }

    let n_words = base_bs.words.len();
    let mut scratch = BitVec {
        words: vec![0u128; n_words],
    };
    let mut equiv = Vec::new();
    let mut children = Vec::with_capacity(tail.len());

    for (cand_item, _, cand_bs) in tail {
        let c = base_bs.and_into(cand_bs, &mut scratch, min_count);
        if c >= min_count {
            if c == base_count {
                equiv.push(*cand_item);
            } else {
                let taken = std::mem::replace(
                    &mut scratch,
                    BitVec {
                        words: vec![0u128; n_words],
                    },
                );
                children.push((*cand_item, c, taken));
            }
        }
    }

    emit_equiv_subsets(base, &equiv, base_count, max_len, aborted, out)?;

    if !children.is_empty() && max_len.is_none_or(|ml| base.len() < ml) {
        let mut sub = Vec::new();
        let mut next_base = Vec::with_capacity(base.len() + 1);
        for (i, (c_item, c_cnt, c_bs)) in children.iter().enumerate() {
            if aborted.load(Ordering::Relaxed) {
                return Ok(());
            }
            next_base.clear();
            next_base.extend_from_slice(base);
            next_base.push(*c_item);
            negfin_expand_item(
                &next_base,
                *c_cnt,
                c_bs,
                &children[i + 1..],
                min_count,
                max_len,
                aborted,
                &mut sub,
            )?;
        }
        if equiv.is_empty() {
            out.extend(sub);
        } else {
            for (c, s_iset) in sub {
                emit_equiv_subsets(&s_iset, &equiv, c, max_len, aborted, out)?;
            }
        }
    }
    Ok(())
}

type ItemsetPairs = Vec<(u64, Vec<u32>)>;
type NegFinBatch = Result<ItemsetPairs>;

pub(crate) fn run_negfin(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> Result<FrequentItemsets> {
    let n_txns = txns.n_transactions() as u64;
    let freq = tally_items(txns);
    let Some((to_local, orig_ids)) = rank_frequent(&freq, min_count, true) else {
        return Ok(FrequentItemsets::empty(n_txns));
    };

    let cols = vertical_bitsets(txns, &to_local, orig_ids.len());
    let items: Vec<(u32, u64, BitVec)> = orig_ids
        .into_iter()
        .zip(cols)
        .map(|(id, b)| {
            let c = b.popcount();
            (id, c, b)
        })
        .collect();

    let aborted = AtomicBool::new(false);
    let run_root = |i: usize| -> NegFinBatch {
        let mut sub = Vec::new();
        let (item, cnt, ref bs) = items[i];
        negfin_expand_item(
            &[item],
            cnt,
            bs,
            &items[i + 1..],
            min_count,
            max_len,
            &aborted,
            &mut sub,
        )?;
        Ok(sub)
    };

    #[cfg(feature = "parallel")]
    let batches: Result<Vec<ItemsetPairs>> = (0..items.len()).into_par_iter().map(run_root).collect();

    #[cfg(not(feature = "parallel"))]
    let batches: Result<Vec<ItemsetPairs>> = (0..items.len()).map(run_root).collect();

    let mut pairs = Vec::new();
    for chunk in batches? {
        pairs.extend(chunk);
    }
    Ok(FrequentItemsets::from_pairs(n_txns, pairs))
}

#[allow(clippy::too_many_arguments)]
fn lcm_extend(
    in_closure: &[bool],
    closure_bs: &BitVec,
    tail: usize,
    orig_ids: &[u32],
    bitsets: &[BitVec],
    min_count: u64,
    max_len: Option<usize>,
    out: &mut Vec<(u64, Vec<u32>)>,
) {
    let m = orig_ids.len();
    let n_words = closure_bs.words.len();
    let mut scratch = BitVec {
        words: vec![0u128; n_words],
    };

    for i in (tail + 1)..m {
        if in_closure[i] {
            continue;
        }
        let c = closure_bs.and_into(&bitsets[i], &mut scratch, min_count);
        if c < min_count {
            continue;
        }
        let next_bs = std::mem::replace(
            &mut scratch,
            BitVec {
                words: vec![0u128; n_words],
            },
        );

        // PPC test: prune if any j < i outside the current closed set covers next_bs.
        if (0..i).any(|j| !in_closure[j] && next_bs.is_subset_of(&bitsets[j])) {
            continue;
        }

        let mut next_mask = in_closure.to_vec();
        next_mask[i] = true;
        for k in (i + 1)..m {
            if !in_closure[k] && next_bs.is_subset_of(&bitsets[k]) {
                next_mask[k] = true;
            }
        }

        let mut closed: Vec<u32> = next_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &present)| present.then_some(orig_ids[idx]))
            .collect();
        closed.sort_unstable();

        if max_len.is_none_or(|ml| closed.len() <= ml) {
            let can_go_deeper = max_len.is_none_or(|ml| closed.len() < ml);
            out.push((c, closed));
            if can_go_deeper {
                lcm_extend(&next_mask, &next_bs, i, orig_ids, bitsets, min_count, max_len, out);
            }
        }
    }
}

pub(crate) fn run_lcm(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> Result<FrequentItemsets> {
    let n_txns = txns.n_transactions() as u64;
    let freq = tally_items(txns);
    let Some((to_local, orig_ids)) = rank_frequent(&freq, min_count, true) else {
        return Ok(FrequentItemsets::empty(n_txns));
    };

    let m = orig_ids.len();
    let bitsets = vertical_bitsets(txns, &to_local, m);

    let run_root = |i: usize| {
        let mut sub = Vec::new();
        let bs_i = &bitsets[i];
        let c = bs_i.popcount();
        if c < min_count || (0..i).any(|j| bs_i.is_subset_of(&bitsets[j])) {
            return sub;
        }

        let mut mask = vec![false; m];
        mask[i] = true;
        for k in (i + 1)..m {
            if bs_i.is_subset_of(&bitsets[k]) {
                mask[k] = true;
            }
        }

        let mut closed: Vec<u32> = mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &present)| present.then_some(orig_ids[idx]))
            .collect();
        closed.sort_unstable();

        if max_len.is_none_or(|ml| closed.len() <= ml) {
            let can_go_deeper = max_len.is_none_or(|ml| closed.len() < ml);
            sub.push((c, closed));
            if can_go_deeper {
                lcm_extend(&mask, bs_i, i, &orig_ids, &bitsets, min_count, max_len, &mut sub);
            }
        }
        sub
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..m).into_par_iter().flat_map_iter(run_root).collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..m).flat_map(run_root).collect();

    Ok(FrequentItemsets::from_pairs(n_txns, pairs))
}
