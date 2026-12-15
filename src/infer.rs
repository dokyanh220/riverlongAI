use crate::config::ModelConfig;
use crate::model::RiverLongModel;
use crate::tokenizer::{DynResult, EOS_ID};
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::{Device, Int, TensorData};
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug, Clone)]
pub struct InferConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for InferConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 120,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.15,
            seed: 42,
        }
    }
}

/// Load only model weights (`model.bpk` or directory containing it) for standalone inference.
pub fn load_model_weights(
    weights_or_dir: &Path,
    cfg: &ModelConfig,
    device: &Device,
) -> DynResult<RiverLongModel> {
    let bpk = if weights_or_dir.is_dir() {
        weights_or_dir.join("model.bpk")
    } else {
        weights_or_dir.to_path_buf()
    };
    let model = RiverLongModel::new(cfg, device).try_load_file(bpk)?;
    Ok(model)
}

#[inline]
fn next_rand_f32(state: &mut u64) -> f32 {
    // ponytail: 64-bit SplitMix/LCG PRNG avoids adding `rand` crate for inference sampling
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32) / ((1u32 << 24) as f32)
}

pub fn sample_next_token(
    logits: &[f32],
    history: &[u32],
    cfg: &InferConfig,
    rng_state: &mut u64,
) -> u32 {
    let mut scores = logits.to_vec();
    if cfg.repetition_penalty > 1.0 {
        for &tok in history {
            let idx = tok as usize;
            if let Some(v) = scores.get_mut(idx) {
                *v = if *v > 0.0 {
                    *v / cfg.repetition_penalty
                } else {
                    *v * cfg.repetition_penalty
                };
            }
        }
    }

    if cfg.temperature <= 0.0 {
        return scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut pairs: Vec<(usize, f32)> = scores
        .into_iter()
        .enumerate()
        .map(|(i, s)| (i, s * inv_t))
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if cfg.top_k > 0 && cfg.top_k < pairs.len() {
        pairs.truncate(cfg.top_k);
    }

    let max_logit = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs
        .into_iter()
        .map(|(i, s)| (i, (s - max_logit).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    if sum > 0.0 {
        for p in &mut probs {
            p.1 /= sum;
        }
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f32 = probs.iter().map(|p| p.1).sum();
        if renorm > 0.0 {
            for p in &mut probs {
                p.1 /= renorm;
            }
        }
    }

    let r = next_rand_f32(rng_state);
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if r <= acc {
            return id as u32;
        }
    }
    probs[0].0 as u32
}

/// Generate tokens with KV-cache and stream newly decoded UTF-8 chunks via `on_chunk`.
pub fn generate_stream<F: FnMut(&str)>(
    model: &RiverLongModel,
    tok: &Tokenizer,
    prompt: &str,
    max_seq_len: usize,
    cfg: &InferConfig,
    mut on_chunk: F,
) -> DynResult<(Vec<u32>, usize)> {
    let device = model.tok_emb.weight.val().device();
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("encode prompt failed: {e}"))?;
    let mut ids: Vec<u32> = enc.get_ids().to_vec();
    if ids.is_empty() {
        return Err("empty prompt after tokenization".into());
    }
    if ids.len() >= max_seq_len {
        ids = ids[ids.len() - (max_seq_len - 1)..].to_vec();
    }

    let mut caches = Vec::new();
    let prompt_data: Vec<i64> = ids.iter().map(|&t| t as i64).collect();
    let prompt_tensor = Tensor::<2, Int>::from_data(TensorData::new(prompt_data, [1, ids.len()]), &device);
    let logits = model.forward_cached(prompt_tensor, &mut caches);
    let [_, s, v] = logits.dims();
    let mut last_logits = logits
        .slice([0..1, (s - 1)..s, 0..v])
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("logits read error: {e:?}"))?;

    let mut prev_text = tok
        .decode(&ids, true)
        .map_err(|e| format!("decode prompt failed: {e}"))?;
    let mut rng_state = cfg.seed;
    let mut generated = 0usize;
    let budget = cfg.max_new_tokens.min(max_seq_len.saturating_sub(ids.len()));

    for _ in 0..budget {
        let next_id = sample_next_token(&last_logits, &ids, cfg, &mut rng_state);
        if next_id == EOS_ID {
            break;
        }
        ids.push(next_id);
        generated += 1;

        let full_text = tok
            .decode(&ids, true)
            .map_err(|e| format!("decode token failed: {e}"))?;
        if full_text.len() > prev_text.len() && full_text.is_char_boundary(prev_text.len()) {
            on_chunk(&full_text[prev_text.len()..]);
            prev_text = full_text;
        }

        if generated >= budget {
            break;
        }
        let next_tensor = Tensor::<2, Int>::from_data(TensorData::new(vec![next_id as i64], [1, 1]), &device);
        let step_logits = model.forward_cached(next_tensor, &mut caches);
        last_logits = step_logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("step logits read error: {e:?}"))?;
    }

    Ok((ids, generated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_matches_full_forward_greedy() {
        let device = Device::flex();
        let cfg = ModelConfig {
            vocab_size: 48,
            n_layers: 2,
            d_model: 32,
            n_heads: 4,
            ffn_hidden: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.02,
        };
        let model = RiverLongModel::new(&cfg, &device);
        let prompt = vec![2u32, 7, 15, 31, 4];

        // Reference: uncached full-sequence greedy forward
        let mut ref_ids = prompt.clone();
        for _ in 0..10 {
            let s = ref_ids.len();
            let x = Tensor::<2, Int>::from_data(
                TensorData::new(ref_ids.iter().map(|&t| t as i64).collect(), [1, s]),
                &device,
            );
            let logits = model.forward(x);
            let [_, _, v] = logits.dims();
            let next_t = logits
                .slice([0..1, (s - 1)..s, 0..v])
                .argmax(2)
                .into_scalar::<i64>() as u32;
            ref_ids.push(next_t);
        }

        // Cached: prefill + token-by-token decode
        let mut cached_ids = prompt.clone();
        let mut caches = Vec::new();
        let x0 = Tensor::<2, Int>::from_data(
            TensorData::new(cached_ids.iter().map(|&t| t as i64).collect(), [1, prompt.len()]),
            &device,
        );
        let l0 = model.forward_cached(x0, &mut caches);
        let [_, s0, v] = l0.dims();
        let mut next_t = l0
            .slice([0..1, (s0 - 1)..s0, 0..v])
            .argmax(2)
            .into_scalar::<i64>() as u32;
        cached_ids.push(next_t);

        for _ in 1..10 {
            let xt = Tensor::<2, Int>::from_data(TensorData::new(vec![next_t as i64], [1, 1]), &device);
            let lt = model.forward_cached(xt, &mut caches);
            next_t = lt.argmax(2).into_scalar::<i64>() as u32;
            cached_ids.push(next_t);
        }

        assert_eq!(cached_ids, ref_ids, "KV-cache greedy must match full forward token-for-token");
    }

    #[test]
    fn test_sampling_greedy_and_repetition_penalty() {
        let logits = [1.0f32, 3.0, 2.5];
        let mut rng = 42u64;
        let greedy = InferConfig {
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &[1], &greedy, &mut rng), 1);

        // Penalizing token 1 (3.0 / 1.5 = 2.0 < 2.5) switches winner to token 2
        let penalized = InferConfig {
            temperature: 0.0,
            repetition_penalty: 1.5,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &[1], &penalized, &mut rng), 2);
    }
}
