use crate::config::ModelConfig;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Int, TensorData};

/// Precompute deterministic RoPE cos/sin caches of shape [max_seq_len, head_dim / 2].
fn build_rope_cache(
    max_seq_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let half = head_dim / 2;
    let mut cos_vals = Vec::with_capacity(max_seq_len * half);
    let mut sin_vals = Vec::with_capacity(max_seq_len * half);
    for pos in 0..max_seq_len {
        for i in 0..half {
            let inv_freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = (pos as f64) * inv_freq;
            cos_vals.push(angle.cos() as f32);
            sin_vals.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::<2>::from_data(TensorData::new(cos_vals, [max_seq_len, half]), device);
    let sin = Tensor::<2>::from_data(TensorData::new(sin_vals, [max_seq_len, half]), device);
    (cos, sin)
}

/// Apply Rotary Positional Embedding to q or k of shape [B, H, S, D_k] starting at `offset`.
fn apply_rope(x: Tensor<4>, cos: Tensor<2>, sin: Tensor<2>, offset: usize) -> Tensor<4> {
    let [b, h, s, dk] = x.dims();
    let half = dk / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..s, 0..half]);
    let x2 = x.slice([0..b, 0..h, 0..s, half..dk]);

    let c = cos.slice([offset..offset + s, 0..half]).reshape([1, 1, s, half]);
    let sn = sin.slice([offset..offset + s, 0..half]).reshape([1, 1, s, half]);

    let r1 = x1.clone() * c.clone() - x2.clone() * sn.clone();
    let r2 = x1 * sn + x2 * c;
    Tensor::cat(vec![r1, r2], 3)
}

/// Upper-triangular causal mask [1, 1, S, S] with 0.0 on/below diagonal and -1e9 above.
fn build_causal_mask(seq_len: usize, device: &Device) -> Tensor<4> {
    let mut vals = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            vals[i * seq_len + j] = -1e9;
        }
    }
    Tensor::<4>::from_data(TensorData::new(vals, [1, 1, seq_len, seq_len]), device)
}

#[derive(Module, Debug)]
pub struct CausalSelfAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let init = Initializer::Normal {
            mean: 0.0,
            std: cfg.init_std,
        };
        let resid_init = Initializer::Normal {
            mean: 0.0,
            std: cfg.init_std / (2.0 * cfg.n_layers as f64).sqrt(),
        };
        let mk = |initer: Initializer| {
            LinearConfig::new(d, d)
                .with_bias(false)
                .with_initializer(initer)
                .init(device)
        };
        Self {
            q_proj: mk(init.clone()),
            k_proj: mk(init.clone()),
            v_proj: mk(init),
            o_proj: mk(resid_init),
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim(),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<3>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        causal_mask: Tensor<4>,
    ) -> Tensor<3> {
        let [b, s, d] = x.dims();
        let h = self.n_heads;
        let dk = self.head_dim;

        let q = self
            .q_proj
            .forward(x.clone())
            .reshape([b, s, h, dk])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(x.clone())
            .reshape([b, s, h, dk])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x)
            .reshape([b, s, h, dk])
            .swap_dims(1, 2);

        let q = apply_rope(q, cos.clone(), sin.clone(), 0);
        let k = apply_rope(k, cos, sin, 0);

        let scale = (dk as f32).sqrt().recip();
        let scores = q.matmul(k.transpose()) * scale + causal_mask;
        let probs = softmax(scores, 3);
        let out = probs.matmul(v).swap_dims(1, 2).reshape([b, s, d]);
        self.o_proj.forward(out)
    }

    /// Inference-only attention with KV-cache (prefill when cache is None, decode when s == 1).
    #[allow(dead_code)]
    pub fn forward_cached(
        &self,
        x: Tensor<3>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        cache: &mut Option<(Tensor<4>, Tensor<4>)>,
    ) -> Tensor<3> {
        let [b, s, d] = x.dims();
        let h = self.n_heads;
        let dk = self.head_dim;
        let past_len = cache.as_ref().map_or(0, |(kc, _)| kc.dims()[2]);

        let q = self.q_proj.forward(x.clone()).reshape([b, s, h, dk]).swap_dims(1, 2);
        let k = self.k_proj.forward(x.clone()).reshape([b, s, h, dk]).swap_dims(1, 2);
        let v = self.v_proj.forward(x).reshape([b, s, h, dk]).swap_dims(1, 2);

        let q = apply_rope(q, cos.clone(), sin.clone(), past_len);
        let k = apply_rope(k, cos, sin, past_len);

        let (k, v) = match cache.take() {
            Some((kp, vp)) => (Tensor::cat(vec![kp, k], 2), Tensor::cat(vec![vp, v], 2)),
            None => (k, v),
        };
        *cache = Some((k.clone(), v.clone()));

        let scale = (dk as f32).sqrt().recip();
        let mut scores = q.matmul(k.transpose()) * scale;
        if s > 1 {
            let dev = scores.device();
            scores = scores + build_causal_mask(s, &dev);
        }
        let out = softmax(scores, 3).matmul(v).swap_dims(1, 2).reshape([b, s, d]);
        self.o_proj.forward(out)
    }
}

#[derive(Module, Debug)]
pub struct SwiGluFfn {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl SwiGluFfn {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let init = Initializer::Normal {
            mean: 0.0,
            std: cfg.init_std,
        };
        let resid_init = Initializer::Normal {
            mean: 0.0,
            std: cfg.init_std / (2.0 * cfg.n_layers as f64).sqrt(),
        };
        Self {
            gate_proj: LinearConfig::new(cfg.d_model, cfg.ffn_hidden)
                .with_bias(false)
                .with_initializer(init.clone())
                .init(device),
            up_proj: LinearConfig::new(cfg.d_model, cfg.ffn_hidden)
                .with_bias(false)
                .with_initializer(init)
                .init(device),
            down_proj: LinearConfig::new(cfg.ffn_hidden, cfg.d_model)
                .with_bias(false)
                .with_initializer(resid_init)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gate = silu(self.gate_proj.forward(x.clone()));
        let up = self.up_proj.forward(x);
        self.down_proj.forward(gate * up)
    }
}

#[derive(Module, Debug)]
pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub attn: CausalSelfAttention,
    pub norm2: RmsNorm,
    pub ffn: SwiGluFfn,
}

impl TransformerBlock {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        Self {
            norm1: RmsNormConfig::new(cfg.d_model)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            attn: CausalSelfAttention::new(cfg, device),
            norm2: RmsNormConfig::new(cfg.d_model)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            ffn: SwiGluFfn::new(cfg, device),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<3>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        causal_mask: Tensor<4>,
    ) -> Tensor<3> {
        let h = x.clone() + self.attn.forward(self.norm1.forward(x), cos, sin, causal_mask);
        h.clone() + self.ffn.forward(self.norm2.forward(h))
    }

    #[allow(dead_code)]
    pub fn forward_cached(
        &self,
        x: Tensor<3>,
        cos: Tensor<2>,
        sin: Tensor<2>,
        cache: &mut Option<(Tensor<4>, Tensor<4>)>,
    ) -> Tensor<3> {
        let h = x.clone() + self.attn.forward_cached(self.norm1.forward(x), cos, sin, cache);
        h.clone() + self.ffn.forward(self.norm2.forward(h))
    }
}

#[derive(Module, Debug)]
pub struct RiverLongModel {
    pub tok_emb: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    rope_cos: Tensor<2>,
    rope_sin: Tensor<2>,
    vocab_size: usize,
    max_seq_len: usize,
}

impl RiverLongModel {
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        cfg.validate().expect("invalid ModelConfig");
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: cfg.init_std,
            })
            .init(device);

        let blocks = (0..cfg.n_layers)
            .map(|_| TransformerBlock::new(cfg, device))
            .collect();

        let final_norm = RmsNormConfig::new(cfg.d_model)
            .with_epsilon(cfg.rms_norm_eps)
            .init(device);

        let (rope_cos, rope_sin) =
            build_rope_cache(cfg.max_seq_len, cfg.head_dim(), cfg.rope_theta, device);

        Self {
            tok_emb,
            blocks,
            final_norm,
            rope_cos,
            rope_sin,
            vocab_size: cfg.vocab_size,
            max_seq_len: cfg.max_seq_len,
        }
    }

    /// Forward pass returning unnormalized logits [B, S, V] with Weight Tying (W_lm = E^T).
    pub fn forward(&self, input_ids: Tensor<2, Int>) -> Tensor<3> {
        let [b, s] = input_ids.dims();
        assert!(
            s <= self.max_seq_len,
            "seq_len {s} exceeds max_seq_len {}",
            self.max_seq_len
        );
        let device = input_ids.device();
        let causal_mask = build_causal_mask(s, &device);

        let mut h = self.tok_emb.forward(input_ids);
        for block in &self.blocks {
            h = block.forward(
                h,
                self.rope_cos.clone(),
                self.rope_sin.clone(),
                causal_mask.clone(),
            );
        }
        let h = self.final_norm.forward(h);

        // Weight Tying: reuse token embedding matrix [V, d] transposed -> [d, V]
        let [_, _, d] = h.dims();
        let w_lm = self.tok_emb.weight.val().transpose();
        h.reshape([b * s, d])
            .matmul(w_lm)
            .reshape([b, s, self.vocab_size])
    }

    /// Inference forward pass using per-layer KV-caches; returns logits [B, S, V].
    #[allow(dead_code)]
    pub fn forward_cached(
        &self,
        input_ids: Tensor<2, Int>,
        caches: &mut Vec<Option<(Tensor<4>, Tensor<4>)>>,
    ) -> Tensor<3> {
        let [b, s] = input_ids.dims();
        if caches.is_empty() {
            caches.resize_with(self.blocks.len(), || None);
        }
        let past_len = caches[0].as_ref().map_or(0, |(kc, _)| kc.dims()[2]);
        assert!(
            past_len + s <= self.max_seq_len,
            "total_len {} exceeds max_seq_len {}",
            past_len + s,
            self.max_seq_len
        );

        let mut h = self.tok_emb.forward(input_ids);
        for (block, cache) in self.blocks.iter().zip(caches.iter_mut()) {
            h = block.forward_cached(h, self.rope_cos.clone(), self.rope_sin.clone(), cache);
        }
        let h = self.final_norm.forward(h);
        let [_, _, d] = h.dims();
        let w_lm = self.tok_emb.weight.val().transpose();
        h.reshape([b * s, d])
            .matmul(w_lm)
            .reshape([b, s, self.vocab_size])
    }

    /// Causal LM Cross-Entropy loss over flattened [B*S, V] logits and [B*S] targets.
    pub fn forward_loss(&self, input_ids: Tensor<2, Int>, targets: Tensor<2, Int>) -> Tensor<1> {
        let [b, s] = targets.dims();
        let logits = self.forward(input_ids).reshape([b * s, self.vocab_size]);
        let flat_targets = targets.reshape([b * s]);
        let loss_fn = CrossEntropyLossConfig::new().init(&logits.device());
        loss_fn.forward(logits, flat_targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteFallbackCodec;
    use burn::optim::{AdamWConfig, GradientsParams};

    #[test]
    fn test_param_count_5_scales() {
        assert_eq!(ModelConfig::preset_1m().param_count(), 1_090_432);
        assert_eq!(ModelConfig::preset_10m().param_count(), 10_621_184);
        assert_eq!(ModelConfig::preset_50m().param_count(), 49_295_872);
        assert_eq!(ModelConfig::preset_100m().param_count(), 97_536_768);
        assert_eq!(ModelConfig::preset_350m().param_count(), 341_885_952);

        let device = Device::flex();
        let cfg = ModelConfig::preset_1m();
        let model = RiverLongModel::new(&cfg, &device);
        assert_eq!(model.num_params(), cfg.param_count());
    }

    #[test]
    fn test_causal_mask_no_future_leakage() {
        let device = Device::flex();
        let cfg = ModelConfig {
            vocab_size: 32,
            n_layers: 2,
            d_model: 16,
            n_heads: 2,
            ffn_hidden: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.02,
        };
        let model = RiverLongModel::new(&cfg, &device);

        let x1 = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 5, 9, 12], [1, 4]), &device);
        let x2 = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 5, 9, 27], [1, 4]), &device);

        let y1: Vec<f32> = model
            .forward(x1)
            .slice([0..1, 0..3, 0..32])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let y2: Vec<f32> = model
            .forward(x2)
            .slice([0..1, 0..3, 0..32])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let max_diff = y1
            .iter()
            .zip(y2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "causal mask leaked future token: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_finite_diff_grad_and_all_params_have_grad() {
        let device = Device::flex().autodiff();
        let cfg = ModelConfig {
            vocab_size: 16,
            n_layers: 1,
            d_model: 8,
            n_heads: 2,
            ffn_hidden: 16,
            max_seq_len: 8,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.05,
        };
        let model = RiverLongModel::new(&cfg, &device);
        let x = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 3, 7, 2], [1, 4]), &device);
        let y = Tensor::<2, Int>::from_data(TensorData::new(vec![3i64, 7, 2, 5], [1, 4]), &device);

        let loss = model.forward_loss(x.clone(), y.clone());
        let grads = loss.backward();

        // Verify every key parameter group received a finite gradient
        let check_grad = |name: &str, t: &burn::module::Param<Tensor<2>>| {
            let g = t
                .grad(&grads)
                .unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals: Vec<f32> = g.into_data().try_to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite grad in {name}"
            );
            assert!(
                vals.iter().any(|v| v.abs() > 0.0),
                "all-zero grad in {name}"
            );
        };
        check_grad("tok_emb", &model.tok_emb.weight);
        check_grad("attn.q_proj", &model.blocks[0].attn.q_proj.weight);
        check_grad("attn.k_proj", &model.blocks[0].attn.k_proj.weight);
        check_grad("attn.v_proj", &model.blocks[0].attn.v_proj.weight);
        check_grad("attn.o_proj", &model.blocks[0].attn.o_proj.weight);
        check_grad("ffn.gate_proj", &model.blocks[0].ffn.gate_proj.weight);
        check_grad("ffn.up_proj", &model.blocks[0].ffn.up_proj.weight);
        check_grad("ffn.down_proj", &model.blocks[0].ffn.down_proj.weight);

        // Numerical finite-difference check on tok_emb[1, 0] (exercising both embedding + tied head!)
        let autograd_g: f32 = model
            .tok_emb
            .weight
            .grad(&grads)
            .unwrap()
            .slice([1..2, 0..1])
            .into_scalar::<f32>();

        let eps = 1e-3f32;
        let eval_perturbed = |delta: f32| -> f32 {
            let mut m = model.clone();
            let mut data: Vec<f32> = m
                .tok_emb
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            data[1 * cfg.d_model] += delta;
            let new_w = Tensor::<2>::from_data(
                TensorData::new(data, [cfg.vocab_size, cfg.d_model]),
                &device,
            );
            m.tok_emb.weight = burn::module::Param::from_tensor(new_w);
            m.forward_loss(x.clone(), y.clone()).into_scalar::<f32>()
        };
        let num_g = (eval_perturbed(eps) - eval_perturbed(-eps)) / (2.0 * eps);
        let rel_err = (autograd_g - num_g).abs() / num_g.abs().max(autograd_g.abs()).max(1e-6);
        assert!(
            rel_err < 2e-2,
            "finite-diff mismatch: autograd={autograd_g}, numeric={num_g}, rel_err={rel_err}"
        );
    }

    #[test]
    fn test_overfit_one_batch() {
        let device = Device::flex().autodiff();
        let cfg = ModelConfig {
            vocab_size: ByteFallbackCodec::VOCAB_SIZE,
            n_layers: 2,
            d_model: 64,
            n_heads: 4,
            ffn_hidden: 192,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.02,
        };
        let mut model = RiverLongModel::new(&cfg, &device);
        let mut optim = AdamWConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.95)
            .with_weight_decay(0.0)
            .init();

        let text = "Tôi đang học Rust để tự xây dựng mô hình ngôn ngữ tiếng Việt từ con số không.";
        let tokens = ByteFallbackCodec::encode(text, true);
        let seq_len = 32;
        let x_vec: Vec<i64> = tokens[0..seq_len].iter().map(|&t| t as i64).collect();
        let y_vec: Vec<i64> = tokens[1..=seq_len].iter().map(|&t| t as i64).collect();
        let x = Tensor::<2, Int>::from_data(TensorData::new(x_vec, [1, seq_len]), &device);
        let y = Tensor::<2, Int>::from_data(TensorData::new(y_vec, [1, seq_len]), &device);

        let mut last_loss = f32::INFINITY;
        for step in 0..200 {
            let loss = model.forward_loss(x.clone(), y.clone());
            last_loss = loss.clone().into_scalar::<f32>();
            assert!(last_loss.is_finite(), "non-finite loss at step {step}");
            if last_loss < 0.05 {
                break;
            }
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(3e-3, model, grads);
        }
        assert!(
            last_loss < 0.05,
            "failed to overfit single batch: final loss = {last_loss}"
        );
    }
}
