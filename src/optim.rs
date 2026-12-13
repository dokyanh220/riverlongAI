use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;

/// Linear warmup followed by cosine decay down to `min_lr`.
pub fn lr_at_step(
    step: usize,
    warmup_steps: usize,
    max_steps: usize,
    peak_lr: f64,
    min_lr: f64,
) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        return peak_lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_steps = max_steps.saturating_sub(warmup_steps).max(1) as f64;
    let progress = (step.saturating_sub(warmup_steps) as f64 / decay_steps).clamp(0.0, 1.0);
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

pub fn build_adamw(weight_decay: f32) -> ModuleOptimizer {
    AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(0.95)
        .with_epsilon(1e-8)
        .with_weight_decay(weight_decay)
        .init()
}

struct NormVisitor<'a> {
    grads: &'a GradientsParams,
    sum_sq: f64,
    non_finite: bool,
}

impl ModuleVisitor for NormVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = self.grads.get::<D>(param.id) {
            let sq = g.powf_scalar(2.0).sum().into_scalar::<f32>() as f64;
            if !sq.is_finite() {
                self.non_finite = true;
            } else {
                self.sum_sq += sq;
            }
        }
    }
}

struct ScaleVisitor<'a> {
    grads: &'a mut GradientsParams,
    scale: f32,
}

impl ModuleVisitor for ScaleVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = self.grads.remove::<D>(param.id) {
            self.grads.register::<D>(param.id, g * self.scale);
        }
    }
}

/// Global L2 norm check + pre-step non-finite guard + norm clipping.
/// Returns `None` if any gradient is NaN or Inf so caller skips `optimizer.step`.
pub fn clip_and_check_grads<M: Module>(
    model: &M,
    mut grads: GradientsParams,
    max_norm: f32,
) -> Option<(GradientsParams, f32)> {
    let mut norm_v = NormVisitor {
        grads: &grads,
        sum_sq: 0.0,
        non_finite: false,
    };
    model.visit(&mut norm_v);

    let global_norm = norm_v.sum_sq.sqrt() as f32;
    if norm_v.non_finite || !global_norm.is_finite() {
        return None;
    }
    if max_norm > 0.0 && global_norm > max_norm {
        let scale = max_norm / global_norm;
        let mut scale_v = ScaleVisitor {
            grads: &mut grads,
            scale,
        };
        model.visit(&mut scale_v);
    }
    Some((grads, global_norm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::model::RiverLongModel;
    use burn::tensor::{Device, Int, TensorData};

    #[test]
    fn test_lr_schedule() {
        let l0 = lr_at_step(0, 10, 100, 1e-3, 1e-4);
        assert!((l0 - 1e-4).abs() < 1e-9);
        let l_peak = lr_at_step(9, 10, 100, 1e-3, 1e-4);
        assert!((l_peak - 1e-3).abs() < 1e-9);
        let l_mid = lr_at_step(55, 10, 100, 1e-3, 1e-4);
        assert!((l_mid - 5.5e-4).abs() < 1e-9);
        let l_end = lr_at_step(100, 10, 100, 1e-3, 1e-4);
        assert!((l_end - 1e-4).abs() < 1e-9);
    }

    #[test]
    fn test_clip_and_non_finite_guard() {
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
            init_std: 0.2,
        };
        let model = RiverLongModel::new(&cfg, &device);
        let x = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 2, 3, 4], [1, 4]), &device);
        let y = Tensor::<2, Int>::from_data(TensorData::new(vec![2i64, 3, 4, 5], [1, 4]), &device);

        // Scale loss up so raw grad norm > 1.0
        let loss = model.forward_loss(x, y) * 100.0;
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let (clipped, raw_norm) =
            clip_and_check_grads(&model, grads, 1.0).expect("finite grads should pass");
        assert!(raw_norm > 1.0, "expected raw_norm > 1.0, got {raw_norm}");

        let (_, clipped_norm) =
            clip_and_check_grads(&model, clipped, 1.0).expect("clipped grads should pass");
        assert!(
            (clipped_norm - 1.0).abs() < 1e-3,
            "expected clipped_norm ~ 1.0, got {clipped_norm}"
        );

        // Inject NaN into tok_emb grad -> guard must return None
        let mut bad_grads = GradientsParams::new();
        let nan_tensor = Tensor::<2>::from_data(
            TensorData::new(vec![f32::NAN; cfg.vocab_size * cfg.d_model], [cfg.vocab_size, cfg.d_model]),
            &device,
        );
        bad_grads.register(model.tok_emb.weight.id, nan_tensor);
        assert!(clip_and_check_grads(&model, bad_grads, 1.0).is_none());
    }
}
