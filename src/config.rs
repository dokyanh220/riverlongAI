use crate::tokenizer::DynResult;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub ffn_hidden: usize,
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_init_std")]
    pub init_std: f64,
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_init_std() -> f64 {
    0.02
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> DynResult<()> {
        if self.vocab_size == 0 || self.n_layers == 0 || self.d_model == 0 || self.n_heads == 0 {
            return Err("vocab_size, n_layers, d_model, n_heads must be > 0".into());
        }
        if self.ffn_hidden == 0 || self.max_seq_len == 0 {
            return Err("ffn_hidden and max_seq_len must be > 0".into());
        }
        if self.d_model % self.n_heads != 0 {
            return Err(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )
            .into());
        }
        if self.head_dim() % 2 != 0 {
            return Err(format!("head_dim ({}) must be even for RoPE", self.head_dim()).into());
        }
        if self.rms_norm_eps <= 0.0 || self.rope_theta <= 0.0 || self.init_std <= 0.0 {
            return Err("rms_norm_eps, rope_theta, init_std must be positive".into());
        }
        Ok(())
    }

    /// Exact parameter count (Weight-Tied Decoder-Only Transformer: Pre-RMSNorm + RoPE + MHA + SwiGLU).
    /// Formula: V*d + L*(4*d^2 + 3*d*d_ff + 2*d) + d
    pub fn param_count(&self) -> usize {
        let emb = self.vocab_size * self.d_model;
        let per_layer =
            4 * self.d_model * self.d_model + 3 * self.d_model * self.ffn_hidden + 2 * self.d_model;
        emb + self.n_layers * per_layer + self.d_model
    }

    pub fn load_toml(path: &Path) -> DynResult<Self> {
        let content = fs::read_to_string(path)?;
        if let Ok(cfg) = toml::from_str::<Self>(&content) {
            cfg.validate()?;
            return Ok(cfg);
        }
        let run: RunConfig = toml::from_str(&content)?;
        run.model.validate()?;
        Ok(run.model)
    }

    pub fn preset_1m() -> Self {
        Self {
            vocab_size: 4096,
            n_layers: 3,
            d_model: 128,
            n_heads: 4,
            ffn_hidden: 320,
            max_seq_len: 256,
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            init_std: default_init_std(),
        }
    }

    pub fn preset_10m() -> Self {
        Self {
            vocab_size: 16384,
            n_layers: 8,
            d_model: 256,
            n_heads: 4,
            ffn_hidden: 704,
            max_seq_len: 512,
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            init_std: default_init_std(),
        }
    }

    pub fn preset_50m() -> Self {
        Self {
            vocab_size: 16384,
            n_layers: 12,
            d_model: 512,
            n_heads: 8,
            ffn_hidden: 1536,
            max_seq_len: 512,
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            init_std: default_init_std(),
        }
    }

    pub fn preset_100m() -> Self {
        Self {
            vocab_size: 16384,
            n_layers: 12,
            d_model: 768,
            n_heads: 12,
            ffn_hidden: 2048,
            max_seq_len: 1024,
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            init_std: default_init_std(),
        }
    }

    pub fn preset_350m() -> Self {
        Self {
            vocab_size: 32768,
            n_layers: 24,
            d_model: 1024,
            n_heads: 16,
            ffn_hidden: 2816,
            max_seq_len: 1024,
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_norm_eps(),
            init_std: default_init_std(),
        }
    }

    pub fn from_preset(name: &str) -> DynResult<Self> {
        let cfg = match name {
            "1m" => Self::preset_1m(),
            "10m" => Self::preset_10m(),
            "50m" => Self::preset_50m(),
            "100m" => Self::preset_100m(),
            "350m" => Self::preset_350m(),
            _ => return Err(format!("Unknown preset '{name}'. Available: 1m, 10m, 50m, 100m, 350m").into()),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub data_dir: String,
    pub out_dir: String,
    pub micro_batch: usize,
    pub grad_accum: usize,
    pub max_steps: usize,
    pub warmup_steps: usize,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub eval_interval: usize,
    pub save_interval: usize,
    pub max_wall_hours: f64,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    pub model: ModelConfig,
    pub train: TrainConfig,
}

impl RunConfig {
    pub fn validate(&self) -> DynResult<()> {
        self.model.validate()?;
        let t = &self.train;
        if t.micro_batch == 0 || t.grad_accum == 0 || t.max_steps == 0 {
            return Err("micro_batch, grad_accum, and max_steps must be >= 1".into());
        }
        if t.peak_lr <= 0.0 || t.min_lr < 0.0 || t.grad_clip <= 0.0 || t.max_wall_hours <= 0.0 {
            return Err("peak_lr, grad_clip, max_wall_hours must be > 0 and min_lr >= 0".into());
        }
        Ok(())
    }

    pub fn load_toml(path: &Path) -> DynResult<Self> {
        let content = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&content)?;
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_all_toml_configs() {
        for p in [
            "configs/1m_cpu_smoke.toml",
            "configs/10m_kaggle_t4.toml",
            "configs/50m_starter.toml",
            "configs/100m_scale.toml",
        ] {
            let cfg = RunConfig::load_toml(Path::new(p))
                .unwrap_or_else(|e| panic!("failed to load {p}: {e}"));
            assert!(cfg.model.param_count() > 0);
        }
    }
}
