use crate::model::RiverLongModel;
use crate::tokenizer::DynResult;
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointMeta {
    pub step: usize,
    pub tokens_seen: u64,
    pub best_val_loss: Option<f32>,
}

fn replace_file_atomic(tmp: &Path, dst: &Path) -> DynResult<()> {
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    fs::rename(tmp, dst)?;
    Ok(())
}

fn prune_old_checkpoints(out_dir: &Path, max_keep: usize) -> DynResult<()> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(out_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("ckpt_step_") && !n.ends_with(".tmp"))
        })
        .collect();
    dirs.sort();
    let keep = max_keep.max(1);
    if dirs.len() > keep {
        for old in &dirs[..dirs.len() - keep] {
            let _ = fs::remove_dir_all(old);
        }
    }
    Ok(())
}

pub fn save_atomic(
    out_dir: &Path,
    step: usize,
    model: &RiverLongModel,
    optim: &ModuleOptimizer,
    meta: &CheckpointMeta,
    max_keep: usize,
) -> DynResult<PathBuf> {
    fs::create_dir_all(out_dir)?;
    let final_name = format!("ckpt_step_{step:06}");
    let tmp_dir = out_dir.join(format!("{final_name}.tmp"));
    let final_dir = out_dir.join(&final_name);

    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;

    model.clone().save_file(tmp_dir.join("model.bpk"))?;
    optim.save(tmp_dir.join("optim.bpk"))?;
    let meta_json = serde_json::to_string_pretty(meta)?;
    fs::write(tmp_dir.join("meta.json"), format!("{meta_json}\n"))?;

    if final_dir.exists() {
        fs::remove_dir_all(&final_dir)?;
    }
    fs::rename(&tmp_dir, &final_dir)?;

    let latest_tmp = out_dir.join("LATEST.tmp");
    fs::write(&latest_tmp, format!("{final_name}\n"))?;
    replace_file_atomic(&latest_tmp, &out_dir.join("LATEST"))?;

    prune_old_checkpoints(out_dir, max_keep)?;
    Ok(final_dir)
}

pub fn load_checkpoint(
    ckpt_dir: &Path,
    model: RiverLongModel,
    optim: ModuleOptimizer,
) -> DynResult<(RiverLongModel, ModuleOptimizer, CheckpointMeta)> {
    let model = model.try_load_file(ckpt_dir.join("model.bpk"))?;
    let optim = optim.load(ckpt_dir.join("optim.bpk"))?;
    let meta_str = fs::read_to_string(ckpt_dir.join("meta.json"))?;
    let meta: CheckpointMeta = serde_json::from_str(&meta_str)?;
    Ok((model, optim, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::optim::build_adamw;
    use burn::tensor::{Device, Int, Tensor, TensorData};

    #[test]
    fn test_checkpoint_save_load_and_prune() {
        let device = Device::flex().autodiff();
        let cfg = ModelConfig {
            vocab_size: 32,
            n_layers: 1,
            d_model: 16,
            n_heads: 2,
            ffn_hidden: 32,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.02,
        };
        let model = RiverLongModel::new(&cfg, &device);
        let optim = build_adamw(0.1);

        let base = std::env::temp_dir().join(format!("riverlong_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        for step in [1usize, 2, 3] {
            let meta = CheckpointMeta {
                step,
                tokens_seen: (step as u64) * 64,
                best_val_loss: Some(3.5 - step as f32 * 0.1),
            };
            save_atomic(&base, step, &model, &optim, &meta, 2).expect("save_atomic");
        }

        assert!(!base.join("ckpt_step_000001").exists());
        assert!(base.join("ckpt_step_000002").exists());
        assert!(base.join("ckpt_step_000003").exists());
        assert_eq!(
            fs::read_to_string(base.join("LATEST")).unwrap().trim(),
            "ckpt_step_000003"
        );

        let fresh_model = RiverLongModel::new(&cfg, &device);
        let fresh_optim = build_adamw(0.1);
        let (loaded_model, _loaded_optim, meta) =
            load_checkpoint(&base.join("ckpt_step_000003"), fresh_model, fresh_optim)
                .expect("load_checkpoint");
        assert_eq!(meta.step, 3);
        assert_eq!(meta.tokens_seen, 192);

        let x = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64, 5, 9, 12], [1, 4]), &device);
        let y_orig: Vec<f32> = model.forward(x.clone()).into_data().try_to_vec::<f32>().unwrap();
        let y_load: Vec<f32> = loaded_model.forward(x).into_data().try_to_vec::<f32>().unwrap();
        let max_diff = y_orig
            .iter()
            .zip(y_load.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "loaded weights mismatch: max_diff={max_diff}");

        let _ = fs::remove_dir_all(&base);
    }
}
