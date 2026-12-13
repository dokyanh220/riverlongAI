use crate::checkpoint::{self, CheckpointMeta};
use crate::config::RunConfig;
use crate::data::{self, SHARD_HEADER_BYTES};
use crate::eval;
use crate::model::RiverLongModel;
use crate::optim;
use crate::tokenizer::DynResult;
use burn::optim::{GradientsAccumulator, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Device, Int, TensorData};
use memmap2::Mmap;
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub struct TokenDataset {
    mmap: Mmap,
    pub seq_len: usize,
    pub num_blocks: usize,
    pub stride: usize,
}

impl TokenDataset {
    pub fn open(path: &Path, seq_len: usize) -> DynResult<Self> {
        let hdr = data::read_shard_header(path)?;
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let n_tokens = hdr.total_tokens as usize;
        let expected_bytes = SHARD_HEADER_BYTES + n_tokens * 2;
        if mmap.len() < expected_bytes {
            return Err(format!(
                "truncated shard {}: expected >= {expected_bytes} bytes, got {}",
                path.display(),
                mmap.len()
            )
            .into());
        }
        if seq_len == 0 || n_tokens <= seq_len {
            return Err(format!("dataset too short ({n_tokens} tokens) for seq_len {seq_len}").into());
        }
        let num_blocks = (n_tokens - 1) / seq_len;
        let mut stride = 1usize;
        if num_blocks > 3 {
            stride = ((num_blocks * 618_033) / 1_000_000).max(1) | 1;
            while gcd(stride, num_blocks) != 1 {
                stride += 2;
            }
        }
        Ok(Self {
            mmap,
            seq_len,
            num_blocks,
            stride,
        })
    }

    #[inline]
    fn get(&self, idx: usize) -> i64 {
        let off = SHARD_HEADER_BYTES + idx * 2;
        u16::from_le_bytes([self.mmap[off], self.mmap[off + 1]]) as i64
    }

    pub fn batch(&self, micro_step: usize, micro_batch: usize, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let s = self.seq_len;
        let mut x_vals = Vec::with_capacity(micro_batch * s);
        let mut y_vals = Vec::with_capacity(micro_batch * s);

        let first_block = (micro_step * micro_batch * self.stride) % self.num_blocks;
        for b in 0..micro_batch {
            let block_idx = (first_block + b * self.stride) % self.num_blocks;
            let start = block_idx * s;
            for k in 0..s {
                x_vals.push(self.get(start + k));
                y_vals.push(self.get(start + k + 1));
            }
        }

        let x = Tensor::<2, Int>::from_data(TensorData::new(x_vals, [micro_batch, s]), device);
        let y = Tensor::<2, Int>::from_data(TensorData::new(y_vals, [micro_batch, s]), device);
        (x, y)
    }
}

#[derive(Serialize)]
struct MetricRow {
    step: usize,
    train_loss: f32,
    grad_norm: f32,
    lr: f64,
    tokens_seen: u64,
    tok_per_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    val_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    perplexity: Option<f32>,
}

pub fn run_train(cfg: &RunConfig, resume_dir: Option<&Path>, device: &Device) -> DynResult<()> {
    let data_dir = Path::new(&cfg.train.data_dir);
    let out_dir = Path::new(&cfg.train.out_dir);
    fs::create_dir_all(out_dir)?;

    let train_ds = TokenDataset::open(&data_dir.join("train.bin"), cfg.model.max_seq_len)?;
    let val_path = data_dir.join("val.bin");
    let val_ds = if val_path.exists() {
        TokenDataset::open(&val_path, cfg.model.max_seq_len).ok()
    } else {
        None
    };

    let mut model = RiverLongModel::new(&cfg.model, device);
    let mut optimizer = optim::build_adamw(cfg.train.weight_decay);
    let mut start_step = 0usize;
    let mut tokens_seen = 0u64;
    let mut best_val_loss: Option<f32> = None;

    if let Some(ckpt_dir) = resume_dir {
        let (m, o, meta) = checkpoint::load_checkpoint(ckpt_dir, model, optimizer)?;
        model = m;
        optimizer = o;
        start_step = meta.step;
        tokens_seen = meta.tokens_seen;
        best_val_loss = meta.best_val_loss;
        println!(
            "Resumed from {} at step={start_step}, tokens_seen={tokens_seen}",
            ckpt_dir.display()
        );
    }

    let mut metrics_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_dir.join("metrics.jsonl"))?;

    let wall_start = Instant::now();
    let tokens_per_step =
        (cfg.train.micro_batch * cfg.train.grad_accum * cfg.model.max_seq_len) as u64;
    let mut accum = GradientsAccumulator::<RiverLongModel>::new();

    for step in start_step..cfg.train.max_steps {
        let step_t0 = Instant::now();
        let mut step_loss = 0.0f64;

        for m in 0..cfg.train.grad_accum {
            let micro_idx = step * cfg.train.grad_accum + m;
            let (x, y) = train_ds.batch(micro_idx, cfg.train.micro_batch, device);
            let loss = model.forward_loss(x, y);
            let raw_loss = loss.clone().into_scalar::<f32>() as f64;
            step_loss += raw_loss / cfg.train.grad_accum as f64;

            let scaled = loss / (cfg.train.grad_accum as f32);
            let grads = GradientsParams::from_grads(scaled.backward(), &model);
            accum.accumulate(&model, grads);
        }

        let grads = accum.grads();
        let cur_step = step + 1;
        let Some((clipped, grad_norm)) =
            optim::clip_and_check_grads(&model, grads, cfg.train.grad_clip)
        else {
            eprintln!("[step {cur_step}] non-finite gradients detected, skipping optimizer step");
            continue;
        };

        let lr = optim::lr_at_step(
            step,
            cfg.train.warmup_steps,
            cfg.train.max_steps,
            cfg.train.peak_lr,
            cfg.train.min_lr,
        );
        model = optimizer.step(lr, model, clipped);
        tokens_seen += tokens_per_step;

        let step_sec = step_t0.elapsed().as_secs_f64().max(1e-6);
        let tok_per_sec = tokens_per_step as f64 / step_sec;
        let train_loss = step_loss as f32;

        let mut val_loss = None;
        let mut perplexity = None;
        let is_last = cur_step == cfg.train.max_steps;
        if let Some(ref vds) = val_ds
            && (cur_step % cfg.train.eval_interval == 0 || is_last)
        {
            let rep = eval::evaluate_val(&model, vds, cfg.train.micro_batch, 16);
            if best_val_loss.is_none_or(|b| rep.val_loss < b) {
                best_val_loss = Some(rep.val_loss);
            }
            val_loss = Some(rep.val_loss);
            perplexity = Some(rep.perplexity);
        }

        let row = MetricRow {
            step: cur_step,
            train_loss,
            grad_norm,
            lr,
            tokens_seen,
            tok_per_sec,
            val_loss,
            perplexity,
        };
        writeln!(metrics_file, "{}", serde_json::to_string(&row)?)?;

        match (val_loss, perplexity) {
            (Some(vl), Some(ppl)) => println!(
                "step {:>5}/{} | loss={train_loss:.4} | val_loss={vl:.4} | ppl={ppl:.2} | gnorm={grad_norm:.3} | lr={lr:.2e} | {:.0} tok/s",
                cur_step, cfg.train.max_steps, tok_per_sec
            ),
            _ => println!(
                "step {:>5}/{} | loss={train_loss:.4} | gnorm={grad_norm:.3} | lr={lr:.2e} | {:.0} tok/s",
                cur_step, cfg.train.max_steps, tok_per_sec
            ),
        }

        let elapsed_hours = wall_start.elapsed().as_secs_f64() / 3600.0;
        let wall_stop = elapsed_hours >= cfg.train.max_wall_hours;
        if cur_step % cfg.train.save_interval == 0 || is_last || wall_stop {
            let meta = CheckpointMeta {
                step: cur_step,
                tokens_seen,
                best_val_loss,
            };
            let ckpt_path = checkpoint::save_atomic(out_dir, cur_step, &model, &optimizer, &meta, 2)?;
            println!("Saved checkpoint -> {}", ckpt_path.display());
            if wall_stop {
                println!("Reached max_wall_hours ({:.2}h), stopping gracefully.", elapsed_hours);
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn test_checkpoint_resume_determinism() {
        let device = Device::flex().autodiff();
        let cfg = ModelConfig {
            vocab_size: 64,
            n_layers: 2,
            d_model: 32,
            n_heads: 4,
            ffn_hidden: 64,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            init_std: 0.02,
        };
        let tmp = std::env::temp_dir().join(format!("riverlong_det_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let shard_path = tmp.join("det.bin");
        let tokens: Vec<u16> = (0..512).map(|i| ((i * 7 + 3) % 64) as u16).collect();
        let mut sw = data::ShardWriter::create(&shard_path, 64, [0u8; 32]).unwrap();
        sw.write_tokens(&tokens).unwrap();
        sw.finish().unwrap();
        let ds = TokenDataset::open(&shard_path, cfg.max_seq_len).unwrap();

        let model_init = RiverLongModel::new(&cfg, &device);

        // Run A: 6 continuous steps
        let mut model_a = model_init.clone();
        let mut opt_a = optim::build_adamw(0.05);
        let mut losses_a = Vec::new();
        for step in 0..6 {
            let (x, y) = ds.batch(step, 2, &device);
            let loss = model_a.forward_loss(x, y);
            losses_a.push(loss.clone().into_scalar::<f32>());
            let grads = GradientsParams::from_grads(loss.backward(), &model_a);
            let (clipped, _) = optim::clip_and_check_grads(&model_a, grads, 1.0).unwrap();
            let lr = optim::lr_at_step(step, 2, 10, 1e-3, 1e-4);
            model_a = opt_a.step(lr, model_a, clipped);
        }

        // Run B: 3 steps -> save atomic -> load into fresh model & optimizer -> 3 resumed steps
        let mut model_b = model_init;
        let mut opt_b = optim::build_adamw(0.05);
        for step in 0..3 {
            let (x, y) = ds.batch(step, 2, &device);
            let loss = model_b.forward_loss(x, y);
            let grads = GradientsParams::from_grads(loss.backward(), &model_b);
            let (clipped, _) = optim::clip_and_check_grads(&model_b, grads, 1.0).unwrap();
            let lr = optim::lr_at_step(step, 2, 10, 1e-3, 1e-4);
            model_b = opt_b.step(lr, model_b, clipped);
        }
        let ckpt = checkpoint::save_atomic(
            &tmp,
            3,
            &model_b,
            &opt_b,
            &CheckpointMeta {
                step: 3,
                tokens_seen: 96,
                best_val_loss: None,
            },
            2,
        )
        .unwrap();

        let (mut model_resumed, mut opt_resumed, meta) = checkpoint::load_checkpoint(
            &ckpt,
            RiverLongModel::new(&cfg, &device),
            optim::build_adamw(0.05),
        )
        .unwrap();
        assert_eq!(meta.step, 3);

        let mut losses_b = Vec::new();
        for step in 3..6 {
            let (x, y) = ds.batch(step, 2, &device);
            let loss = model_resumed.forward_loss(x, y);
            losses_b.push(loss.clone().into_scalar::<f32>());
            let grads = GradientsParams::from_grads(loss.backward(), &model_resumed);
            let (clipped, _) = optim::clip_and_check_grads(&model_resumed, grads, 1.0).unwrap();
            let lr = optim::lr_at_step(step, 2, 10, 1e-3, 1e-4);
            model_resumed = opt_resumed.step(lr, model_resumed, clipped);
        }

        for k in 0..3 {
            let diff = (losses_a[3 + k] - losses_b[k]).abs();
            assert!(
                diff < 1e-5,
                "resume divergence at step {}: cont={} vs resumed={} (diff={diff})",
                4 + k,
                losses_a[3 + k],
                losses_b[k]
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
