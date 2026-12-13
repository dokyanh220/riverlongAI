mod checkpoint;
mod config;
mod data;
mod eval;
mod model;
mod optim;
mod tokenizer;
mod train;

use crate::tokenizer::DynResult;
use burn::prelude::*;
use burn::tensor::Device;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

fn run_bench() {
    #[cfg(feature = "cuda")]
    let (name, device) = ("CUDA:0", Device::cuda(0).autodiff());
    #[cfg(not(feature = "cuda"))]
    let (name, device) = ("CPU (burn-flex)", Device::flex().autodiff());

    let n = 1024;
    let x = Tensor::<2>::ones([n, n], &device);
    let w = (Tensor::<2>::ones([n, n], &device) * 0.001).require_grad();

    for _ in 0..10 {
        let loss = x.clone().matmul(w.clone()).powf_scalar(2.0).mean();
        let _grads = loss.backward();
        let _ = loss.into_scalar::<f32>();
    }

    let steps = 40;
    let t0 = Instant::now();
    let mut last_loss = 0.0f32;
    let mut grad_sample = 0.0f32;

    for _ in 0..steps {
        let loss = x.clone().matmul(w.clone()).powf_scalar(2.0).mean();
        let grads = loss.backward();
        last_loss = loss.into_scalar::<f32>();
        let gw = w.grad(&grads).expect("w phải có gradient");
        grad_sample = gw.slice([0..1, 0..1]).into_scalar::<f32>();
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let ms_per_step = (elapsed * 1000.0) / steps as f64;
    let gflops = (6.0 * (n as f64).powi(3) * steps as f64) / (elapsed * 1e9);

    assert!(
        last_loss.is_finite() && grad_sample.is_finite(),
        "Phát hiện NaN/Inf!"
    );
    println!(
        "[{name}] steps={steps} | {ms_per_step:.2} ms/step | ~{gflops:.1} GFLOPS | loss={last_loss:.6} | grad[0,0]={grad_sample:.6}"
    );
}

fn cmd_train_tok(args: &[String]) -> DynResult<()> {
    if args.len() < 3 {
        return Err(
            "Usage: train-tok <vocab_size> <out_tokenizer.json> <input1> [input2 ...]".into(),
        );
    }
    let vocab_size: usize = args[0].parse()?;
    let out_path = PathBuf::from(&args[1]);
    let inputs: Vec<PathBuf> = args[2..].iter().map(PathBuf::from).collect();

    let raw_docs = data::read_raw_docs(&inputs)?;
    let mut seen = HashSet::new();
    let mut train_docs = Vec::new();
    let mut probe_docs = Vec::new();
    for raw in raw_docs {
        let res = data::clean_document(&raw, 250);
        if !res.kept || !seen.insert(res.doc_hash) {
            continue;
        }
        match res.split {
            data::Split::Train => train_docs.push(res.text),
            data::Split::Val if probe_docs.len() < 60 => probe_docs.push(res.text),
            _ => {}
        }
    }

    let tok = tokenizer::train_vn_bpe(&train_docs, vocab_size, 3, &out_path)?;
    let audit = tokenizer::audit_tokenizer(&tok, &probe_docs)?;
    println!("{}", serde_json::to_string_pretty(&audit)?);
    Ok(())
}

fn cmd_audit_tok(args: &[String]) -> DynResult<()> {
    if args.is_empty() {
        return Err("Usage: audit-tok <tokenizer.json>".into());
    }
    let tok = tokenizer::load_tokenizer(&PathBuf::from(&args[0]))?;
    let audit = tokenizer::audit_tokenizer(&tok, &[])?;
    println!("{}", serde_json::to_string_pretty(&audit)?);
    Ok(())
}

fn cmd_prep(args: &[String]) -> DynResult<()> {
    if args.len() < 3 {
        return Err("Usage: prep <tokenizer.json> <out_dir> <input1> [input2 ...]".into());
    }
    let tok_path = PathBuf::from(&args[0]);
    let out_dir = PathBuf::from(&args[1]);
    let inputs: Vec<PathBuf> = args[2..].iter().map(PathBuf::from).collect();

    let ledger = data::pack_corpus(&inputs, &tok_path, &out_dir, 250)?;
    println!("{}", serde_json::to_string_pretty(&ledger)?);
    Ok(())
}

fn cmd_info(args: &[String]) -> DynResult<()> {
    let target = args.first().map(|s| s.as_str()).unwrap_or("50m");
    let cfg = if target.ends_with(".toml") {
        config::ModelConfig::load_toml(&PathBuf::from(target))?
    } else {
        config::ModelConfig::from_preset(target)?
    };
    let n = cfg.param_count();
    let fp32_mib = (n as f64 * 4.0) / (1024.0 * 1024.0);
    let fp16_mib = (n as f64 * 2.0) / (1024.0 * 1024.0);
    println!(
        "Preset/Config: {target}\n  V={} L={} d={} h={} (dk={}) d_ff={} S={}\n  Exact params (tied): {} ({:.2}M)\n  Weights: FP32={:.2} MiB | FP16={:.2} MiB",
        cfg.vocab_size,
        cfg.n_layers,
        cfg.d_model,
        cfg.n_heads,
        cfg.head_dim(),
        cfg.ffn_hidden,
        cfg.max_seq_len,
        n,
        n as f64 / 1e6,
        fp32_mib,
        fp16_mib
    );
    Ok(())
}

fn default_device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0).autodiff();
    #[cfg(not(feature = "cuda"))]
    return Device::flex().autodiff();
}

fn cmd_train(args: &[String]) -> DynResult<()> {
    if args.is_empty() {
        return Err("Usage: train <config.toml> [--resume <ckpt_dir>]".into());
    }
    let cfg_path = PathBuf::from(&args[0]);
    let mut resume_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--resume" && i + 1 < args.len() {
            resume_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            return Err(format!("Unknown train flag: {}", args[i]).into());
        }
    }

    let cfg = config::RunConfig::load_toml(&cfg_path)?;
    let device = default_device();
    train::run_train(&cfg, resume_dir.as_deref(), &device)
}

fn cmd_eval(args: &[String]) -> DynResult<()> {
    if args.len() < 3 {
        return Err("Usage: eval <config.toml> <ckpt_dir> <tokenizer.json>".into());
    }
    let device = default_device();
    let report = eval::run_eval_suite(
        &PathBuf::from(&args[0]),
        &PathBuf::from(&args[1]),
        &PathBuf::from(&args[2]),
        &device,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> DynResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        None | Some("bench") => {
            run_bench();
            Ok(())
        }
        Some("info") => cmd_info(&args[1..]),
        Some("train-tok") => cmd_train_tok(&args[1..]),
        Some("audit-tok") => cmd_audit_tok(&args[1..]),
        Some("prep") => cmd_prep(&args[1..]),
        Some("train") => cmd_train(&args[1..]),
        Some("eval") => cmd_eval(&args[1..]),
        Some(other) => Err(format!(
            "Unknown subcommand '{other}'. Available: bench | info | train-tok | audit-tok | prep | train | eval"
        )
        .into()),
    }
}
