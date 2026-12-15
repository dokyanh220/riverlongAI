#![allow(dead_code)]

#[path = "../config.rs"]
mod config;
#[path = "../infer.rs"]
mod infer;
#[path = "../model.rs"]
mod model;
#[path = "../tokenizer.rs"]
mod tokenizer;

use crate::infer::InferConfig;
use crate::tokenizer::DynResult;
use burn::tensor::Device;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage: riverlong-infer <config.toml> <ckpt_dir_or_model.bpk> <tokenizer.json> [options]\n\
         Options:\n  \
           --prompt <text>       Run single prompt and exit (omit for interactive REPL)\n  \
           --max-new <n>         Max new tokens (default: 120)\n  \
           --temp <f32>          Temperature, <=0 for greedy (default: 0.7)\n  \
           --top-k <n>           Top-k cutoff, 0 to disable (default: 40)\n  \
           --top-p <f32>         Nucleus top-p (default: 0.9)\n  \
           --rep-penalty <f32>   Repetition penalty (default: 1.15)\n  \
           --seed <u64>          RNG seed (default: 42)"
    );
}

fn run_once(
    model: &model::RiverLongModel,
    tok: &tokenizers::Tokenizer,
    prompt: &str,
    max_seq_len: usize,
    cfg: &InferConfig,
) -> DynResult<()> {
    print!("{prompt}");
    io::stdout().flush()?;
    let t0 = Instant::now();
    let (_, gen_count) = infer::generate_stream(model, tok, prompt, max_seq_len, cfg, |chunk| {
        print!("{chunk}");
        let _ = io::stdout().flush();
    })?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    println!("\n[{gen_count} tokens in {elapsed:.2}s | {:.1} tok/s]", gen_count as f64 / elapsed);
    Ok(())
}

fn main() -> DynResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        print_usage();
        return Err("missing required arguments".into());
    }
    let cfg_path = PathBuf::from(&args[0]);
    let weights_path = PathBuf::from(&args[1]);
    let tok_path = PathBuf::from(&args[2]);

    let mut prompt: Option<String> = None;
    let mut icfg = InferConfig::default();
    let mut i = 3;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args.get(i + 1).ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--prompt" => prompt = Some(val.clone()),
            "--max-new" => icfg.max_new_tokens = val.parse()?,
            "--temp" => icfg.temperature = val.parse()?,
            "--top-k" => icfg.top_k = val.parse()?,
            "--top-p" => icfg.top_p = val.parse()?,
            "--rep-penalty" => icfg.repetition_penalty = val.parse()?,
            "--seed" => icfg.seed = val.parse()?,
            other => return Err(format!("unknown flag: {other}").into()),
        }
        i += 2;
    }

    let run_cfg = config::RunConfig::load_toml(&cfg_path)?;
    run_cfg.model.validate()?;

    #[cfg(feature = "cuda")]
    let device = Device::cuda(0);
    #[cfg(not(feature = "cuda"))]
    let device = Device::flex();

    let model = infer::load_model_weights(&weights_path, &run_cfg.model, &device)?;
    let tok = tokenizer::load_tokenizer(&tok_path)?;

    if let Some(p) = prompt {
        return run_once(&model, &tok, &p, run_cfg.model.max_seq_len, &icfg);
    }

    println!("River Long Interactive Inference (gõ 'exit' để thoát)");
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "exit" | "quit") {
            break;
        }
        run_once(&model, &tok, trimmed, run_cfg.model.max_seq_len, &icfg)?;
    }
    Ok(())
}
