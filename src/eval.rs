use crate::checkpoint;
use crate::config::RunConfig;
use crate::data;
use crate::model::RiverLongModel;
use crate::optim;
use crate::tokenizer::{self, DynResult, EOS_ID};
use crate::train::TokenDataset;
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::{Device, Int, TensorData};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub val_loss: f32,
    pub perplexity: f32,
    pub eval_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeSample {
    pub category: String,
    pub prompt: String,
    pub output: String,
    pub utf8_replacement_rate: f64,
    pub repeated_trigram_fraction: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SuiteReport {
    pub val_loss: f32,
    pub perplexity: f32,
    pub bpb: f32,
    pub bytes_per_token: f64,
    pub mean_repeated_trigram: f64,
    pub max_utf8_replacement_rate: f64,
    pub probes: Vec<ProbeSample>,
}

pub fn bpb_from_loss(loss: f32, bytes_per_token: f64) -> f32 {
    if bytes_per_token <= 0.0 {
        return 0.0;
    }
    ((loss as f64) / (std::f64::consts::LN_2 * bytes_per_token)) as f32
}

pub fn measure_text_quality(text: &str) -> (f64, f64) {
    let chars = text.chars().count();
    let repl = text.chars().filter(|&c| c == '\u{FFFD}').count();
    let utf8_rate = if chars == 0 { 0.0 } else { repl as f64 / chars as f64 };
    (utf8_rate, data::repeated_trigram_fraction(text, 500))
}

pub fn evaluate_val(
    model: &RiverLongModel,
    val_ds: &TokenDataset,
    micro_batch: usize,
    max_batches: usize,
) -> EvalReport {
    let valid_model = model.valid();
    let eval_dev = valid_model.tok_emb.weight.val().device();
    let n_batches = max_batches.max(1).min(val_ds.num_blocks.max(1));

    let mut total_loss = 0.0f64;
    for i in 0..n_batches {
        let (x, y) = val_ds.batch(i, micro_batch, &eval_dev);
        let loss = valid_model.forward_loss(x, y).into_scalar::<f32>() as f64;
        total_loss += loss;
    }

    let val_loss = (total_loss / n_batches as f64) as f32;
    let perplexity = (val_loss as f64).min(20.0).exp() as f32;
    let eval_tokens = n_batches * micro_batch * val_ds.seq_len;
    EvalReport {
        val_loss,
        perplexity,
        eval_tokens,
    }
}

pub fn generate_greedy(
    model: &RiverLongModel,
    prompt_ids: &[u32],
    max_new: usize,
    eos_id: u32,
) -> Vec<u32> {
    let valid_model = model.valid();
    let device = valid_model.tok_emb.weight.val().device();
    let mut ids: Vec<u32> = prompt_ids.to_vec();
    if ids.is_empty() {
        return ids;
    }

    for _ in 0..max_new {
        let cur_len = ids.len();
        let data: Vec<i64> = ids.iter().map(|&t| t as i64).collect();
        let x = Tensor::<2, Int>::from_data(TensorData::new(data, [1, cur_len]), &device);
        let logits = valid_model.forward(x);
        let [_, _, v] = logits.dims();
        let next_t = logits
            .slice([0..1, (cur_len - 1)..cur_len, 0..v])
            .argmax(2)
            .into_scalar::<i64>() as u32;
        ids.push(next_t);
        if next_t == eos_id {
            break;
        }
    }
    ids
}

const DEFAULT_PROBES: [(&str, &str); 15] = [
    ("fact", "Thủ đô của Việt Nam là"),
    ("fact", "Nước sôi ở nhiệt độ tiêu chuẩn là"),
    ("fact", "Một năm dương lịch thông thường có"),
    ("fact", "Trong tiếng Việt, dấu thanh điệu có vai trò"),
    ("fact", "Trái Đất quay quanh Mặt Trời tạo ra"),
    ("math", "Bài toán: Tính 15 + 27. Lời giải:"),
    ("math", "Bài toán: Tính 100 - 37. Lời giải:"),
    ("math", "Bài toán: Tính 12 x 4. Lời giải:"),
    ("math", "Bài toán: Tìm x biết x + 5 = 12. Lời giải:"),
    ("math", "1 + 1 = 2; 2 + 2 = 4; 3 + 3 ="),
    ("reasoning", "Câu hỏi: Vì sao bầu trời có màu xanh? Trả lời:"),
    ("reasoning", "Vì trời mưa rất to suốt nhiều giờ nên đường phố"),
    ("reasoning", "Nếu An cao hơn Bình và Bình cao hơn Chi thì người cao nhất là"),
    ("reasoning", "Để học lập trình Rust hiệu quả, người mới bắt đầu nên"),
    ("reasoning", "Chào bạn, hôm nay công việc của bạn"),
];

pub fn run_eval_suite(
    cfg_path: &Path,
    ckpt_dir: &Path,
    tok_path: &Path,
    device: &Device,
) -> DynResult<SuiteReport> {
    let run_cfg = RunConfig::load_toml(cfg_path)?;
    run_cfg.model.validate()?;

    let tok = tokenizer::load_tokenizer(tok_path)?;
    let audit = tokenizer::audit_tokenizer(&tok, &[])?;

    let val_path = Path::new(&run_cfg.train.data_dir).join("val.bin");
    let val_ds = TokenDataset::open(&val_path, run_cfg.model.max_seq_len)?;

    let (model, _, _) = checkpoint::load_checkpoint(
        ckpt_dir,
        RiverLongModel::new(&run_cfg.model, device),
        optim::build_adamw(run_cfg.train.weight_decay),
    )?;

    let val_rep = evaluate_val(&model, &val_ds, run_cfg.train.micro_batch, 16);
    let bpb = bpb_from_loss(val_rep.val_loss, audit.prose_bytes_per_token);

    let mut probes = Vec::with_capacity(DEFAULT_PROBES.len());
    let mut sum_rep = 0.0f64;
    let mut max_utf8 = 0.0f64;
    for (category, prompt) in DEFAULT_PROBES {
        let enc = tok
            .encode(prompt, false)
            .map_err(|e| format!("encode probe failed: {e}"))?;
        let gen_ids = generate_greedy(&model, enc.get_ids(), 48, EOS_ID);
        let output = tok
            .decode(&gen_ids, true)
            .map_err(|e| format!("decode probe failed: {e}"))?;
        let (utf8_replacement_rate, repeated_trigram_fraction) = measure_text_quality(&output);
        sum_rep += repeated_trigram_fraction;
        max_utf8 = max_utf8.max(utf8_replacement_rate);
        probes.push(ProbeSample {
            category: category.to_string(),
            prompt: prompt.to_string(),
            output,
            utf8_replacement_rate,
            repeated_trigram_fraction,
        });
    }

    Ok(SuiteReport {
        val_loss: val_rep.val_loss,
        perplexity: val_rep.perplexity,
        bpb,
        bytes_per_token: audit.prose_bytes_per_token,
        mean_repeated_trigram: sum_rep / (probes.len().max(1) as f64),
        max_utf8_replacement_rate: max_utf8,
        probes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpb_and_text_quality() {
        let bpb = bpb_from_loss(std::f32::consts::LN_2, 4.0);
        assert!((bpb - 0.25).abs() < 1e-5);

        let bad = "Lỗi \u{FFFD} lặp lại câu này lặp lại câu này lặp lại câu này lặp lại câu này";
        let (utf8_rate, rep_frac) = measure_text_quality(bad);
        assert!(utf8_rate > 0.0);
        assert!(rep_frac > 0.15);

        assert_eq!(DEFAULT_PROBES.len(), 15);
        for cat in ["fact", "math", "reasoning"] {
            assert_eq!(DEFAULT_PROBES.iter().filter(|&&(c, _)| c == cat).count(), 5);
        }
    }
}
