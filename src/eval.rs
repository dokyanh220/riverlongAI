use crate::model::RiverLongModel;
use crate::train::TokenDataset;
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub val_loss: f32,
    pub perplexity: f32,
    pub eval_tokens: usize,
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

#[allow(dead_code)]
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
