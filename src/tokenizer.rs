use serde::Serialize;
use std::error::Error;
use std::fs;
use std::path::Path;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::models::TrainerWrapper;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::digits::Digits;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::{AddedToken, Tokenizer};
use unicode_normalization::UnicodeNormalization;

pub const SPECIAL_TOKENS: [&str; 4] = ["<pad>", "<unk>", "<bos>", "<eos>"];
#[allow(dead_code)]
pub const PAD_ID: u32 = 0;
#[allow(dead_code)]
pub const UNK_ID: u32 = 1;
#[allow(dead_code)]
pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 3;

pub const KIEU_BENCHMARK: &str = "\
Trăm năm trong cõi người ta,
Chữ tài chữ mệnh khéo là ghét nhau.
Trải qua một cuộc bể dâu,
Những điều trông thấy mà đau đớn lòng.
Lạ gì bỉ sắc tư phong,
Trời xanh quen thói má hồng đánh ghen.
Cảo thơm lần giở trước đèn,
Phong tình cổ lục còn truyền sử xanh.
Rằng năm Gia Tĩnh triều Minh,
Bốn phương phẳng lặng, hai kinh vững vàng.
Có nhà viên ngoại họ Vương,
Gia tư nghĩ cũng thường thường bậc trung.
Một trai con thứ rốt lòng,
Vương Quan là chữ, nối dòng nho gia.
Đầu lòng hai ả tố nga,
Thúy Kiều là chị, em là Thúy Vân.
";

/// Zero-dependency UTF-8 byte codec (vocab = 264) for fast CPU unit/smoke tests.
#[allow(dead_code)]
pub struct ByteFallbackCodec;

impl ByteFallbackCodec {
    pub const VOCAB_SIZE: usize = 264;
    pub const OFFSET: u16 = 8;

    pub fn encode(text: &str, add_eos: bool) -> Vec<u16> {
        let normalized: String = text.nfc().collect();
        let mut ids = Vec::with_capacity(normalized.len() + usize::from(add_eos));
        for b in normalized.as_bytes() {
            ids.push(*b as u16 + Self::OFFSET);
        }
        if add_eos {
            ids.push(EOS_ID as u16);
        }
        ids
    }

    pub fn decode(ids: &[u16]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .copied()
            .filter(|&id| (Self::OFFSET..Self::VOCAB_SIZE as u16).contains(&id))
            .map(|id| (id - Self::OFFSET) as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Debug, Serialize)]
pub struct TokenizerAudit {
    pub vocab_size: usize,
    pub kieu_tokens_per_syllable: f64,
    pub kieu_split_syllable_rate: f64,
    pub prose_bytes_per_token: f64,
    pub roundtrip_exact: bool,
}

pub type DynResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Train a Vietnamese-first NFC Byte-Level BPE tokenizer from clean training documents.
pub fn train_vn_bpe(
    docs: &[String],
    vocab_size: usize,
    min_frequency: u64,
    out_path: &Path,
) -> DynResult<Tokenizer> {
    let model = BPE::builder().unk_token("<unk>".to_string()).build()?;
    let mut tok = Tokenizer::new(model);
    tok.with_normalizer(Some(NFC))?;
    tok.with_pre_tokenizer(Some(Sequence::new(vec![
        Digits::new(true).into(),
        ByteLevel::new(false, true, true).into(),
    ])));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));

    let mut trainer = TrainerWrapper::from(
        BpeTrainerBuilder::new()
            .vocab_size(vocab_size)
            .min_frequency(min_frequency)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .special_tokens(
                SPECIAL_TOKENS
                    .iter()
                    .map(|s| AddedToken::from((*s).to_string(), true))
                    .collect(),
            )
            .show_progress(false)
            .build(),
    );

    tok.train(&mut trainer, docs.iter().map(|s| s.as_str()))?;

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    tok.save(out_path, true)?;
    Ok(tok)
}

pub fn load_tokenizer(path: &Path) -> DynResult<Tokenizer> {
    Ok(Tokenizer::from_file(path)?)
}

pub fn audit_tokenizer(tok: &Tokenizer, probe_docs: &[String]) -> DynResult<TokenizerAudit> {
    let trim_chars: &[char] = &['.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']'];
    let syls: Vec<&str> = KIEU_BENCHMARK
        .split_whitespace()
        .map(|w| w.trim_matches(trim_chars))
        .filter(|w| !w.is_empty())
        .collect();

    let mut split_syls = 0usize;
    for s in &syls {
        let enc = tok.encode(format!(" {s}"), false)?;
        if enc.len() > 1 {
            split_syls += 1;
        }
    }
    let kieu_toks = tok.encode(KIEU_BENCHMARK, false)?.len();

    let mut roundtrip_exact = true;
    let kieu_enc = tok.encode(KIEU_BENCHMARK, false)?;
    let kieu_dec = tok.decode(kieu_enc.get_ids(), false)?;
    if kieu_dec != KIEU_BENCHMARK.nfc().collect::<String>() {
        roundtrip_exact = false;
    }

    let (prose_bytes, prose_toks) = if probe_docs.is_empty() {
        (KIEU_BENCHMARK.len(), kieu_toks)
    } else {
        let mut total_bytes = 0usize;
        let mut total_toks = 0usize;
        for (idx, doc) in probe_docs.iter().enumerate() {
            let nfc_doc: String = doc.nfc().collect();
            let enc = tok.encode(nfc_doc.as_str(), false)?;
            total_bytes += nfc_doc.len();
            total_toks += enc.len();
            if idx < 20 {
                let sample: String = nfc_doc.chars().take(1000).collect();
                let s_enc = tok.encode(sample.as_str(), false)?;
                let s_dec = tok.decode(s_enc.get_ids(), false)?;
                if s_dec != sample {
                    roundtrip_exact = false;
                }
            }
        }
        (total_bytes, total_toks)
    };

    let syl_count = syls.len().max(1) as f64;
    Ok(TokenizerAudit {
        vocab_size: tok.get_vocab_size(true),
        kieu_tokens_per_syllable: kieu_toks as f64 / syl_count,
        kieu_split_syllable_rate: split_syls as f64 / syl_count,
        prose_bytes_per_token: prose_bytes as f64 / prose_toks.max(1) as f64,
        roundtrip_exact,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_fallback_nfc_roundtrip() {
        let nfd = "tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t";
        let ids = ByteFallbackCodec::encode(nfd, true);
        assert_eq!(ids.last().copied(), Some(EOS_ID as u16));
        let decoded = ByteFallbackCodec::decode(&ids);
        assert_eq!(decoded, "tiếng Việt");
    }

    #[test]
    fn test_train_vn_bpe_and_kieu_audit() {
        let mut docs = vec![KIEU_BENCHMARK.to_string(); 8];
        docs.push(
            "Ngôn ngữ lập trình Rust giúp xây dựng hệ thống huấn luyện mô hình ngôn ngữ tiếng Việt an toàn bộ nhớ. Năm 2026 có 365 ngày, phép tính 1234 + 5678 = 6912."
                .to_string(),
        );
        let tok_path = std::env::temp_dir().join(format!(
            "riverlong_test_tok_{}.json",
            std::process::id()
        ));

        let tok = train_vn_bpe(&docs, 512, 1, &tok_path).expect("train BPE");
        assert_eq!(tok.token_to_id("<pad>"), Some(PAD_ID));
        assert_eq!(tok.token_to_id("<unk>"), Some(UNK_ID));
        assert_eq!(tok.token_to_id("<bos>"), Some(BOS_ID));
        assert_eq!(tok.token_to_id("<eos>"), Some(EOS_ID));

        let num_enc = tok.encode("2026", false).expect("encode digits");
        assert_eq!(num_enc.len(), 4, "digits must split individually");
        let rt_enc = tok.encode("Năm 2026 có 365 ngày", false).expect("encode sentence");
        assert_eq!(
            tok.decode(rt_enc.get_ids(), false).expect("decode sentence"),
            "Năm 2026 có 365 ngày"
        );

        let audit = audit_tokenizer(&tok, &docs).expect("audit tokenizer");
        assert!(audit.roundtrip_exact);
        assert!(audit.prose_bytes_per_token > 1.0);

        let _ = fs::remove_file(&tok_path);
    }
}
