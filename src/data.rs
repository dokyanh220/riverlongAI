use crate::tokenizer::{load_tokenizer, DynResult, EOS_ID};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

pub const SHARD_MAGIC: [u8; 4] = *b"RLDS";
pub const SHARD_VERSION: u32 = 1;
pub const SHARD_DTYPE_U16: u32 = 1;
pub const SHARD_HEADER_BYTES: usize = 64;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Split {
    Train,
    Val,
    Test,
}

/// Hash-first deterministic split assigned strictly from NFC content before deduplication.
pub fn stable_split(hash: &[u8; 32]) -> Split {
    let bucket = u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]) % 1000;
    match bucket {
        0..=4 => Split::Test,
        5..=9 => Split::Val,
        _ => Split::Train,
    }
}

static URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)https?://\S+|www\.\S+").expect("valid URL_RE"));

static BOILER_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(xem thêm|đăng ký ngay|liên hệ ngay|hotline|bình luận|chia sẻ bài viết|copyright|bản quyền thuộc|theo dõi chúng tôi|quảng cáo|mua ngay|giá bán|tư vấn miễn phí|điện thoại:\s*\d|zalo\s*:|facebook\.com|từ khóa:|tags?:|bài viết liên quan|tin liên quan|nguồn ảnh:|ảnh minh họa)",
    )
    .expect("valid BOILER_LINE_RE")
});

static CN_WEBNOVEL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:tiên hiệp|tu tiên|pháp lực|linh khí|linh lực|túi trữ vật|nguyên anh|kim đan|trúc cơ|luyện khí|tông môn|đồng môn|tổng tài|xuyên không|trọng sinh|vương phi|nương tử|phu quân|sư huynh|sư muội|bản tọa|tại hạ|kiếm khí|ma tông|thánh nữ|đan điền|cảnh giới|tu vi|huyền huyễn|truyện convert|ngôn tình|đam mỹ|cung đấu|bệ hạ)\b",
    )
    .expect("valid CN_WEBNOVEL_RE")
});

static GAMBLING_SPAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:nhà cái|cá cược|lô đề|nổ hũ|tài xỉu|xóc đĩa|bắn cá đổi thưởng|kèo nhà cái|soi cầu|kubet|fun88|w88|sbobet)\b",
    )
    .expect("valid GAMBLING_SPAM_RE")
});

static WIKI_MT_SCAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\(\s*\)\s+là một|''[a-z]+''\s+in the\s+").expect("valid WIKI_MT_SCAR_RE")
});

static AI_SLOP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:trong bối cảnh hiện đại|bức tranh toàn cảnh|qua đó chúng ta có thể thấy|đóng vai trò (?:quan trọng|then chốt) trong việc|một cách (?:đáng kể|sâu sắc|toàn diện))",
    )
    .expect("valid AI_SLOP_RE")
});

fn is_vi_diacritic(c: char) -> bool {
    matches!(
        c,
        'à' | 'á' | 'ạ' | 'ả' | 'ã' | 'â' | 'ầ' | 'ấ' | 'ậ' | 'ẩ' | 'ẫ' | 'ă' | 'ằ' | 'ắ' | 'ặ'
            | 'ẳ' | 'ẵ' | 'è' | 'é' | 'ẹ' | 'ẻ' | 'ẽ' | 'ê' | 'ề' | 'ế' | 'ệ' | 'ể' | 'ễ' | 'ì'
            | 'í' | 'ị' | 'ỉ' | 'ĩ' | 'ò' | 'ó' | 'ọ' | 'ỏ' | 'õ' | 'ô' | 'ồ' | 'ố' | 'ộ' | 'ổ'
            | 'ỗ' | 'ơ' | 'ờ' | 'ớ' | 'ợ' | 'ở' | 'ỡ' | 'ù' | 'ú' | 'ụ' | 'ủ' | 'ũ' | 'ư' | 'ừ'
            | 'ứ' | 'ự' | 'ử' | 'ữ' | 'ỳ' | 'ý' | 'ỵ' | 'ỷ' | 'ỹ' | 'đ'
            | 'À' | 'Á' | 'Ạ' | 'Ả' | 'Ã' | 'Â' | 'Ầ' | 'Ấ' | 'Ậ' | 'Ẩ' | 'Ẫ' | 'Ă' | 'Ằ' | 'Ắ'
            | 'Ặ' | 'Ẳ' | 'Ẵ' | 'È' | 'É' | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ê' | 'Ề' | 'Ế' | 'Ệ' | 'Ể' | 'Ễ'
            | 'Ì' | 'Í' | 'Ị' | 'Ỉ' | 'Ĩ' | 'Ò' | 'Ó' | 'Ọ' | 'Ỏ' | 'Õ' | 'Ô' | 'Ồ' | 'Ố' | 'Ộ'
            | 'Ổ' | 'Ỗ' | 'Ơ' | 'Ờ' | 'Ớ' | 'Ợ' | 'Ở' | 'Ỡ' | 'Ù' | 'Ú' | 'Ụ' | 'Ủ' | 'Ũ' | 'Ư'
            | 'Ừ' | 'Ứ' | 'Ự' | 'Ử' | 'Ữ' | 'Ỳ' | 'Ý' | 'Ỵ' | 'Ỷ' | 'Ỹ' | 'Đ'
    )
}

fn has_encoding_corruption(s: &str) -> bool {
    if s.contains('\u{FFFD}') {
        return true;
    }
    let mut non_space = 0usize;
    let mut mojibake = 0usize;
    for c in s.chars() {
        if !c.is_whitespace() {
            non_space += 1;
            if matches!(c, '¸' | 'µ' | '¶' | '¹' | '¨' | '©' | 'ª' | '«' | '¬' | '®') {
                mojibake += 1;
            }
        }
    }
    non_space > 0 && (mojibake as f64 / non_space as f64) > 0.02
}

pub fn repeated_trigram_fraction(text: &str, max_words: usize) -> f64 {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().take(max_words).collect();
    if words.len() < 6 {
        return 0.0;
    }
    let total = words.len() - 2;
    let mut seen = HashSet::with_capacity(total);
    let mut dup = 0usize;
    for w in words.windows(3) {
        if !seen.insert((w[0], w[1], w[2])) {
            dup += 1;
        }
    }
    dup as f64 / total as f64
}

pub fn normalize_nfc(raw: &str) -> String {
    let replaced = raw
        .replace("\r\n", "\n")
        .replace(['\r', '\u{2028}'], "\n")
        .replace(['\u{200B}', '\u{FEFF}'], "");
    replaced.nfc().collect()
}

fn strip_boilerplate(text: &str) -> String {
    let mut kept: Vec<String> = Vec::new();
    for raw_line in text.split('\n') {
        let line = raw_line.trim();
        if line.is_empty() {
            if kept.last().is_some_and(|last| !last.is_empty()) {
                kept.push(String::new());
            }
            continue;
        }
        if line.chars().count() < 220 && (BOILER_LINE_RE.is_match(line) || URL_RE.is_match(line)) {
            continue;
        }
        let cleaned = URL_RE.replace_all(line, "");
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() {
            kept.push(trimmed.to_string());
        }
    }
    while kept.last().is_some_and(|s| s.is_empty()) {
        kept.pop();
    }
    kept.join("\n")
}

#[derive(Debug)]
pub struct CleanResult {
    pub kept: bool,
    pub reason: &'static str,
    pub text: String,
    pub doc_hash: [u8; 32],
    pub split: Split,
}

pub fn clean_document(raw: &str, min_chars: usize) -> CleanResult {
    let norm = normalize_nfc(raw);
    let doc_hash: [u8; 32] = Sha256::digest(norm.as_bytes()).into();
    let split = stable_split(&doc_hash);

    let reject = |reason: &'static str| CleanResult {
        kept: false,
        reason,
        text: String::new(),
        doc_hash,
        split,
    };

    if has_encoding_corruption(&norm) {
        return reject("encoding_corrupt");
    }
    let head: String = norm.chars().take(400).collect();
    if WIKI_MT_SCAR_RE.is_match(&head) {
        return reject("mt_wiki_scar");
    }

    let cleaned = strip_boilerplate(&norm);
    if cleaned.chars().count() < min_chars {
        return reject("too_short");
    }

    let sample: String = cleaned.chars().take(1500).collect();
    let mut non_space = 0usize;
    let mut vi_chars = 0usize;
    for c in sample.chars() {
        if c != ' ' && c != '\n' && c != '\t' {
            non_space += 1;
            if is_vi_diacritic(c) {
                vi_chars += 1;
            }
        }
    }
    if non_space == 0 || (vi_chars as f64 / non_space as f64) < 0.12 {
        return reject("low_vietnamese");
    }
    if CN_WEBNOVEL_RE.is_match(&sample) {
        return reject("cn_webnovel");
    }
    if GAMBLING_SPAM_RE.is_match(&sample) {
        return reject("gambling_spam");
    }
    if AI_SLOP_RE.is_match(&sample) {
        return reject("ai_slop");
    }
    if repeated_trigram_fraction(&cleaned, 500) > 0.15 {
        return reject("high_repetition");
    }

    CleanResult {
        kept: true,
        reason: "kept",
        text: cleaned,
        doc_hash,
        split,
    }
}

#[allow(dead_code)]
#[derive(Debug, Eq, PartialEq)]
pub struct ShardHeader {
    pub version: u32,
    pub dtype: u32,
    pub vocab_size: u32,
    pub total_tokens: u64,
    pub tokenizer_sha256: [u8; 32],
}

pub struct ShardWriter {
    writer: BufWriter<File>,
    path: PathBuf,
    vocab_size: u32,
    total_tokens: u64,
    tokenizer_sha256: [u8; 32],
}

impl ShardWriter {
    pub fn create(
        path: &Path,
        vocab_size: u32,
        tokenizer_sha256: [u8; 32],
    ) -> DynResult<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&[0u8; SHARD_HEADER_BYTES])?;
        Ok(Self {
            writer,
            path: path.to_path_buf(),
            vocab_size,
            total_tokens: 0,
            tokenizer_sha256,
        })
    }

    pub fn write_tokens(&mut self, tokens: &[u16]) -> DynResult<()> {
        for &tok in tokens {
            self.writer.write_all(&tok.to_le_bytes())?;
        }
        self.total_tokens += tokens.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> DynResult<(u64, String)> {
        self.writer.flush()?;
        let mut file = self.writer.into_inner()?;
        file.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; SHARD_HEADER_BYTES];
        hdr[0..4].copy_from_slice(&SHARD_MAGIC);
        hdr[4..8].copy_from_slice(&SHARD_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&SHARD_DTYPE_U16.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.vocab_size.to_le_bytes());
        hdr[16..24].copy_from_slice(&self.total_tokens.to_le_bytes());
        hdr[24..56].copy_from_slice(&self.tokenizer_sha256);
        file.write_all(&hdr)?;
        file.flush()?;
        drop(file);

        let sha = sha256_file(&self.path)?;
        Ok((self.total_tokens, sha))
    }
}

#[allow(dead_code)]
pub fn read_shard_header(path: &Path) -> DynResult<ShardHeader> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < SHARD_HEADER_BYTES as u64 {
        return Err(format!("shard {} too short: {file_len} bytes", path.display()).into());
    }
    let mut hdr = [0u8; SHARD_HEADER_BYTES];
    file.read_exact(&mut hdr)?;
    if hdr[0..4] != SHARD_MAGIC {
        return Err(format!("invalid shard magic in {}", path.display()).into());
    }
    let version = u32::from_le_bytes(hdr[4..8].try_into()?);
    let dtype = u32::from_le_bytes(hdr[8..12].try_into()?);
    let vocab_size = u32::from_le_bytes(hdr[12..16].try_into()?);
    let total_tokens = u64::from_le_bytes(hdr[16..24].try_into()?);
    let tokenizer_sha256: [u8; 32] = hdr[24..56].try_into()?;

    let expected_len = SHARD_HEADER_BYTES as u64 + total_tokens * 2;
    if file_len != expected_len {
        return Err(format!(
            "shard length mismatch: actual {file_len} != expected {expected_len}"
        )
        .into());
    }
    Ok(ShardHeader {
        version,
        dtype,
        vocab_size,
        total_tokens,
        tokenizer_sha256,
    })
}

pub fn sha256_file(path: &Path) -> DynResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn sha256_bytes_raw(path: &Path) -> DynResult<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[derive(Deserialize)]
struct JsonlDoc {
    text: String,
}

/// Read raw documents from `.jsonl` (`{"text": "..."}`) or `.txt`/`.md` (split on blank lines).
pub fn read_raw_docs(paths: &[PathBuf]) -> DynResult<Vec<String>> {
    let mut docs = Vec::new();
    for path in paths {
        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
        if is_jsonl {
            let reader = BufReader::new(File::open(path)?);
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let parsed: JsonlDoc = serde_json::from_str(trimmed)?;
                docs.push(parsed.text);
            }
        } else {
            let text = fs::read_to_string(path)?;
            let normalized = text.replace("\r\n", "\n");
            if normalized.contains("\n\n") {
                for chunk in normalized.split("\n\n") {
                    let t = chunk.trim();
                    if !t.is_empty() {
                        docs.push(t.to_string());
                    }
                }
            } else if !normalized.trim().is_empty() {
                docs.push(normalized);
            }
        }
    }
    Ok(docs)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DataLedger {
    pub schema_version: u32,
    pub vocab_size: usize,
    pub tokenizer_sha256: String,
    pub raw_docs: usize,
    pub kept_unique_docs: usize,
    pub duplicate_docs_dropped: usize,
    pub drop_reasons: BTreeMap<String, usize>,
    pub train_docs: usize,
    pub val_docs: usize,
    pub test_docs: usize,
    pub train_tokens: u64,
    pub val_tokens: u64,
    pub test_tokens: u64,
    pub train_eval_overlap: usize,
    pub train_sha256: String,
    pub val_sha256: String,
    pub test_sha256: String,
}

/// Clean, deduplicate (with hash-first split), tokenize, and pack into `train/val/test.bin`.
pub fn pack_corpus(
    inputs: &[PathBuf],
    tokenizer_path: &Path,
    out_dir: &Path,
    min_chars: usize,
) -> DynResult<DataLedger> {
    let tok = load_tokenizer(tokenizer_path)?;
    let vocab_size = tok.get_vocab_size(true);
    if vocab_size > u16::MAX as usize + 1 {
        return Err(format!("vocab_size {vocab_size} exceeds u16 shard range").into());
    }
    let tok_sha_raw = sha256_bytes_raw(tokenizer_path)?;
    let tok_sha_hex = hex_encode(&tok_sha_raw);

    let raw_docs = read_raw_docs(inputs)?;
    let raw_count = raw_docs.len();
    let cleaned: Vec<CleanResult> = raw_docs
        .par_iter()
        .map(|doc| clean_document(doc, min_chars))
        .collect();

    let mut drop_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_all = HashSet::new();
    let mut duplicate_docs_dropped = 0usize;

    let mut train_hashes = HashSet::new();
    let mut val_hashes = HashSet::new();
    let mut test_hashes = HashSet::new();

    let mut train_docs_text = Vec::new();
    let mut val_docs_text = Vec::new();
    let mut test_docs_text = Vec::new();

    for res in cleaned {
        if !res.kept {
            *drop_reasons.entry(res.reason.to_string()).or_insert(0) += 1;
            continue;
        }
        if !seen_all.insert(res.doc_hash) {
            duplicate_docs_dropped += 1;
            continue;
        }
        match res.split {
            Split::Train => {
                train_hashes.insert(res.doc_hash);
                train_docs_text.push(res.text);
            }
            Split::Val => {
                val_hashes.insert(res.doc_hash);
                val_docs_text.push(res.text);
            }
            Split::Test => {
                test_hashes.insert(res.doc_hash);
                test_docs_text.push(res.text);
            }
        }
    }

    let train_eval_overlap = train_hashes.intersection(&val_hashes).count()
        + train_hashes.intersection(&test_hashes).count();
    assert_eq!(train_eval_overlap, 0, "train/eval data leakage detected");

    let encode_docs = |docs: &[String]| -> Result<Vec<Vec<u16>>, String> {
        docs.par_iter()
            .map(|text| {
                let enc = tok
                    .encode(text.as_str(), false)
                    .map_err(|e| format!("tokenize error: {e}"))?;
                let mut ids: Vec<u16> = Vec::with_capacity(enc.len() + 1);
                for &id in enc.get_ids() {
                    let id_u16 = u16::try_from(id)
                        .map_err(|_| format!("token id {id} overflows u16"))?;
                    ids.push(id_u16);
                }
                ids.push(EOS_ID as u16);
                Ok(ids)
            })
            .collect()
    };

    let train_encoded = encode_docs(&train_docs_text)?;
    let val_encoded = encode_docs(&val_docs_text)?;
    let test_encoded = encode_docs(&test_docs_text)?;

    fs::create_dir_all(out_dir)?;
    let write_split = |filename: &str, batches: &[Vec<u16>]| -> DynResult<(u64, String)> {
        let mut writer = ShardWriter::create(&out_dir.join(filename), vocab_size as u32, tok_sha_raw)?;
        for doc_ids in batches {
            writer.write_tokens(doc_ids)?;
        }
        writer.finish()
    };

    let (train_tokens, train_sha256) = write_split("train.bin", &train_encoded)?;
    let (val_tokens, val_sha256) = write_split("val.bin", &val_encoded)?;
    let (test_tokens, test_sha256) = write_split("test.bin", &test_encoded)?;

    let ledger = DataLedger {
        schema_version: 1,
        vocab_size,
        tokenizer_sha256: tok_sha_hex,
        raw_docs: raw_count,
        kept_unique_docs: train_docs_text.len() + val_docs_text.len() + test_docs_text.len(),
        duplicate_docs_dropped,
        drop_reasons,
        train_docs: train_docs_text.len(),
        val_docs: val_docs_text.len(),
        test_docs: test_docs_text.len(),
        train_tokens,
        val_tokens,
        test_tokens,
        train_eval_overlap,
        train_sha256,
        val_sha256,
        test_sha256,
    };

    let ledger_json = serde_json::to_string_pretty(&ledger)?;
    fs::write(out_dir.join("DATA_LEDGER.json"), format!("{ledger_json}\n"))?;
    Ok(ledger)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::train_vn_bpe;

    fn clean_prose(tag: &str) -> String {
        format!(
            "Bài viết phân tích chi tiết về kiến trúc mạng nơ-ron và phương pháp xử lý ngôn ngữ tiếng Việt tự nhiên số {tag}. \
             Mỗi âm tiết tiếng Việt đều mang thanh điệu rõ ràng, giúp câu văn giữ được sắc thái biểu cảm chính xác và mạch lạc hơn."
        )
    }

    fn find_doc_for_split(target: Split) -> String {
        for i in 0..50_000 {
            let candidate = clean_prose(&format!("mẫu kiểm thử thứ {i}"));
            let res = clean_document(&candidate, 100);
            if res.kept && res.split == target {
                return candidate;
            }
        }
        panic!("could not find deterministic doc for {target:?}");
    }

    #[test]
    fn test_nfc_and_vietnamese_filters() {
        let nfd_clean = format!(
            "Ng\u{006F}\u{0302}n ng\u{01B0}\u{0303} ti\u{0065}\u{0302}\u{0301}ng Vi\u{0065}\u{0323}\u{0302}t c\u{00F3} s\u{00E1}u thanh \u{0111}i\u{00EA}\u{0323}u r\u{00F5} r\u{00E0}ng. {}",
            clean_prose("chuẩn hóa NFC")
        );
        let res_ok = clean_document(&nfd_clean, 100);
        assert!(res_ok.kept, "expected clean NFD prose kept, got {}", res_ok.reason);
        assert_eq!(res_ok.text, res_ok.text.nfc().collect::<String>());

        let en = "This is a clean English paragraph that has enough characters to pass the minimum length threshold easily. ".repeat(3);
        assert_eq!(clean_document(&en, 100).reason, "low_vietnamese");

        let cn = "Nhân vật chính tu tiên luyện khí suốt trăm năm ở tông môn để đột phá cảnh giới nguyên anh và kim đan. ".repeat(3);
        assert_eq!(clean_document(&cn, 100).reason, "cn_webnovel");

        let spam = "Tham gia ngay nhà cái uy tín hàng đầu châu Á với nhiều trò chơi tài xỉu và lô đề hấp dẫn nhất hiện nay. ".repeat(3);
        assert_eq!(clean_document(&spam, 100).reason, "gambling_spam");

        let corrupt = format!("Văn bản bị lỗi ký tự thay thế \u{FFFD} {}", clean_prose("x"));
        assert_eq!(clean_document(&corrupt, 100).reason, "encoding_corrupt");

        let rep = "Hôm nay trời rất đẹp và nắng vàng rực rỡ. ".repeat(10);
        assert_eq!(clean_document(&rep, 100).reason, "high_repetition");

        let slop = "Bức tranh toàn cảnh cho thấy yếu tố này đóng vai trò then chốt trong việc phát triển kỹ năng. ".repeat(3);
        assert_eq!(clean_document(&slop, 100).reason, "ai_slop");
    }

    #[test]
    fn test_zero_train_eval_leakage_and_binary_shard_roundtrip() {
        let train_a = find_doc_for_split(Split::Train);
        let train_b = clean_prose("tài liệu train bổ sung độc lập");
        let val_doc = find_doc_for_split(Split::Val);
        let test_doc = find_doc_for_split(Split::Test);

        let base = std::env::temp_dir().join(format!("riverlong_data_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let in1 = base.join("part1.jsonl");
        let in2 = base.join("part2.jsonl");
        let to_jsonl = |docs: &[&str]| -> String {
            docs.iter()
                .map(|d| serde_json::json!({ "text": d }).to_string())
                .collect::<Vec<_>>()
                .join("\n")
        };
        // Include exact duplicates of val_doc and train_a across two files
        fs::write(&in1, to_jsonl(&[&train_a, &train_b, &val_doc])).unwrap();
        fs::write(&in2, to_jsonl(&[&train_a, &val_doc, &test_doc])).unwrap();

        let tok_path = base.join("tokenizer.json");
        let out_dir = base.join("out");
        let tok = train_vn_bpe(&[train_a.clone(), train_b.clone()], 512, 1, &tok_path).unwrap();

        let ledger = pack_corpus(&[in1, in2], &tok_path, &out_dir, 100).unwrap();
        assert_eq!(ledger.train_eval_overlap, 0);
        assert_eq!(ledger.duplicate_docs_dropped, 2);
        assert!(ledger.train_docs >= 1 && ledger.val_docs >= 1 && ledger.test_docs >= 1);
        assert!(ledger.train_tokens > 0 && ledger.val_tokens > 0 && ledger.test_tokens > 0);

        let hdr = read_shard_header(&out_dir.join("train.bin")).unwrap();
        assert_eq!(hdr.total_tokens, ledger.train_tokens);
        assert_eq!(hex_encode(&hdr.tokenizer_sha256), ledger.tokenizer_sha256);

        // Verify val.bin decodes back cleanly to val_doc
        let val_bytes = fs::read(out_dir.join("val.bin")).unwrap();
        let val_ids: Vec<u32> = val_bytes[SHARD_HEADER_BYTES..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
            .take_while(|&id| id != EOS_ID)
            .collect();
        let decoded = tok.decode(&val_ids, false).unwrap();
        assert_eq!(decoded, clean_document(&val_doc, 100).text);

        let _ = fs::remove_dir_all(&base);
    }
}
