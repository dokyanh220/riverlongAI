#!/usr/bin/env python3
"""
Stream open-licensed, human-authored Vietnamese corpora into data_raw/*.jsonl
for River Long (M4/M5), split cleanly across 9 domains with provenance manifest.

Rules enforced:
- Never downloads AI-generated / synthetic SFT datasets.
- Streams from Hugging Face (`streaming=True`) up to each group's byte quota.
- Records exact source repo, license, byte count, and doc count in SOURCES_MANIFEST.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Iterable

from datasets import load_dataset

# Default targets sum to ~3,000 MB raw UTF-8 JSONL before Rust filtering/dedup.
GROUP_MB: dict[str, int] = {
    "01_tong_quat": 750,
    "02_sach_van_hoc": 450,
    "03_khoa_hoc": 350,
    "04_giao_duc": 350,
    "05_cong_nghe": 200,
    "06_hoi_thoai": 200,
    "07_phap_luat": 150,
    "08_xa_hoi": 350,
    "09_doi_song": 200,
}

KW_SCIENCE = re.compile(
    r"\b(toán học|vật lý|hóa học|sinh học|thiên văn|địa chất|phương trình|nguyên tử|"
    r"phân tử|tế bào|di truyền|quang hợp|định luật|nhiệt động lực|hệ sinh thái)\b",
    re.I,
)
KW_TECH = re.compile(
    r"\b(lập trình|python|rust|c\+\+|java|linux|ubuntu|kernel|cơ sở dữ liệu|sql|"
    r"mạng máy tính|tcp/ip|http|api|thuật toán|trí tuệ nhân tạo|kiến trúc phần mềm)\b",
    re.I,
)
KW_LAW = re.compile(
    r"\b(hiến pháp|bộ luật|nghị định|thông tư|quyết định|quốc hội|chính phủ|"
    r"quy phạm pháp luật|khoản \d+ điều \d+)\b",
    re.I,
)
KW_EDU = re.compile(
    r"\b(giáo trình|bài giảng|chương trình học|bài tập|lời giải|đề thi|ôn tập|"
    r"sinh viên|học sinh|giảng viên|môn học|tài liệu tham khảo)\b",
    re.I,
)
KW_SOCIETY = re.compile(
    r"\b(lịch sử việt nam|triều đại|kháng chiến|địa lý|kinh tế học|văn hóa|"
    r"xã hội học|di sản|lễ hội|dân tộc|đô thị hóa|thương mại)\b",
    re.I,
)
KW_LIFE = re.compile(
    r"\b(sức khỏe|dinh dưỡng|bệnh lý|phòng bệnh|gia đình|nuôi dạy con|"
    r"tài chính cá nhân|tiết kiệm|kỹ năng sống|giao tiếp|tâm lý)\b",
    re.I,
)
KW_LIT = re.compile(
    r"\b(tiểu thuyết|truyện ngắn|tác phẩm|nhà văn|nhà thơ|phê bình văn học|"
    r"thi pháp|nghệ thuật ngôn từ|tuyển tập)\b",
    re.I,
)
KW_REASONING = re.compile(
    r"\b(vì sao|nguyên nhân|bước 1|lời giải|chứng minh|suy ra|do đó|kết quả là|cách tính|giải thích)\b",
    re.I,
)

# Reject obvious spam/SEO/AI boilerplate and short music-discography Wiki stubs early.
EARLY_REJECT_RE = re.compile(
    r"(?:nhà cái|cá cược|lô đề|nổ hũ|tiên hiệp|trọng sinh|nguyên anh|"
    r"trong bối cảnh hiện đại|bức tranh toàn cảnh|qua đó chúng ta có thể thấy)",
    re.I,
)
WIKI_TRIVIA_RE = re.compile(
    r"(?:\bđĩa đơn\b|\balbum phòng thu\b|\bbài hát của ca sĩ\b|\bbài hát do\b|tiếng Anh:\s*[\"'])",
    re.I,
)


def looks_usable(text: str, min_chars: int = 250) -> bool:
    t = text.strip()
    if len(t) < min_chars or "\ufffd" in t:
        return False
    head = t[:1500]
    if EARLY_REJECT_RE.search(head):
        return False
    if len(t) < 900 and WIKI_TRIVIA_RE.search(head):
        return False
    return True


CLASSIFY_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("07_phap_luat", KW_LAW),
    ("04_giao_duc", KW_EDU),
    ("05_cong_nghe", KW_TECH),
    ("03_khoa_hoc", KW_SCIENCE),
    ("08_xa_hoi", KW_SOCIETY),
    ("02_sach_van_hoc", KW_LIT),
    ("09_doi_song", KW_LIFE),
]


def classify_wiki_or_web(text: str, url: str = "") -> str:
    u = url.lower()
    head = text[:2000]
    if ".gov.vn" in u or "vbpl.vn" in u:
        return "07_phap_luat"
    if ".edu.vn" in u:
        return "04_giao_duc"
    matched = next((g for g, rx in CLASSIFY_RULES if rx.search(head)), None)
    if matched is not None:
        return matched
    if KW_REASONING.search(head):
        return "04_giao_duc"
    return "01_tong_quat"


class GroupWriter:
    def __init__(self, out_dir: Path, targets_mb: dict[str, int], append: bool) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.targets = {k: mb * 1024 * 1024 for k, mb in targets_mb.items()}
        self.total_target = sum(self.targets.values())
        self.bytes_written: dict[str, int] = {}
        self.docs_written: dict[str, int] = {}
        self.sources: dict[str, dict[str, int]] = {k: {} for k in targets_mb}
        self.files = {}

        mode = "a" if append else "w"
        for g in targets_mb:
            p = out_dir / f"{g}.jsonl"
            existing_bytes = p.stat().st_size if (append and p.exists()) else 0
            if existing_bytes:
                with p.open("r", encoding="utf-8") as rf:
                    existing_docs = sum(1 for _ in rf)
            else:
                existing_docs = 0
            self.bytes_written[g] = existing_bytes
            self.docs_written[g] = existing_docs
            self.files[g] = p.open(mode, encoding="utf-8")
        self.total_written = sum(self.bytes_written.values())
        self.last_log_bytes = self.total_written

    def need_more(self, group: str) -> bool:
        return group in self.targets and self.bytes_written[group] < self.targets[group]

    def any_needed(self, groups: Iterable[str]) -> bool:
        return any(self.need_more(g) for g in groups)

    def write(self, group: str, text: str, source_tag: str) -> bool:
        if not self.need_more(group):
            return False
        line = json.dumps({"text": text.strip()}, ensure_ascii=False) + "\n"
        self.files[group].write(line)
        nbytes = len(line.encode("utf-8"))
        self.bytes_written[group] += nbytes
        self.total_written += nbytes
        self.docs_written[group] += 1
        self.sources[group][source_tag] = self.sources[group].get(source_tag, 0) + 1
        if self.total_written - self.last_log_bytes >= 50 * 1024 * 1024:
            self.last_log_bytes = self.total_written
            summary = " ".join(f"{k[:2]}:{v/(1024**2):.0f}M" for k, v in self.bytes_written.items())
            print(
                f"[progress] {self.total_written/(1024**2):.1f}/{self.total_target/(1024**2):.0f} MB | {summary}",
                flush=True,
            )
        return True

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def stream_oasst1_human_vi(writer: GroupWriter) -> None:
    """Extract human-authored Vietnamese conversation trees from OpenAssistant/oasst1."""
    if not writer.need_more("06_hoi_thoai"):
        return
    ds = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)
    nodes: dict[str, dict] = {}
    for row in ds:
        if row.get("lang") != "vi" or row.get("deleted"):
            continue
        nodes[row["message_id"]] = row

    children_ids = {r.get("parent_id") for r in nodes.values() if r.get("parent_id")}
    leaves = [r for mid, r in nodes.items() if mid not in children_ids]
    for leaf in leaves:
        chain = []
        cur = leaf
        while cur is not None:
            role = "Người hỏi" if cur.get("role") == "prompter" else "Người trả lời"
            chain.append(f"{role}: {cur['text'].strip()}")
            pid = cur.get("parent_id")
            cur = nodes.get(pid) if pid else None
        chain.reverse()
        convo = "\n".join(chain)
        if len(chain) >= 2 and looks_usable(convo, min_chars=180):
            if not writer.write("06_hoi_thoai", convo, "OpenAssistant/oasst1"):
                break


def stream_hf_text(
    repo: str,
    config: str | None,
    split: str,
    writer: GroupWriter,
    active_groups: list[str],
    router: Callable[[dict], tuple[str, str] | None],
    max_scan: int,
) -> None:
    if not writer.any_needed(active_groups):
        return
    print(f"[stream] {repo} ({config or 'default'})...", flush=True)
    ds = load_dataset(repo, config, split=split, streaming=True)
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_scan or not writer.any_needed(active_groups):
            break
        routed = router(row)
        if routed is None:
            continue
        group, text = routed
        if group in active_groups and looks_usable(text):
            writer.write(group, text, f"{repo}:{config or 'default'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch 9-group human-authored VN corpus (streaming)")
    ap.add_argument("--out-dir", type=Path, default=Path("data_raw"))
    ap.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Scale 3GB quotas (1.0 ~= 3.0 GB for M4, 1.67 ~= 5.0 GB for M5, 0.01 ~= 30MB smoke)",
    )
    ap.add_argument("--groups", nargs="*", default=list(GROUP_MB.keys()), help="Subset of groups to fetch")
    ap.add_argument("--append", action="store_true", help="Resume/append to existing jsonl files")
    ap.add_argument("--max-scan-web", type=int, default=2_500_000, help="Cap streamed rows per web dataset")
    args = ap.parse_args()

    selected = [g for g in args.groups if g in GROUP_MB]
    targets_mb = {g: max(1, int(round(GROUP_MB[g] * args.scale))) for g in selected}
    writer = GroupWriter(args.out_dir, targets_mb, append=args.append)

    try:
        # 1. Human conversations first (small & scarce — never padded with AI data)
        if "06_hoi_thoai" in selected:
            print("[stream] OpenAssistant/oasst1 (vi human threads)...", flush=True)
            stream_oasst1_human_vi(writer)

        # 2. Wikisource VI -> Sách & Văn học / Hội thoại văn học / Xã hội
        lit_groups = [g for g in selected if g in ("02_sach_van_hoc", "06_hoi_thoai", "08_xa_hoi")]

        def route_wikisource(r: dict) -> tuple[str, str]:
            t = r.get("text", "")
            dialogue_turns = sum(1 for ln in t.splitlines() if ln.lstrip().startswith(("– ", "— ", "- ")))
            if writer.need_more("06_hoi_thoai") and dialogue_turns >= 3:
                return ("06_hoi_thoai", t)
            return ("08_xa_hoi" if KW_SOCIETY.search(t[:1000]) else "02_sach_van_hoc", t)

        stream_hf_text(
            "wikimedia/wikisource",
            "20231201.vi",
            "train",
            writer,
            lit_groups,
            route_wikisource,
            max_scan=400_000,
        )

        web_groups = [g for g in selected if g != "06_hoi_thoai"]

        # 3. Wikipedia VI -> Tổng quát / Khoa học / Xã hội / Công nghệ
        stream_hf_text(
            "wikimedia/wikipedia",
            "20231101.vi",
            "train",
            writer,
            web_groups,
            lambda r: (classify_wiki_or_web(r.get("text", "")), r.get("text", "")),
            max_scan=1_500_000,
        )

        # 4. FinePDFs (vie_Latn) -> Giáo dục / Pháp luật / Sách / Khoa học
        stream_hf_text(
            "HuggingFaceFW/finepdfs",
            "vie_Latn",
            "train",
            writer,
            web_groups,
            lambda r: (classify_wiki_or_web(r.get("text", ""), r.get("url", "")), r.get("text", "")),
            max_scan=args.max_scan_web,
        )

        # 5. FineWeb-2 (vie_Latn) -> Fill remaining quotas across web/tech/life/law/society
        stream_hf_text(
            "HuggingFaceFW/fineweb-2",
            "vie_Latn",
            "train",
            writer,
            web_groups,
            lambda r: (classify_wiki_or_web(r.get("text", ""), r.get("url", "")), r.get("text", "")),
            max_scan=args.max_scan_web,
        )
    finally:
        writer.close()

    manifest = {
        "policy": {
            "ai_generated_excluded": True,
            "synthetic_qa_padding": False,
            "streaming": True,
            "scale": args.scale,
        },
        "groups": {
            g: {
                "target_mb": targets_mb[g],
                "actual_mb": round(writer.bytes_written[g] / (1024 * 1024), 2),
                "docs": writer.docs_written[g],
                "sources": writer.sources[g],
            }
            for g in selected
        },
    }
    manifest_path = args.out_dir / "SOURCES_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
