"""客服搜尋邏輯：讀取知識庫、產生 512 維向量、以餘弦相似度排序。"""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from supabase_inspector import ConnectionSettings, InspectionError, _get_json

MODEL_ID = "BAAI/bge-small-zh-v1.5"
DIMENSIONS = 512
MAX_QUESTION_LENGTH = 300
DEFAULT_THRESHOLD = 0.60


class SearchError(Exception):
    """可安全顯示的搜尋錯誤，不包含金鑰或伺服器原始回應。"""


@dataclass(frozen=True)
class KnowledgeBase:
    records: tuple[dict, ...]
    vectors: np.ndarray
    source: str
    notice: str = ""


def load_embedding_model(project_dir: Path):
    """優先沿用匯出 qa_512.csv 的模型快取，避免每次重新下載。"""
    from sentence_transformers import SentenceTransformer

    cache_dir = project_dir / ".venv" / "model_cache"
    model_cache = cache_dir / "models--BAAI--bge-small-zh-v1.5"
    snapshots = model_cache / "snapshots"
    local_model = None
    reference = model_cache / "refs" / "main"
    if reference.is_file():
        candidate = snapshots / reference.read_text(encoding="utf-8").strip()
        if (candidate / "model.safetensors").is_file():
            local_model = candidate
    if local_model is None and snapshots.is_dir():
        local_model = next((path for path in sorted(snapshots.iterdir()) if (path / "model.safetensors").is_file()), None)
    try:
        model = SentenceTransformer(
            str(local_model) if local_model else MODEL_ID,
            device="cpu", cache_folder=str(cache_dir), trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
    except Exception:
        raise SearchError("語意模型暫時無法載入，請確認模型快取或下載連線後再試。") from None
    get_dimension = getattr(model, "get_embedding_dimension", None)
    dimension = get_dimension() if get_dimension else model.get_sentence_embedding_dimension()
    if dimension != DIMENSIONS:
        raise SearchError("模型維度與知識庫不一致，請使用指定的 512 維中文模型。")
    return model


def encode_question(question: str, model) -> np.ndarray:
    """與既有資料使用相同模型及正規化方式，不額外改寫問題。"""
    question = question.strip()
    if not question:
        raise SearchError("請先輸入想查詢的問題。")
    if len(question) > MAX_QUESTION_LENGTH:
        raise SearchError(f"請將問題縮短至 {MAX_QUESTION_LENGTH} 字以內。")
    tokens = model.tokenizer(question, add_special_tokens=True, truncation=False)["input_ids"]
    if len(tokens) > model.max_seq_length:
        raise SearchError("問題超出模型可處理的長度，請改用較精簡的描述。")
    try:
        vector = np.asarray(model.encode([question], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)[0]
    except Exception:
        raise SearchError("問題向量化暫時失敗，請稍後再試。") from None
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
        raise SearchError("模型產生的向量格式不正確。")
    norm = np.linalg.norm(vector)
    if norm <= 0:
        raise SearchError("無法建立有效的問題向量，請換個方式描述問題。")
    return vector / norm


def _build_knowledge_base(rows: list[dict], source: str, notice: str = "") -> KnowledgeBase:
    """所有來源皆驗證維度與數值，再正規化供精確餘弦搜尋。"""
    if not rows:
        raise SearchError("知識庫目前沒有可讀取的問答資料。")
    records, vectors = [], []
    try:
        for row in rows:
            question, answer = row["question"], row["answer"]
            if not isinstance(question, str) or not isinstance(answer, str) or not question.strip() or not answer.strip():
                raise ValueError("Empty question or answer")
            raw = json.loads(row["embedding"]) if isinstance(row["embedding"], str) else row["embedding"]
            vector = np.asarray(raw, dtype=np.float32)
            if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
                raise ValueError("Invalid dimensions or values")
            norm = np.linalg.norm(vector)
            if norm <= 0:
                raise ValueError("Zero vector")
            records.append({"id": row["id"], "question": question, "answer": answer})
            vectors.append(vector / norm)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise SearchError("知識庫格式有誤；每筆必須包含問題、回答與有效的 512 維向量。") from None
    matrix = np.stack(vectors)
    matrix.setflags(write=False)
    return KnowledgeBase(tuple(records), matrix, source, notice)


def _read_cloud(settings: ConnectionSettings) -> list[dict]:
    """依實收筆數分頁，避免 Supabase 回傳上限造成資料遺漏。"""
    rows = []
    while True:
        if len(rows) >= 100_000:
            raise SearchError("資料量已超出展示版上限，請改用資料庫端向量搜尋。")
        try:
            page, headers = _get_json(settings, "qa_512", params={"select": "id,question,answer,embedding", "order": "id.asc", "limit": 200, "offset": len(rows)}, count=True)
        except InspectionError:
            raise SearchError("雲端知識庫無法讀取，請在資料表測試頁確認連線及讀取權限。") from None
        if not isinstance(page, list) or not all(isinstance(row, dict) for row in page):
            raise SearchError("雲端知識庫回傳格式不正確。")
        if not page:
            return rows
        rows.extend(page)
        total = re.search(r"/(\d+)$", headers.get("Content-Range", ""))
        if total and len(rows) >= int(total.group(1)):
            return rows


def _read_local(project_dir: Path) -> list[dict]:
    """讀取現有向量檔，不重新向量化知識庫或重建缺漏資料。"""
    source = project_dir / "qa_512.csv"
    try:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return [{"id": row["id"], "question": row["question"], "answer": row["answer"], "embedding": [float(row[f"embedding_{index:03}"]) for index in range(1, DIMENSIONS + 1)]} for row in rows]
    except (OSError, KeyError, ValueError):
        raise SearchError("本機展示資料無法讀取，請確認專案內有完整的 qa_512.csv。") from None


def load_knowledge_base(project_dir: Path, settings: ConnectionSettings | None, mode: str = "auto") -> KnowledgeBase:
    if mode not in {"auto", "supabase", "local"}:
        raise SearchError("QA_DATA_SOURCE 必須為 auto、supabase 或 local。")
    if mode != "local" and settings is not None:
        try:
            return _build_knowledge_base(_read_cloud(settings), "雲端知識庫")
        except SearchError:
            if mode == "supabase":
                raise
    if mode == "supabase":
        raise SearchError("尚未設定雲端連線，請在 .env 填入 Project URL 與後端金鑰。")
    notice = "目前使用本機展示知識庫；雲端資料尚未可用。" if mode == "auto" else "目前使用本機展示知識庫。"
    return _build_knowledge_base(_read_local(project_dir), "本機展示資料", notice)


def rank_answers(vector: np.ndarray, knowledge_base: KnowledgeBase, *, top_k: int = 3, threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """單位向量內積等於餘弦相似度；分數不代表回答正確率。"""
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 0:
        raise SearchError("搜尋向量必須是有效的 512 維向量。")
    if top_k < 1 or not -1 <= threshold <= 1:
        raise SearchError("搜尋參數不正確。")
    scores = np.clip(knowledge_base.vectors @ (vector / np.linalg.norm(vector)), -1.0, 1.0)
    indexes = np.argsort(-scores, kind="stable")[:top_k]
    return [dict(knowledge_base.records[index], score=float(scores[index])) for index in indexes if scores[index] >= threshold]
