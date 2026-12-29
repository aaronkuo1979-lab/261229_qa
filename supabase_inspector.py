"""Read-only inspection of the qa_512 table through Supabase's Data API."""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from dotenv import dotenv_values
import requests


TABLE = "qa_512"
EXPECTED_DIMENSIONS = 512
KEY_NAMES = (
    "SUPABASE_SECRET_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_KEY",
    "SUPABASE_PUBLISHABLE_KEY",
    "SUPABASE_ANON_KEY",
)


@dataclass(frozen=True, repr=False)
class ConnectionSettings:
    url: str
    key: str


@dataclass
class Inspection:
    columns: list[dict] = field(default_factory=list)
    preview: list[dict] = field(default_factory=list)
    dimensions: list[int] = field(default_factory=list)
    total_rows: int | None = None
    schema_available: bool = False
    data_available: bool = False
    errors: list[str] = field(default_factory=list)


class InspectionError(Exception):
    """An error message safe to display without credentials or response bodies."""


def load_settings(env_path: Path) -> tuple[ConnectionSettings | None, str | None]:
    # Re-read the file on every page run, without changing the process environment.
    values = dotenv_values(env_path, encoding="utf-8-sig") if env_path.is_file() else {}

    def setting(name: str) -> str:
        return (os.environ.get(name) or values.get(name) or "").strip()

    url = setting("SUPABASE_URL").rstrip("/")
    key = next((setting(name) for name in KEY_NAMES if setting(name)), "")
    if not url or not key:
        return None, "請在 .env 設定 SUPABASE_URL 與 SUPABASE_SECRET_KEY，儲存後重新整理頁面。"
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return None, "SUPABASE_URL 請填 HTTPS Project URL，不包含 /rest/v1、查詢參數或登入資訊。"
    return ConnectionSettings(url, key), None


def _get_json(settings: ConnectionSettings, path: str, *, params=None, count=False):
    headers = {"apikey": settings.key, "Accept-Profile": "public"}
    # New sb_secret / sb_publishable keys use apikey, not a JWT Bearer token.
    if settings.key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {settings.key}"
    if count:
        headers["Prefer"] = "count=exact"
    headers["Accept"] = "application/openapi+json" if not path else "application/json"
    try:
        response = requests.get(
            f"{settings.url}/rest/v1/{path}",
            headers=headers,
            params=params,
            timeout=(5, 20),
            allow_redirects=False,
        )
    except requests.Timeout:
        raise InspectionError("連線逾時，請稍後重試並確認專案可正常使用。") from None
    except requests.RequestException:
        raise InspectionError("無法連線，請確認 Project URL、網路與專案狀態。") from None
    if not 200 <= response.status_code < 300:
        messages = {
            401: "金鑰無效或未通過驗證，請檢查 .env 的 API key。",
            403: "目前角色沒有存取權限，請檢查資料表授權與 RLS 政策。",
            404: "找不到 API 或資料表，請確認 public.qa_512 已建立且 Data API 已啟用。",
            429: "請求次數過多，請稍後重試。",
        }
        message = messages.get(response.status_code, "請確認 Data API 設定及資料表結構。")
        raise InspectionError(f"HTTP {response.status_code}：{message}")
    try:
        return response.json(), response.headers
    except ValueError:
        raise InspectionError("API 回傳格式不是有效 JSON，請確認 Project URL。") from None


def read_columns(document: dict) -> list[dict]:
    definitions = document.get("definitions") or document.get("components", {}).get("schemas", {})
    definition = definitions.get(TABLE, {})
    properties = definition.get("properties", {})
    required = set(definition.get("required", []))
    columns = []
    for name, details in properties.items():
        description = str(details.get("description", ""))
        columns.append(
            {
                "欄位": name,
                "API 型別": details.get("format") or details.get("type") or "未提供",
                "API 必填": "是" if name in required else "否",
                "主鍵": "是" if "<pk/>" in description else "未標示",
                "說明": description.replace("<pk/>", "").strip(),
            }
        )
    return columns


def vector_dimensions(value) -> int | None:
    try:
        vector = json.loads(value) if isinstance(value, str) else value
        if (
            isinstance(vector, list)
            and vector
            and all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in vector)
        ):
            return len(vector)
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def inspect_table(settings: ConnectionSettings) -> Inspection:
    result = Inspection()
    try:
        document, _ = _get_json(settings, "")
        if not isinstance(document, dict):
            raise InspectionError("結構資訊格式無法辨識。")
        result.columns = read_columns(document)
        result.schema_available = bool(result.columns)
        if not result.columns:
            raise InspectionError("API 結構中沒有 qa_512，請確認資料表名稱、API 暴露設定與角色權限。")
    except InspectionError as error:
        result.errors.append(f"資料表結構：{error}")

    # Fetch independently: some projects disable OpenAPI while permitting table reads.
    try:
        records, headers = _get_json(
            settings,
            TABLE,
            params={"select": "id,question,answer,embedding", "order": "id.asc", "limit": 5},
            count=True,
        )
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            raise InspectionError("資料回傳格式無法辨識。")
        match = re.search(r"/(\d+)$", headers.get("Content-Range", ""))
        result.total_rows = int(match.group(1)) if match else None
        for row in records:
            dimension = vector_dimensions(row.get("embedding"))
            if dimension is not None:
                result.dimensions.append(dimension)
            result.preview.append(
                {
                    "id": row.get("id"),
                    "question": row.get("question"),
                    "answer": row.get("answer"),
                    "樣本向量維度": dimension,
                }
            )
        result.data_available = True
    except InspectionError as error:
        result.errors.append(f"資料讀取：{error}")
    return result
