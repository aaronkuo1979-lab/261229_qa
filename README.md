# AI 線上客服系統

以 Streamlit 建立的中文裝修客服 APP。使用者輸入問題後，系統使用與既有問答集相同的 `BAAI/bge-small-zh-v1.5` 模型產生 **512 維 float32 向量**，再以餘弦相似度搜尋參考回答。

## 安裝與啟動

建議 Windows／Python 3.13，於專案目錄執行：

```powershell
# 已建立 .venv 時不必重建。
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py --server.address 127.0.0.1
```

開啟 http://localhost:8501。若已有測試頁占用此埠，請加上 `--server.port 8502`，改開 http://localhost:8502。

首次查詢會載入模型，可能需要較長時間；後續查詢共用模型快取。既有 `.venv/model_cache` 會優先使用，快取不存在時才下載模型權重。

## 連線設定

參考 `.env.example`，在專案根目錄的 `.env` 填入並儲存：

```dotenv
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=sb_secret_your_key
QA_DATA_SOURCE=auto
```

後端金鑰僅由 Python 讀取，不會出現在介面或錯誤訊息中。`.env` 已由 `.gitignore` 排除。也支援先前測試頁的金鑰變數名稱，作業系統環境變數優先於 `.env`。

| QA_DATA_SOURCE | 行為 |
|---|---|
| `auto`（預設） | 優先讀取 Supabase；無設定、無可讀資料、連線或權限失敗時，使用既有 `qa_512.csv`，回答中清楚標示「本機展示資料」。 |
| `supabase` | 僅使用 Supabase；發生問題時顯示錯誤，不改用本機資料。 |
| `local` | 使用專案內的 `qa_512.csv` 展示。 |

如果後端 Secret key 讀取 Supabase 回傳 HTTP 403，請以 postgres 角色在 SQL Editor 執行 `supabase_import/03_backend_read_access.sql`，授予 `service_role` 對 `qa_512` 的 SELECT 權限。這不會關閉 RLS，也不會開放匿名存取。使用 Publishable／anon key 時，仍須有對應的授權與 RLS 讀取政策。

資料表應包含 `id bigint`、`question text`、`answer text`、`embedding vector(512)`。尚未匯入時，依序使用：

1. `supabase_import/00_create_table.sql` 建表。
2. Table Editor 匯入 `supabase_import/01_qa_512_data.csv`。
3. `supabase_import/02_verify.sql` 確認 300 筆、512 維。

## 查詢流程

1. 去除輸入前後空白，拒絕空問題及超過 300 字的內容。
2. 使用指定模型產生 512 維問題向量，並做 L2 正規化。
3. 分頁讀取 Supabase 的既有向量，或使用明確標示的本機展示資料。知識庫快取 5 分鐘，不同金鑰與模式分別區隔快取。
4. 在 Python 後端計算精確餘弦相似度，依分數排序，最多返回 3 筆分數大於或等於 0.60 的結果。
5. 以聊天氣泡顯示最接近的回答與原問題，另提供相關問答展開區；沒有足夠接近的內容時，請使用者補充問題，不自行編造答案。

此流程適合目前約 300 筆資料，**不需要額外建立 Supabase RPC 函式**。資料量大幅增加時，可改用 PostgreSQL 端的 pgvector 索引與 RPC 搜尋，減少載入整個知識庫的成本。0.60 是展示用初始門檻，實際上線應以領域測試問題調整；相似度不是正確率。

## 頁面功能

- 標題「AI 線上客服系統」、簡短介紹與裝修主題標籤。
- 聊天氣泡、提問指引與可點選範例。
- 「送出查詢」按鈕、輸入限制與搜尋中的狀態提示。
- 同一瀏覽 session 保留對話、清除對話按鈕。
- 回答的資料來源、對應問題、相似度與相關問答。
- 頁面下方「使用提醒」：此模型僅供教學展示。

## 檔案

| 檔案 | 用途 |
|---|---|
| `main.py` | Streamlit 主頁、聊天介面與 session 管理，包含中文註解。 |
| `qa_service.py` | 模型載入、資料來源、向量驗證及相似度搜尋，包含中文註解。 |
| `requirements.txt` | 主程式套件與版本。 |
| `.env.example` | 設定範本；不含真正金鑰。 |
| `qa_512.csv` | 既有 300 筆 QA 向量展示資料。 |
| `supabase_test_page.py` | 獨立的結構與連線診斷頁。 |

資料表診斷頁的使用方式：

```powershell
.\.venv\Scripts\python.exe -m streamlit run supabase_test_page.py --server.address 127.0.0.1 --server.port 8502
```

診斷頁的欄位型別來自 OpenAPI，不一定包含完整 PostgreSQL 限制條件；向量維度由前五筆樣本計算。

## 驗證

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

此模型僅供教學展示。費用、法規與施工資訊請向專業人員或主管機關確認。

參考：[Streamlit](https://docs.streamlit.io/)、[中文 BGE 模型](https://huggingface.co/BAAI/bge-small-zh-v1.5)、[Supabase 語意搜尋](https://supabase.com/docs/guides/ai/semantic-search)。
