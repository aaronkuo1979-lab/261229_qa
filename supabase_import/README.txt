Supabase 匯入操作

1. 在 SQL Editor 開啟新的查詢，清除原本約 2 MB 的 SQL。
   只貼上 00_create_table.sql 的全部內容並執行。
2. 開啟 Table Editor，選擇 public.qa_512。
   選擇 Insert → Import Data from CSV，上傳 01_qa_512_data.csv。
   確認欄位為 id、question、answer、embedding，然後匯入。
3. 在 SQL Editor 執行 02_verify.sql。
   預期 imported_rows = 300，min_dimensions = max_dimensions = 512。

01_qa_512_data.csv 已將原本 512 個數值欄位合併為單一 embedding 欄位。
請使用這份四欄 CSV 匯入，不要使用原本的 qa_512.csv。
CSV 匯入不具備先前 SQL 的 ON CONFLICT 更新行為。
如果資料表已存在相同 ID，請先檢查已匯入內容，避免重複匯入。
SQL 檔已啟用 RLS，尚未建立前端存取政策。
本次只產生本機檔案，尚未連線 Supabase 執行。

官方說明：https://supabase.com/docs/guides/database/import-data
