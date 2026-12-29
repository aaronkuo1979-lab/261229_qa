"""Launch with: python -m streamlit run supabase_test_page.py"""

from pathlib import Path

import streamlit as st

from supabase_inspector import EXPECTED_DIMENSIONS, inspect_table, load_settings


PROJECT_DIR = Path(__file__).resolve().parent


def show_reference():
    st.subheader("預期結構參考")
    st.caption("以下來自本機建表設定，尚未代表 Supabase 上的實際結構。")
    st.dataframe(
        [
            {"欄位": "id", "預期型別": "bigint", "條件": "PRIMARY KEY"},
            {"欄位": "question", "預期型別": "text", "條件": "NOT NULL"},
            {"欄位": "answer", "預期型別": "text", "條件": "NOT NULL"},
            {"欄位": "embedding", "預期型別": "vector(512)", "條件": "NOT NULL"},
        ],
        hide_index=True,
        width="stretch",
    )


def main():
    st.set_page_config(page_title="qa_512 資料表檢查", page_icon="🔎", layout="wide")
    st.title("qa_512 資料表檢查")
    st.caption("Supabase · public.qa_512 · 連線、欄位結構與資料預覽")
    settings, error = load_settings(PROJECT_DIR / ".env")
    if settings is None:
        st.info(error)
        with st.expander("連線設定範例", expanded=True):
            st.code(
                "SUPABASE_URL=https://your-project.supabase.co\n"
                "SUPABASE_SECRET_KEY=sb_secret_your_key",
                language="dotenv",
            )
            st.caption("將設定填入專案的 .env 並儲存；金鑰只供後端使用。")
        st.button("檢查連線與資料表", disabled=True, type="primary")
        show_reference()
        return

    st.caption(f"連線目標：{settings.url}")
    if not st.button("檢查連線與資料表", type="primary"):
        st.info("按下按鈕，讀取 Supabase 上的資料表結構及前 5 筆資料。")
        return

    with st.spinner("正在讀取資料表…"):
        result = inspect_table(settings)

    for message in result.errors:
        st.error(message)
    if result.schema_available and result.data_available:
        st.success("連線成功，已讀取資料表結構與資料。")

    dimensions = sorted(set(result.dimensions))
    columns_metric, rows_metric, dimensions_metric = st.columns(3)
    columns_metric.metric("API 欄位數", len(result.columns) if result.schema_available else "未知")
    rows_metric.metric("目前角色可見筆數", result.total_rows if result.total_rows is not None else "未知")
    dimensions_metric.metric("樣本向量維度", "、".join(map(str, dimensions)) if dimensions else "未知")

    if result.schema_available:
        st.subheader("實際 API 結構")
        st.dataframe(result.columns, hide_index=True, width="stretch")
        st.caption(
            "資料來源為 Supabase OpenAPI。API 必填表示新增資料時的要求；"
            "未標示主鍵不代表沒有主鍵。API 可能只回傳 vector，未提供宣告長度。"
        )
    if result.data_available:
        st.subheader("資料預覽")
        if result.preview:
            st.dataframe(result.preview, hide_index=True, width="stretch")
            if len(result.dimensions) != len(result.preview):
                st.warning("部分樣本的 embedding 為空或格式無法辨識，無法確認其維度。")
            if dimensions and dimensions != [EXPECTED_DIMENSIONS]:
                st.warning(f"樣本向量維度與預期的 {EXPECTED_DIMENSIONS} 維不同，請確認匯入資料。")
            st.caption("只檢查前 5 筆的向量維度；不載入整張表，也不修改資料。")
        else:
            st.warning("目前角色讀不到資料；可能尚未匯入，或受到 RLS 政策限制。")


if __name__ == "__main__":
    main()
