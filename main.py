"""AI 線上客服系統：聊天介面與 512 維中文語意搜尋。"""

from html import escape
import os
from pathlib import Path
import time

from dotenv import dotenv_values
import streamlit as st

from qa_service import SearchError, encode_question, load_embedding_model, load_knowledge_base, rank_answers
from supabase_inspector import load_settings

PROJECT_DIR = Path(__file__).resolve().parent
SUGGESTIONS = ["裝修需要申請許可證嗎？", "翻新一間浴室大約需要多久？", "超耐磨木地板和 SPC 地板有什麼差別？"]
GREETING = "你好，我是你的裝修問答小幫手。\n\n從裝修申請、預算費用到材料選擇，都可以用自己的方式提問，我會幫你找出知識庫中最接近的回答。"

# 靜態樣式：深綠與暖白配色、對話氣泡及響應式版面。
# 使用者輸入與知識庫文字不插入 unsafe HTML。
STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700;800&display=swap');
:root { --ink:#183c3b; --green:#24685a; --muted:#6b7d78; }
.stApp { background:#f5f7f3; color:#213a35; font-family:'Noto Sans TC',sans-serif; }
[data-testid="stHeader"] { display:none; }
.block-container { max-width:1220px; padding-top:2.3rem; padding-bottom:1.5rem; }
.eyebrow { color:#56746b; font-size:12px; font-weight:700; letter-spacing:2.5px; margin-bottom:14px; }
.brand-row { display:flex; align-items:center; justify-content:space-between; gap:20px; margin-bottom:28px; }
.brand { display:flex; align-items:center; gap:11px; color:#224f43; font-weight:800; }
.brand-mark { display:grid; place-items:center; background:#245b4e; color:white; border-radius:13px; width:42px; height:42px; font-size:17px; }
.brand-status { border:1px solid #d6e2d9; background:#edf3ed; padding:7px 13px; border-radius:999px; font-size:12px; color:#446c58; }
.hero-title { font-size:clamp(30px,4vw,46px); line-height:1.35; letter-spacing:-1.3px; font-weight:800; margin:0 0 14px; color:#173e36; }
.hero-description { color:#6d7d75; font-size:15px; line-height:1.9; max-width:680px; margin:0 0 22px; }
.topic-row { display:flex; flex-wrap:wrap; gap:9px; margin-bottom:30px; }
.topic { border:1px solid #dce5db; background:#fff; border-radius:9px; padding:6px 11px; font-size:12px; color:#5b7165; }
.section-title { font-size:18px; font-weight:700; color:#244a3e; margin-bottom:3px; }
.section-note { font-size:12px; color:#7b8b81; margin-bottom:12px; }
[data-testid="stChatMessage"] { background:white; border:1px solid #e4ebe3; border-radius:16px; padding:18px; margin-bottom:14px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:#e7f0e9; border-color:#d5e4d9; margin-left:38px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { margin-right:20px; }
[data-testid="stChatMessage"] p { line-height:1.85; font-size:14px; }
[data-testid="stChatMessageAvatarAssistant"] { background:#245b4e; color:white; }
[data-testid="stChatMessageAvatarUser"] { background:#789c80; color:white; }
[data-testid="stForm"] { background:#fff; border:1px solid #dce6dc; border-radius:17px; padding:18px; margin-top:13px; box-shadow:0 5px 20px #244a3e05; }
[data-testid="stTextArea"] textarea { background:#f7f9f5; border-radius:11px; font-size:14px; }
div.stButton > button, [data-testid="stFormSubmitButton"] button { border-radius:10px; min-height:42px; }
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] { background:#245b4e!important; border-color:#245b4e!important; color:white!important; }
.answer-meta { display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 14px; }
.answer-tag { font-size:11px; padding:4px 9px; border-radius:6px; background:#edf3ec; color:#53715e; }
.side-card { background:#eaf0e5; border:1px solid #dce5d6; border-radius:18px; padding:23px; margin-bottom:20px; }
.side-card .number { font-size:11px; letter-spacing:2px; color:#7c8b6d; }
.side-card h3 { font-size:21px; color:#31543c; margin:14px 0 12px; line-height:1.6; }
.side-card p { font-size:13px; color:#728169; line-height:1.9; margin:0; }
.tip-line { border-top:1px solid #d8e2d0; margin-top:20px; padding-top:14px; font-size:12px; color:#65785d; }
.usage-note { border-top:1px solid #dce5da; padding-top:20px; margin-top:30px; color:#7c887c; font-size:12px; line-height:1.9; }
.usage-note strong { color:#4e6755; font-weight:600; }
.footer-label { color:#93a08f; font-size:11px; text-align:right; margin-top:8px; letter-spacing:.5px; }
@media(max-width:700px) { .block-container { padding-top:1.5rem; } .brand-status { display:none; } [data-testid="stChatMessage"] { margin-left:0!important; margin-right:0!important; } .st-key-chat_history { height:330px!important; } }
</style>
"""


@st.cache_resource(show_spinner=False)
def get_model():
    """模型跨查詢重用；對話紀錄保存在各自的使用者 session。"""
    return load_embedding_model(PROJECT_DIR)


@st.cache_data(ttl=300, show_spinner=False, max_entries=8)
def get_knowledge_base(url: str, key: str, mode: str):
    """知識庫快取五分鐘，金鑰納入快取區隔且不回傳前端。"""
    from supabase_inspector import ConnectionSettings

    settings = ConnectionSettings(url, key) if url and key else None
    return load_knowledge_base(PROJECT_DIR, settings, mode)


def answer_question(question: str) -> dict:
    """先產生問題的 512 維向量，再讀取知識庫並進行搜尋。"""
    started = time.perf_counter()
    vector = encode_question(question, get_model())
    settings, _ = load_settings(PROJECT_DIR / ".env")
    values = dotenv_values(PROJECT_DIR / ".env", encoding="utf-8-sig")
    mode = (os.environ.get("QA_DATA_SOURCE") or values.get("QA_DATA_SOURCE") or "auto").strip().lower()
    knowledge_base = get_knowledge_base(settings.url if settings else "", settings.key if settings else "", mode)
    return {
        "role": "assistant", "matches": rank_answers(vector, knowledge_base),
        "source": knowledge_base.source, "notice": knowledge_base.notice,
        "elapsed": round(time.perf_counter() - started, 2),
    }


def choose_example(question: str):
    st.session_state["question_input"] = question


def clear_conversation():
    st.session_state["messages"] = [{"role": "assistant", "text": GREETING}]
    st.session_state["question_input"] = ""


def render_message(message: dict):
    """聊天內容交給 Streamlit 呈現，不將輸入拼入 unsafe HTML。"""
    with st.chat_message(message["role"]):
        if "text" in message:
            st.write(message["text"])
            return
        source = escape(message["source"])
        st.markdown(f'<div class="answer-meta"><span class="answer-tag">{source}</span><span class="answer-tag">知識庫參考回答</span></div>', unsafe_allow_html=True)
        if message["notice"]:
            st.caption(message["notice"])
        matches = message["matches"]
        if not matches:
            st.write("目前沒有找到足夠接近的回答。你可以補充施工項目、空間類型或遇到的情況，再試一次。")
            return
        primary = matches[0]
        st.write(primary["answer"])
        st.caption(f"對應問題：{primary['question']}")
        st.caption(f"語意相似度 {primary['score']:.3f} · 搜尋耗時 {message['elapsed']:.2f} 秒")
        if len(matches) > 1:
            with st.expander(f"也許你也想了解 · {len(matches) - 1} 則相關問答"):
                for match in matches[1:]:
                    st.write(f"**{match['question']}**")
                    st.write(match["answer"])
                    st.caption(f"語意相似度 {match['score']:.3f}")


def main():
    st.set_page_config(page_title="AI 線上客服系統", page_icon="💬", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown('<div class="brand-row"><div class="brand"><span class="brand-mark">AI</span> 好好裝修・問答服務</div><span class="brand-status">● 中文語意問答</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">A LITTLE HELP FOR YOUR NEXT STEP</div><h1 class="hero-title">AI 線上客服系統</h1><p class="hero-description">把裝修的疑問，變成下一步的方向。<br>輸入你想了解的問題，我們會依照語意，從問答知識庫找出適合的參考回答。</p><div class="topic-row"><span class="topic">裝修申請</span><span class="topic">預算費用</span><span class="topic">施工流程</span><span class="topic">材料選擇</span></div>', unsafe_allow_html=True)
    if "messages" not in st.session_state:
        clear_conversation()
    chat_column, guide_column = st.columns([3.1, 1.15], gap="large")
    # 範例按鈕 callback 於下一次畫面執行前填入輸入框。
    with guide_column:
        st.markdown('<div class="side-card"><span class="number">YOUR RENOVATION COMPANION</span><h3>裝修路上，<br>多一點清楚。</h3><p>不用猜關鍵字，也不用使用專業術語。用日常的說法，描述你在意的事情就好。</p><div class="tip-line">一次聚焦一個問題，回答會更貼近需求。</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">你可以這樣問</div><div class="section-note">點選範例，填入後送出查詢</div>', unsafe_allow_html=True)
        for index, question in enumerate(SUGGESTIONS):
            st.button(question, key=f"example_{index}", on_click=choose_example, args=(question,), width="stretch")
        st.divider()
        st.button("清除對話", on_click=clear_conversation, width="stretch")
        st.caption("對話僅保留在本次瀏覽工作階段。")
    with chat_column:
        st.markdown('<div class="section-title">與裝修小幫手聊聊</div><div class="section-note">把問題說給我們聽，從既有知識中找到線索。</div>', unsafe_allow_html=True)
        with st.container(height=465, border=False, key="chat_history"):
            for message in st.session_state["messages"]:
                render_message(message)
        with st.form("question_form", clear_on_submit=True):
            question = st.text_area("輸入你的問題", key="question_input", placeholder="例如：翻新一間浴室，大概需要多久？", max_chars=300, height=90)
            hint_column, send_column = st.columns([2.5, 1])
            with hint_column:
                st.caption("請描述一個明確問題，最多 300 字。")
            with send_column:
                submitted = st.form_submit_button("送出查詢", type="primary", width="stretch")
        if submitted:
            if not question.strip():
                st.warning("請先輸入想查詢的問題。")
            else:
                st.session_state["messages"].append({"role": "user", "text": question.strip()})
                try:
                    with st.spinner("正在理解問題並搜尋適合的回答…"):
                        reply = answer_question(question)
                except SearchError as error:
                    reply = {"role": "assistant", "text": str(error)}
                except Exception:
                    # 不將可能含連線資訊的原始例外送到頁面。
                    reply = {"role": "assistant", "text": "服務暫時無法完成查詢，請稍後重試。"}
                st.session_state["messages"].append(reply)
                # 限制每個 session 的歷史長度，避免持續占用記憶體。
                st.session_state["messages"] = st.session_state["messages"][-41:]
                st.rerun()
    st.markdown('<div class="usage-note"><strong>使用提醒</strong><br>此模型僅供教學展示，回答取自既有問答集。費用、工期與法規資訊可能因個案而異，請向專業人員或主管機關確認。語意相似度代表問題的接近程度，不代表回答正確率。</div><div class="footer-label">AI SUPPORT · THOUGHTFUL ANSWERS, ONE QUESTION AT A TIME</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
