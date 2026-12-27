"""医療QAチャット：medqa-ja を使い、登録した文書だけを根拠に答える Streamlit アプリ。

起動: streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="医療QAチャット", page_icon=":material/stethoscope:", layout="centered")

page = st.navigation([
    st.Page("pages/chat.py", title="チャット", icon=":material/chat:", default=True),
    st.Page("pages/evaluation.py", title="評価結果", icon=":material/bar_chart:"),
])
page.run()
