import streamlit as st

from medqa.model import NOT_FOUND, MedQA, cited_numbers, prepare_model
from medqa.search import Searcher

MAX_CHARS = 300
EXAMPLES = ["高血圧を予防するための生活習慣は？", "HbA1cとは何ですか？", "熱中症が疑われるときの応急処置は？"]
HOLD = ("登録した文書の中に、この質問に答える十分な根拠が見つかりませんでした。"
        "体調や薬の相談は、医師や薬剤師にしてください。")


@st.cache_resource(show_spinner="モデルを準備しています。初回は数分かかります。")
def get_model() -> MedQA:
    return MedQA(prepare_model())


@st.cache_resource(show_spinner=False)
def get_searcher() -> Searcher:
    return Searcher()


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    used = [s["n"] for s in sources if s["cited"]]
    label = "根拠の文書：" + "".join(f"[{n}]" for n in used) if used else "参照した文書（回答に番号なし）"
    with st.expander(label):
        for s in sources:
            mark = "（回答で引用）" if s["cited"] else ""
            st.markdown(f"**[{s['n']}] {s['title']}：{s['heading']}**{mark}")
            st.markdown(s["text"])
            st.caption(f"更新日：{s['updated']}　／　{s['license']}")


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        show_sources(message.get("sources", []))


def answer(question: str) -> None:
    result = get_searcher().search(question)
    if not result.enough:  # 根拠が足りなければ、モデルを使わずに保留する
        st.session_state.messages.append({"role": "assistant", "text": HOLD})
        with st.chat_message("assistant"):
            st.markdown(HOLD)
        return
    with st.chat_message("assistant"):
        try:
            model = get_model()
            with st.spinner("文書を読んでいます"):
                stream = model.stream(question, [c.prompt_text for c in result.chunks])
                first = next(stream, "")

            def pieces():
                yield first
                yield from stream

            text = str(st.write_stream(pieces())).strip()
        except Exception as e:  # noqa: BLE001  画面には対処を出し、詳細はログに残す
            print(f"generation failed: {e!r}")
            st.error("回答を作れませんでした。少し待ってから、もう一度送信してください。")
            return
        if not text:
            text = HOLD
            st.markdown(text)
        cited = cited_numbers(text, len(result.chunks))
        sources = [] if NOT_FOUND in text else [
            {"n": i, "title": c.title, "heading": c.heading, "text": c.text, "cited": i in cited,
             "license": c.license, "updated": c.updated} for i, c in enumerate(result.chunks, 1)]
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "text": text, "sources": sources})


st.title("医療QAチャット")
st.caption("高血圧・糖尿病・脂質異常症・慢性腎臓病・熱中症・インフルエンザの文書をもとに答えます。"
           "質問は1つずつ独立して扱い、前のやり取りは引き継ぎません。")
st.caption("技術検証用です。診断・処方・治療の判断には使えません。個人情報は入力しないでください。"
           "急な強い症状があるときは、119番に連絡してください。")

messages = st.session_state.setdefault("messages", [])
if messages:
    with st.sidebar:
        if st.button("会話を消す", icon=":material/delete:", width="stretch"):
            messages.clear()
            st.rerun()

typed = st.chat_input("質問を入力", max_chars=MAX_CHARS)
picked = None
examples = st.empty()
if not messages and not typed:
    with examples.container():
        st.markdown("**質問の例**")
        for text in EXAMPLES:
            if st.button(text, key=text):
                picked = text

for m in messages:
    show(m)
question = (typed or picked or "").strip()
if question:
    examples.empty()
    messages.append({"role": "user", "text": question})
    show(messages[-1])
    answer(question)
