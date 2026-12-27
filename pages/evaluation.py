import altair as alt
import pandas as pd
import streamlit as st

from medqa.model import REPO

BASE, OURS = "ベースモデル", "medqa-ja"
ROWS = [  # モデルカードに記載の評価結果（学習に使っていない 2,000 問）
    ("検索なし", BASE, 0.328, "100%", "–", "0%", "–"),
    ("検索なし", OURS, 0.402, "100%", "–", "100%", "–"),
    ("検索あり", BASE, 0.088, "16.2%", "100%", "85%", "89.3%"),
    ("検索あり", OURS, 0.784, "83.9%", "100%", "100%", "84.7%"),
]
COLUMNS = ["検索", "モデル", "一致度", "回答率", "出典形式の正答率",
           "対象外の質問に答えなかった割合", "正解文書がないとき回答を控えた割合"]
df = pd.DataFrame(ROWS, columns=COLUMNS)

st.title("評価結果")
st.markdown("検索と組み合わせると、参照回答との一致度は **0.784** でした。")

dark = st.context.theme.type == "dark"
ink = "#efefef" if dark else "#191919"
colors = ["#e76624", "#338ced"] if dark else ["#f47230", "#257de0"]
base = alt.Chart(df).encode(
    x=alt.X("検索:N", sort=["検索なし", "検索あり"], title=None, axis=alt.Axis(labelAngle=0, labelFontSize=14)),
    xOffset=alt.XOffset("モデル:N", sort=[BASE, OURS]),
    y=alt.Y("一致度:Q", title=None, scale=alt.Scale(domain=[0, 0.9]), axis=None),
    tooltip=["検索", "モデル", alt.Tooltip("一致度:Q", format=".3f"), "回答率"],
)
bars = base.mark_bar(size=56, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
    color=alt.Color("モデル:N", scale=alt.Scale(domain=[BASE, OURS], range=colors),
                    legend=alt.Legend(orient="top", title=None, labelFontSize=13)))
labels = base.mark_text(dy=-10, fontSize=15, fontWeight="bold", color=ink).encode(
    text=alt.Text("一致度:Q", format=".3f"))
st.markdown("**参照回答との一致度（文字2-gram F1）**")
st.altair_chart((bars + labels).properties(height=320), width="stretch")

st.markdown("**すべての指標**")
st.dataframe(df, hide_index=True, width="stretch",
             column_config={"一致度": st.column_config.NumberColumn(format="%.3f")})

st.markdown("""**数値を読むときの注意**
- 一致度は文字の重なりを測る指標で、医学的な正しさを示すものではありません。
- 評価では、正解の文書を検索の対象に入れました。そのため、数値は高く出やすくなっています。
- 医療専門職による評価は、まだ行っていません。
- 対象外の質問は、テンプレートから作った200問で評価しました。
- **このアプリの精度ではありません。** アプリは評価時と違い、6つの文書を文字の一致で検索し、軽くしたモデル（int8）で答えます。""")
st.caption(f"出典：[{REPO}](https://huggingface.co/{REPO})")
