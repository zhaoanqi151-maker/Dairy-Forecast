import streamlit as st

st.title("测试页面")
st.write("这是一个测试应用")
st.success("测试成功！")

# 测试数据加载
import pandas as pd
df = pd.DataFrame({"A": [1, 2, 3], "B": ["a", "b", "c"]})
st.dataframe(df)

# 测试图表
import plotly.express as px
fig = px.scatter(df, x="A", y="A", color="B")
st.plotly_chart(fig, use_container_width=True)
