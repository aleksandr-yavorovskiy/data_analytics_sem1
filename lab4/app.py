import pandas as pd
import plotly.express as px
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(
    page_title="ЛР 4 - Дашборд",
    layout="wide",
)

st.title("ЛР 4: Дашборд")
st.caption("Сравнение иерархической кластеризации, K-Means и DBSCAN на данных 46 городов мира")

# Загрузка и подготовка данных
df = pd.read_csv("results.csv")

FEATURES = ["Work", "Price", "Salary"]
FEATURE_LABELS = {
    "Work": "Рабочие часы в год (Work)",
    "Price": "Индекс цен (Price)",
    "Salary": "Индекс зарплаты (Salary)",
}



CLUSTER_NAMES = {
    "cluster_hierarchical": {
        1: "1. Сверхдорогие города",
        2: "2. Развитые города",
        3: "3. Дешёвые с обычной нагрузкой",
        4: "4. Дешёвые с длинным рабочим годом",
    },
    "cluster_kmeans": {
        0: "0. Бедные города (высокая нагрузка)",
        1: "1. Богатые города (высокие ЗП и цены)",
    },
    "cluster_dbscan": {
        -1: "-1. Шум / выбросы",
        0: "0. Экономически развитые города",
        1: "1. Бедные города",
    },
}

# Добавляем колонки с текстовыми названиями кластеров для графиков
for col, mapping in CLUSTER_NAMES.items():
    df[f"{col}_label"] = df[col].map(mapping)

METHODS = {
    "cluster_hierarchical": "Иерархический (Ward, k=4)",
    "cluster_kmeans": "K-Means (k=2)",
    "cluster_dbscan": "DBSCAN (eps=0.78, min_samples=4)",
}



X_scaled = StandardScaler().fit_transform(df[FEATURES])



# Вкладки дашборда
tab_eda, tab_compare, tab_detail, tab_conclusions = st.tabs([
    "Обзор данных",
    "Сравнение моделей",
    "Детальный 3D-разбор",
    "Метрики и выводы",
])




# ВКЛАДКА 1: ОБЗОР ДАННЫХ (EDA)
with tab_eda:
    st.subheader("Ключевые показатели выборки")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Городов в анализе", len(df))
    k2.metric("Исключено пропусков", 2, help="Cairo и Jakarta исключены из-за NaN в Work и Salary")
    k3.metric("Средние рабочие часы", f"{df['Work'].mean():.1f}")
    k4.metric("Средний индекс цен", f"{df['Price'].mean():.1f}")
    k5.metric("Средний индекс ЗП", f"{df['Salary'].mean():.1f}")

    st.divider()

    selected_feat = st.selectbox(
        "Поле для просмотра распределения и рейтинга",
        FEATURES,
        format_func=lambda x: FEATURE_LABELS[x],
    )

    c_hist, c_top = st.columns([1.4, 1])
    with c_hist:
        fig_hist = px.histogram(
            df,
            x=selected_feat,
            nbins=10,
            title=f"Распределение: {FEATURE_LABELS[selected_feat]}",
            labels={selected_feat: FEATURE_LABELS[selected_feat], "count": "Количество городов"},
            color_discrete_sequence=["#3b82f6"],
        )
        fig_hist.update_layout(bargap=0.1)
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_top:
        st.markdown(f"**Топ-10 городов по показателю `{selected_feat}`**")
        top10 = df[["City", selected_feat]].sort_values(by=selected_feat, ascending=False).head(10)
        st.dataframe(top10, use_container_width=True, hide_index=True)

# ==========================================
# ВКЛАДКА 2: ВИЗУАЛЬНОЕ СРАВНЕНИЕ МОДЕЛЕЙ
# ==========================================
with tab_compare:
    st.subheader("Сравнение разбиений на плоскости признаков")
    ax1, ax2 = st.columns(2)
    with ax1:
        x_axis = st.selectbox("Ось X", FEATURES, index=1, format_func=lambda x: FEATURE_LABELS[x])
    with ax2:
        y_axis = st.selectbox("Ось Y", FEATURES, index=0, format_func=lambda x: FEATURE_LABELS[x])

    cols = st.columns(3)
    for idx, (col, title) in enumerate(METHODS.items()):
        label_col = f"{col}_label"
        with cols[idx]:
            st.markdown(f"**{title}**")
            fig_sc = px.scatter(
                df.sort_values(col),
                x=x_axis,
                y=y_axis,
                color=label_col,
                hover_name="City",
                hover_data=FEATURES,
                height=420,
                labels={label_col: "Кластер"},
            )
            fig_sc.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2))
            st.plotly_chart(fig_sc, use_container_width=True)

# ==========================================
# ВКЛАДКА 3: ДЕТАЛЬНЫЙ 3D-РАЗБОР МЕТОДА
# ==========================================
with tab_detail:
    st.subheader("3D-пространство признаков и профили кластеров")
    chosen_method = st.selectbox(
        "Выберите метод кластеризации",
        list(METHODS.keys()),
        format_func=lambda k: METHODS[k],
    )
    chosen_label_col = f"{chosen_method}_label"

    col_3d, col_stats = st.columns([1.3, 1])

    with col_3d:
        fig_3d = px.scatter_3d(
            df.sort_values(chosen_method),
            x="Work",
            y="Price",
            z="Salary",
            color=chosen_label_col,
            hover_name="City",
            title=f"3D-кластеры: {METHODS[chosen_method]}",
            height=540,
            labels={chosen_label_col: "Кластер"},
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col_stats:
        st.markdown("**Размеры кластеров**")
        pie_df = df[chosen_label_col].value_counts().reset_index()
        pie_df.columns = ["Кластер", "Городов"]
        fig_pie = px.pie(pie_df, names="Кластер", values="Городов", height=250)
        fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("**Средние значения по кластерам**")
        profile = df.groupby(chosen_label_col)[FEATURES].mean().round(1)
        profile["Городов"] = df.groupby(chosen_label_col).size()
        st.dataframe(profile, use_container_width=True)

    st.markdown("**Состав кластеров по городам**")
    for label_name, group in df.groupby(chosen_label_col):
        cities_str = ", ".join(sorted(group["City"].tolist()))
        st.write(f"**{label_name} ({len(group)}):** {cities_str}")

# ==========================================
# ВКЛАДКА 4: МЕТРИКИ И ВЫВОДЫ
# ==========================================
with tab_conclusions:
    st.subheader("Сводная таблица метрик качества")

    metrics_rows = []
    for col, name in METHODS.items():
        labels = df[col]
        mask = labels != -1
        n_clusters = len(set(labels[mask]))
        outliers = int((labels == -1).sum())

        sil = silhouette_score(X_scaled[mask], labels[mask])
        ch = calinski_harabasz_score(X_scaled[mask], labels[mask])
        db = davies_bouldin_score(X_scaled[mask], labels[mask])

        metrics_rows.append({
            "Алгоритм": name,
            "Кластеров": n_clusters,
            "Выбросы (шум)": outliers,
            "Silhouette (выше лучше)": round(sil, 3),
            "Calinski-Harabasz (выше лучше)": round(ch, 1),
            "Davies-Bouldin (ниже лучше)": round(db, 3),
        })

    metrics_df = pd.DataFrame(metrics_rows)

    c_tbl, c_bar = st.columns([1.3, 1])
    with c_tbl:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    with c_bar:
        fig_sil = px.bar(
            metrics_df,
            x="Алгоритм",
            y="Silhouette (выше лучше)",
            color="Алгоритм",
            text="Silhouette (выше лучше)",
            title="Сравнение коэффициента силуэта",
            height=300,
        )
        fig_sil.update_layout(showlegend=False)
        st.plotly_chart(fig_sil, use_container_width=True)

    st.divider()
    st.subheader("Итоговые выводы по работе")
    st.markdown("""
    * **Общая закономерность:** во всех трёх методах прослеживается чёткая обратная зависимость между уровнем зарплат/цен и продолжительностью рабочего года. В экономически развитых городах люди работают меньше часов в год при более высоких доходах и ценах.
    * **Иерархическая кластеризация (Ward, k=4):** даёт наиболее детализированную и содержательную сегментацию: отделяет «сверхдорогие» города (*Geneva, Zurich, Tokyo* и др.) и разделяет развивающиеся города по длительности рабочего года.
    * **K-Means (k=2):** выделяет два крупных макрокластера («богатые» и «бедные» города) и показывает высокий коэффициент силуэта за счёт простоты разделения на две контрастные группы.
    * **DBSCAN (eps=0.78, min_samples=4):** корректно отделяет ядра развитых и бедных городов, но отправляет в шум 8 городов (в основном сверхдорогие мегаполисы с уникальными показателями).
    """)

    st.warning(
        "**Методологическое примечание:** DBSCAN формально показывает более высокие метрики плотности и разделимости "
        "(Silhouette и Davies-Bouldin), так как исключает 8 пограничных и аномальных городов в шумовой кластер (`-1`). "
        "При выборе лучшей модели важно учитывать, требуется ли классифицировать все города без исключения."
    )
