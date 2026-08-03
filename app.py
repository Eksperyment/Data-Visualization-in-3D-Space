import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.spatial.distance import pdist
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler
import streamlit as st


st.set_page_config(
    page_title="Data Visualization in 3D Space", layout="wide"
)

st.title("Data Visualization in 3D Space")

file_path = "Aggregated_data.xlsx"

try:
    df = pd.read_excel(file_path)

    feature_cols = [
        "Joy",
        "Sadness",
        "Fear",
        "Shame",
        "Anger",
        "Surprise",
        "Pride",
        "Grief",
        "Disgust",
    ]


    missing_cols = [col for col in feature_cols if col not in df.columns]

    if missing_cols:
        st.error(f"The following required columns are missing in {file_path}: {', '.join(missing_cols)}")
    else:
        X_raw = df[feature_cols].values


        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)


        orig_distances = pdist(X, metric="euclidean")
        mds_3d = MDS(
            n_components=3,
            random_state=0,
            metric=True,
            init="random",
            normalized_stress="auto",
        )
        coords_3d = mds_3d.fit_transform(X)

        embedded_distances_3d = pdist(coords_3d, metric="euclidean")


        kruskal_stress_3d = np.sqrt(
            np.sum((orig_distances - embedded_distances_3d) ** 2)
            / np.sum(orig_distances**2)
        )
        rsq_3d = np.corrcoef(orig_distances, embedded_distances_3d)[0, 1] ** 2


        col1, col2 = st.columns(2)
        col1.metric("Kruskal's Stress-1", f"{kruskal_stress_3d:.4f}")
        col2.metric("RSQ (R²)", f"{rsq_3d * 100:.2f}%")

        ids = [str(int(row["ID"])) if "ID" in df.columns else str(i) for i, row in df.iterrows()]


        fig_interactive = go.Figure(
            data=[
                go.Scatter3d(
                    x=coords_3d[:, 0],
                    y=coords_3d[:, 1],
                    z=coords_3d[:, 2],
                    mode="markers+text",
                    text=ids,
                    textposition="top center",
                    textfont=dict(size=11, color="black"),
                    marker=dict(
                        size=6,
                        color="#b300c4",
                        opacity=0.8,
                        line=dict(color="black", width=1),
                    ),
                )
            ]
        )

        fig_interactive.update_layout(
            title=dict(
                text=(
                    "<b>MDS 3D - Stimuli</b><br>"
                    f"<sup>Stress-1: {kruskal_stress_3d:.3f} | R²: {rsq_3d:.3f}</sup>"
                ),
                x=0.5,
                y=0.95,
                font=dict(size=18),
            ),
            scene=dict(
                xaxis_title="Dimension 1",
                yaxis_title="Dimension 2",
                zaxis_title="Dimension 3",
                aspectmode="cube",
            ),
            height=700,
            margin=dict(l=0, r=0, b=0, t=50),
        )

        st.plotly_chart(fig_interactive, use_container_width=True)

except FileNotFoundError:
    st.error(f"File '{file_path}' was not found in the root directory.")
