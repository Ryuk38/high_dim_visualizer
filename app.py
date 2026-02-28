import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# =============================
# Page Config
# =============================
st.set_page_config(
    page_title="High-Dimensional Data Behaviour Visualizer",
    page_icon="🧠",
    layout="wide"
)

sns.set(style="whitegrid")

# Dark-mode friendly plots
plt.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none"
})

np.random.seed(42)

# =========================================================
# 🎨 PREMIUM UI STYLING
# =========================================================
st.markdown("""
<style>

/* ===== MAIN TITLE ===== */
.premium-title {
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(90deg, #4f8bf9, #7c4dff, #00c6ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.15em;
}

/* ===== SUBTITLE ===== */
.premium-subtitle {
    font-size: 17px;
    color: #8b949e;
    margin-bottom: 0.6em;
}

/* ===== METRIC CARDS ===== */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.12);
    padding: 14px;
    border-radius: 16px;
    backdrop-filter: blur(6px);
}

/* ===== SECTION CARD ===== */
.section-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.10);
    padding: 18px;
    border-radius: 18px;
    margin-bottom: 14px;
}

/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(120,120,120,0.18);
}

/* ===== TABS ===== */
.stTabs [data-baseweb="tab"] {
    font-size: 15px;
    font-weight: 600;
}

/* ===== PLOT SPACING ===== */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

</style>
""", unsafe_allow_html=True)

# =============================
# Header
# =============================
st.markdown('<div class="premium-title">🧠 High-Dimensional Data Behaviour Visualizer</div>', unsafe_allow_html=True)
st.markdown('<div class="premium-subtitle">M.Sc. Big Data Analytics Project — Curse of Dimensionality Study</div>', unsafe_allow_html=True)
st.divider()

# =========================================================
# ================= CORE FUNCTIONS ========================
# =========================================================

def generate_data(n_points, dimension):
    return np.random.rand(n_points, dimension)

def distance_statistics(data):
    dists = pairwise_distances(data)
    dists = dists[np.triu_indices_from(dists, k=1)]
    return np.min(dists), np.max(dists), np.mean(dists), dists

def relative_contrast(d_min, d_max):
    if d_max == 0:
        return 0
    return (d_max - d_min) / d_max

def compute_spread(data):
    return np.mean(np.std(data, axis=0))

def build_knn_graph(data, k=5):
    nbrs = NearestNeighbors(n_neighbors=k)
    nbrs.fit(data)
    _, indices = nbrs.kneighbors(data)

    G = nx.Graph()
    for i in range(len(data)):
        for j in indices[i]:
            if i != j:
                G.add_edge(i, j)
    return G

# =========================================================
# Cached stats
# =========================================================
@st.cache_data
def get_static_dimension_stats(dimensions):
    ratio_list, min_list, max_list, mean_list, spread_list = [], [], [], [], []

    for dim in dimensions:
        temp_data = generate_data(500, dim)
        mn, mx, mean_val, _ = distance_statistics(temp_data)

        min_list.append(mn)
        max_list.append(mx)
        mean_list.append(mean_val)
        ratio_list.append(relative_contrast(mn, mx))
        spread_list.append(compute_spread(temp_data))

    return ratio_list, min_list, max_list, mean_list, spread_list

# =========================================================
# KNN FAILURE DEMO
# =========================================================
@st.cache_data
def knn_high_dim_demo():
    dims = [2, 5, 10, 20, 50, 100, 200]
    accuracies = []

    n_samples = 1500
    rng = np.random.RandomState(42)

    for d in dims:
        signal = rng.randn(n_samples, 2) * 2.0
        y = (signal[:, 0] + signal[:, 1] > 0).astype(int)

        if d > 2:
            noise = rng.randn(n_samples, d - 2)
            X = np.hstack([signal, noise])
        else:
            X = signal

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train, y_train)
        accuracies.append(accuracy_score(y_test, model.predict(X_test)))

    return dims, accuracies

# =========================================================
# PCA RECOVERY
# =========================================================
@st.cache_data
def knn_with_pca_recovery():
    dims = [2, 5, 10, 20, 50, 100, 200]
    acc_before, acc_after = [], []

    n_samples = 1500
    rng = np.random.RandomState(42)

    for d in dims:
        signal = rng.randn(n_samples, 2) * 2.0
        y = (signal[:, 0] + signal[:, 1] > 0).astype(int)

        if d > 2:
            noise = rng.randn(n_samples, d - 2)
            X = np.hstack([signal, noise])
        else:
            X = signal

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)
        acc_before.append(accuracy_score(y_test, knn.predict(X_test)))

        pca = PCA(n_components=2)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)

        knn_pca = KNeighborsClassifier(n_neighbors=5)
        knn_pca.fit(X_train_pca, y_train)
        acc_after.append(accuracy_score(y_test, knn_pca.predict(X_test_pca)))

    return dims, acc_before, acc_after

# =========================================================
# NUMERIC SUMMARY TABLE (DATA-DRIVEN)
# =========================================================
import pandas as pd

@st.cache_data
def create_numeric_summary():
    # get distance stats for contrast
    dims_static = [2, 5, 10, 20, 50, 100, 200]
    ratio_list, _, _, _, _ = get_static_dimension_stats(dims_static)

    # get KNN accuracies
    dims_knn, acc_before, acc_after = knn_with_pca_recovery()

    rows = []
    for d, rc, before, after in zip(dims_knn, ratio_list, acc_before, acc_after):
        rows.append({
            "Dimension": d,
            "Relative Contrast": round(rc, 4),
            "KNN Accuracy (Before PCA)": round(before, 4),
            "KNN Accuracy (After PCA)": round(after, 4),
        })

    return pd.DataFrame(rows)

# =============================
# Sidebar
# =============================
st.sidebar.header("⚙️ Experiment Controls")

dimension = st.sidebar.selectbox(
    "📐 Select Dimension",
    [2, 10, 50, 100, 300, 500],
    index=2
)

n_points = st.sidebar.slider("🔢 Number of Points", 100, 1000, 500)
k_value = st.sidebar.slider("🔗 k for k-NN Graph (2D only)", 2, 10, 4)

# =============================
# Generate data
# =============================
data = generate_data(n_points, dimension)
d_min, d_max, d_mean, all_dists = distance_statistics(data)
ratio = relative_contrast(d_min, d_max)
spread = compute_spread(data)

# =============================
# Metrics
# =============================
st.subheader("📊 Key Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Min Distance", f"{d_min:.4f}")
c2.metric("Max Distance", f"{d_max:.4f}")
c3.metric("Relative Contrast", f"{ratio:.4f}")
c4.metric("Spread", f"{spread:.4f}")

st.divider()

# =============================
# Tabs
# =============================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Distance Distribution",
    "📉 Relative Contrast",
    "📊 Spread Analysis",
    "🔗 k-NN Graph",
    "🚀 Real-World KNN Impact",
    "🧩 PCA Recovery"
])

# TAB 1
with tab1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    fig1, ax1 = plt.subplots(figsize=(6,4))
    sns.histplot(all_dists, bins=40, kde=True, ax=ax1)
    ax1.set_title(f"Distance Distribution (d={dimension})")
    st.pyplot(fig1, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 2
with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    dimensions = [2, 10, 50, 100, 300, 500]
    ratio_list, min_list, max_list, mean_list, spread_list = get_static_dimension_stats(dimensions)

    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.plot(dimensions, ratio_list, marker='o')
    ax2.set_title("Concentration of Measure")
    st.pyplot(fig2, use_container_width=True)

    fig3, ax3 = plt.subplots(figsize=(6,4))
    ax3.plot(dimensions, min_list, label="Min")
    ax3.plot(dimensions, max_list, label="Max")
    ax3.plot(dimensions, mean_list, label="Mean")
    ax3.legend()
    st.pyplot(fig3, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 3
with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    fig4, ax4 = plt.subplots(figsize=(6,4))
    ax4.plot(dimensions, spread_list, marker='s')
    st.pyplot(fig4, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# TAB 4
with tab4:
    if dimension == 2:
        data_2d = data[:120]
        G = build_knn_graph(data_2d, k_value)
        pos = {i: data_2d[i] for i in range(len(data_2d))}
        fig5, ax5 = plt.subplots(figsize=(6,6))
        nx.draw(G, pos, node_size=25, edge_color='gray', ax=ax5)
        st.pyplot(fig5, use_container_width=True)
    else:
        st.info("k-NN graph visualization available only when dimension = 2.")

# TAB 5
with tab5:
    dims_knn, accs_knn = knn_high_dim_demo()
    fig6, ax6 = plt.subplots(figsize=(6,4))
    ax6.plot(dims_knn, accs_knn, marker='o')
    ax6.set_title("KNN Failure in High Dimensions")
    st.pyplot(fig6, use_container_width=True)

# TAB 6
with tab6:
    dims_pca, acc_before, acc_after = knn_with_pca_recovery()
    fig7, ax7 = plt.subplots(figsize=(6,4))
    ax7.plot(dims_pca, acc_before, marker='o', label="Before PCA")
    ax7.plot(dims_pca, acc_after, marker='s', label="After PCA")
    ax7.legend()
    ax7.set_title("PCA Mitigates the Curse of Dimensionality")
    st.pyplot(fig7, use_container_width=True)
# =============================
# NUMERIC SUMMARY TABLE
# =============================
st.subheader("📊 Summary Table: Effect of Dimensionality")

summary_df = create_numeric_summary()
st.dataframe(summary_df, use_container_width=True)
st.divider()
st.caption("© M.Sc. Big Data Analytics — Curse of Dimensionality Study")