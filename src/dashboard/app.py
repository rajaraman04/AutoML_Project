import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
import json
# ── Config ───────────────────────────────────────────────────────
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AutoML Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2rem; font-weight: bold; }
    .metric-label { font-size: 0.9rem; opacity: 0.85; }
    .winner-card  {
        background: linear-gradient(135deg, #1a6b3a, #28a745);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────
def get_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

def get_leaderboard():
    try:
        r = requests.get(f"{API_URL}/leaderboard", timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

def get_model_info():
    try:
        r = requests.get(f"{API_URL}/model-info", timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

def get_features():
    try:
        r = requests.get(f"{API_URL}/model-features", timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

def post_predict(features):
    try:
        r = requests.post(
            f"{API_URL}/predict",
            json={"features": features},
            timeout=10
        )
        return r.json() if r.status_code == 200 else None
    except:
        return None

def post_train(config):
    try:
        r = requests.post(
            f"{API_URL}/train",
            json=config,
            timeout=600
        )
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        return {"error": str(e)}


# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.title("AutoML Platform")
    st.caption("Bayesian Optimization + MLflow")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Home", "🎯 Train", "📊 Leaderboard", "🔮 Predict", "📈 Analytics"],
        label_visibility="collapsed"
    )

    st.divider()
    health = get_health()
    if health and health.get("model_ready"):
        st.success(f"✅ API Online")
        st.info(f"🏆 **Best:** {health['best_model'].upper()}\n\n"
                f"📊 **Score:** {health['best_score']}")
    else:
        st.error("❌ API Offline\nStart FastAPI first:\n`uvicorn src.api.app:app --reload --port 8000`")


# ════════════════════════════════════════════════════════════════
# 🏠 HOME PAGE
# ════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🤖 AutoML Platform")
    st.markdown("**Automated Machine Learning with Bayesian Optimization, MLflow Tracking & FastAPI**")
    st.divider()

    health = get_health()
    if health:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{'✅' if health['model_ready'] else '❌'}</div>
                <div class="metric-label">Model Status</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{health.get('best_model','—').upper()}</div>
                <div class="metric-label">Best Model</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{health.get('best_score','—')}</div>
                <div class="metric-label">ROC-AUC Score</div></div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{health.get('metric','—').upper()}</div>
                <div class="metric-label">Metric</div></div>""", unsafe_allow_html=True)
    else:
        st.error("Cannot connect to FastAPI backend. Make sure it's running on port 8000.")

    st.divider()
    st.subheader("🏗️ System Architecture")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **ML Pipeline:**
        - 🔷 XGBoost, LightGBM, CatBoost, Neural Net
        - 🔷 Bayesian Optimization via Optuna (TPE Sampler)
        - 🔷 Cross-validated model selection
        - 🔷 Automatic best model refit on full data

        **Tracking & Serving:**
        - 📦 MLflow experiment tracking (SQLite backend)
        - 🚀 FastAPI REST API with Swagger UI
        - 📊 Streamlit interactive dashboard
        """)
    with col2:
        st.markdown("""
        **Supported Tasks:**
        - ✅ Binary Classification
        - ✅ Multi-class Classification
        - ✅ Regression

        **Metrics:**
        - ✅ ROC-AUC, Accuracy, F1
        - ✅ RMSE, MAE, R²

        **Deployment:**
        - ☁️ AWS SageMaker / GCP Vertex AI ready
        """)


# ════════════════════════════════════════════════════════════════
# 🎯 TRAIN PAGE
# ════════════════════════════════════════════════════════════════
elif page == "🎯 Train":
    st.title("🎯 Train AutoML")
    st.divider()

    # ── Dataset Source Toggle ──────────────────────────────
    data_source = st.radio(
        "Dataset Source",
        ["📁 Upload CSV", "🧪 Use Demo Dataset"],
        horizontal=True
    )
    st.divider()

    # ── Config Controls ────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        task   = st.selectbox("Task Type", ["auto", "classification", "regression"])
        metric = st.selectbox("Metric",    ["auto", "roc_auc", "accuracy", "f1", "rmse", "r2"])
    with col2:
        n_trials = st.slider("Optuna Trials per Model", 5, 100, 20)
        cv_folds = st.slider("Cross-Validation Folds",  2, 10,  3)

    models = st.multiselect(
        "Models to Include",
        ["xgboost", "lightgbm", "catboost", "neuralnet"],
        default=["xgboost", "lightgbm", "catboost"]
    )

    # ── CSV Upload Mode ────────────────────────────────────
    if data_source == "📁 Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload your CSV dataset",
            type=["csv"],
            help="Any tabular dataset with a target column"
        )

        if uploaded_file:
            # Preview dataset
            df_preview = pd.read_csv(uploaded_file)
            uploaded_file.seek(0)  # Reset pointer after reading

            st.success(f"✅ Loaded: **{uploaded_file.name}** | "
                       f"{df_preview.shape[0]} rows × {df_preview.shape[1]} cols")

            st.subheader("📋 Dataset Preview")
            st.dataframe(df_preview.head(5), use_container_width=True)

            # Column stats
            col1, col2, col3 = st.columns(3)
            with col1: st.metric("Rows",     df_preview.shape[0])
            with col2: st.metric("Columns",  df_preview.shape[1])
            with col3: st.metric("Missing",  df_preview.isnull().sum().sum())

            # Target column selector
            target_col = st.selectbox(
                "🎯 Select Target Column",
                options=df_preview.columns.tolist(),
                index=len(df_preview.columns) - 1  # default to last column
            )

            # Show target distribution
            if target_col:
                st.subheader(f"📊 Target Distribution: `{target_col}`")
                val_counts = df_preview[target_col].value_counts()
                fig = px.bar(
                    x=val_counts.index.astype(str),
                    y=val_counts.values,
                    labels={"x": target_col, "y": "Count"},
                    color=val_counts.index.astype(str)
                )
                fig.update_layout(showlegend=False,
                                  plot_bgcolor="rgba(0,0,0,0)",
                                  paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

            st.info(f"⏱️ Estimated: ~{len(models) * n_trials * cv_folds // 60 + 1}-"
                    f"{len(models) * n_trials * cv_folds // 30 + 2} minutes")

            if st.button("🚀 Launch AutoML Training", type="primary",
                         use_container_width=True):
                if not models:
                    st.error("Please select at least one model.")
                elif not target_col:
                    st.error("Please select a target column.")
                else:
                    with st.spinner("🔄 Running AutoML on your dataset..."):
                        response = requests.post(
                            f"{API_URL}/train-csv",
                            files={"file": (uploaded_file.name,
                                           uploaded_file.getvalue(),
                                           "text/csv")},
                            data={
                                "target_col":       target_col,
                                "task":             task,
                                "metric":           metric,
                                "n_trials":         n_trials,
                                "cv_folds":         cv_folds,
                                "models_to_search": ",".join(models)
                            },
                            timeout=600
                        )

                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"✅ Training complete in {result['training_time_s']}s!")
                        st.markdown(f"""<div class="winner-card">
                            <div class="metric-value">🏆 {result['best_model'].upper()}</div>
                            <div class="metric-label">{result['metric'].upper()}: {result['best_score']}</div>
                        </div>""", unsafe_allow_html=True)
                        st.subheader("📊 Leaderboard")
                        st.dataframe(pd.DataFrame(result["leaderboard"]),
                                     use_container_width=True)
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")

    # ── Demo Dataset Mode ──────────────────────────────────
    else:
        st.info("🧪 Uses sklearn's make_classification (1000 samples, 20 features)")
        st.info(f"⏱️ Estimated: ~{len(models) * n_trials * cv_folds // 60 + 1}-"
                f"{len(models) * n_trials * cv_folds // 30 + 2} minutes")

        if st.button("🚀 Launch AutoML Training", type="primary",
                     use_container_width=True):
            if not models:
                st.error("Please select at least one model.")
            else:
                with st.spinner("🔄 Running Bayesian Optimization..."):
                    result = post_train({
                        "task": task if task != "auto" else "classification",
                        "metric": metric if metric != "auto" else "roc_auc",
                        "n_trials": n_trials,
                        "cv_folds": cv_folds,
                        "models_to_search": models
                    })

                if result and result.get("status") == "success":
                    st.success(f"✅ Done in {result['training_time_s']}s!")
                    st.markdown(f"""<div class="winner-card">
                        <div class="metric-value">🏆 {result['best_model'].upper()}</div>
                        <div class="metric-label">{result['metric'].upper()}: {result['best_score']}</div>
                    </div>""", unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(result["leaderboard"]),
                                 use_container_width=True)
                else:
                    st.error(f"Training failed: {result}")

# ════════════════════════════════════════════════════════════════
# 📊 LEADERBOARD PAGE
# ════════════════════════════════════════════════════════════════
elif page == "📊 Leaderboard":
    st.title("📊 Model Leaderboard")
    st.divider()

    data = get_leaderboard()
    if not data:
        st.warning("No model trained yet. Go to Train page first.")
    else:
        df = pd.DataFrame(data["leaderboard"])
        metric_col = [c for c in df.columns if c not in ["Rank", "Model", "Trials", "Best Params"]][0]

        # Winner callout
        st.markdown(f"""<div class="winner-card">
            <div class="metric-value">🏆 {data['best_model'].upper()}</div>
            <div class="metric-label">Best Model — {metric_col}: {df[metric_col].max()}</div>
        </div>""", unsafe_allow_html=True)
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📋 Rankings Table")
            st.dataframe(df[["Model", metric_col, "Trials"]], use_container_width=True)

        with col2:
            st.subheader("📊 Score Comparison")
            fig = go.Figure(go.Bar(
                x=df["Model"], y=df[metric_col],
                marker_color=["gold" if i == 0 else "steelblue" for i in range(len(df))],
                text=df[metric_col].round(4), textposition="outside"
            ))
            fig.update_layout(
                yaxis=dict(range=[df[metric_col].min() - 0.01, 1.0]),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("⚙️ Best Hyperparameters")
        info = get_model_info()
        if info:
            params_df = pd.DataFrame([
                {"Parameter": k, "Value": round(v, 6) if isinstance(v, float) else v}
                for k, v in info["best_params"].items()
            ])
            st.dataframe(params_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# 🔮 PREDICT PAGE
# ════════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    st.title("🔮 Live Predictions")
    st.divider()

    # Fetch schema from API
    try:
        schema_resp = requests.get(f"{API_URL}/model-schema", timeout=5)
        schema = schema_resp.json() if schema_resp.status_code == 200 else None
    except:
        schema = None

    if not schema:
        st.warning("⚠️ No model trained yet. Go to Train page first.")
    else:
        feature_names = schema["feature_names"]
        feature_meta  = schema["feature_meta"]   # None for synthetic
        n_features    = schema["n_features"]
        task          = schema["task"]
        health        = get_health()

        if health:
            st.info(f"🏆 Active Model: **{health['best_model'].upper()}** | "
                    f"Features: **{n_features}** | "
                    f"Task: **{task}** | "
                    f"Score: **{health['best_score']}**")

        tab1, tab2 = st.tabs(["🎛️ Interactive Inputs", "📋 Paste Raw JSON"])

        # ── Tab 1: Dynamic Inputs ──────────────────────────────
        with tab1:
            st.subheader("Adjust Features")
            n_cols   = min(4, n_features)
            cols     = st.columns(n_cols)
            raw_input = {}

            for i, feat in enumerate(feature_names):
                with cols[i % n_cols]:
                    if feature_meta is None:
                        # Synthetic data — all numerical sliders
                        val = st.slider(feat, -3.0, 3.0, 0.0, 0.1, key=f"s_{i}")
                    else:
                        meta = feature_meta[i]
                        if meta["type"] == "categorical":
                            # ← Dropdown for categorical features
                            val = st.selectbox(
                                feat,
                                options=meta["values"],
                                key=f"s_{i}"
                            )
                        else:
                            # ← Slider for numerical features
                            val = st.slider(
                                feat,
                                float(meta["min"]),
                                float(meta["max"]),
                                float(meta["mean"]),
                                key=f"s_{i}"
                            )
                    raw_input[feat] = val

            if st.button("🔮 Predict", type="primary", use_container_width=True):
                try:
                    resp = requests.post(
                        f"{API_URL}/predict-raw",
                        json=[raw_input],
                        timeout=10
                    )
                    result = resp.json() if resp.status_code == 200 else None

                    if result:
                        if task == "classification":
                            pred  = result["predictions"][0]
                            proba = result["probabilities"][0]
                            c1, c2, c3 = st.columns(3)
                            with c1: st.metric("Prediction", f"Class {pred}")
                            with c2: st.metric("P(Class 0)", f"{proba[0]:.4f}")
                            with c3: st.metric("P(Class 1)", f"{proba[1]:.4f}")

                            confidence = max(proba)
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=round(confidence * 100, 1),
                                title={"text": "Model Confidence (%)"},
                                gauge={
                                    "axis": {"range": [0, 100]},
                                    "bar":  {"color": "green" if confidence > 0.8 else "orange"},
                                    "steps": [
                                        {"range": [0,  60], "color": "#ffcccc"},
                                        {"range": [60, 80], "color": "#fff3cc"},
                                        {"range": [80,100], "color": "#ccffcc"},
                                    ]
                                }
                            ))
                            fig.update_layout(height=300, margin=dict(t=40, b=0))
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.metric("Predicted Value", f"{result['predictions'][0]:.4f}")
                    else:
                        st.error(f"Prediction failed: {resp.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

        # ── Tab 2: Raw JSON ────────────────────────────────────
        with tab2:
            st.subheader("Batch Prediction via JSON")
            st.markdown("Provide a list of dicts with real values "
                        "(strings for categories, numbers for numerical):")

            # Build a smart example using actual feature meta
            if feature_meta:
                example_row = {}
                for m in feature_meta:
                    if m["type"] == "categorical":
                        example_row[m["name"]] = m["values"][0]  # first category
                    else:
                        example_row[m["name"]] = round(m["mean"], 2)
                example = json.dumps([example_row, example_row], indent=2)
            else:
                example = json.dumps(
                    [{f: 0.0 for f in feature_names}], indent=2
                )

            json_input = st.text_area(
                "Paste list of input dicts:",
                value=example,
                height=200
            )

            if st.button("🔮 Run Batch Predict", type="primary",
                         use_container_width=True):
                try:
                    import json as json_lib
                    inputs_batch = json_lib.loads(json_input)

                    resp = requests.post(
                        f"{API_URL}/predict-raw",
                        json=inputs_batch,
                        timeout=10
                    )

                    if resp.status_code == 200:
                        result = resp.json()
                        if task == "classification":
                            df = pd.DataFrame({
                                "Sample":     [f"Sample {i+1}" for i in range(len(result["predictions"]))],
                                "Prediction": [f"Class {p}" for p in result["predictions"]],
                                "P(Class 0)": [round(p[0], 4) for p in result["probabilities"]],
                                "P(Class 1)": [round(p[1], 4) for p in result["probabilities"]],
                                "Confidence": [f"{max(p)*100:.1f}%" for p in result["probabilities"]]
                            })
                        else:
                            df = pd.DataFrame({
                                "Sample":          [f"Sample {i+1}" for i in range(len(result["predictions"]))],
                                "Predicted Value": result["predictions"]
                            })
                        st.dataframe(df, use_container_width=True)
                    else:
                        st.error(f"Error: {resp.json().get('detail')}")

                except Exception as e:
                    st.error(f"Invalid input: {e}")
# ════════════════════════════════════════════════════════════════
# 📈 ANALYTICS PAGE
# ════════════════════════════════════════════════════════════════
elif page == "📈 Analytics":
    st.title("📈 Analytics")
    st.divider()

    data = get_leaderboard()
    if not data:
        st.warning("No model trained yet. Go to Train page first.")
    else:
        df = pd.DataFrame(data["leaderboard"])
        metric_col = [c for c in df.columns if c not in ["Rank", "Model", "Trials", "Best Params"]][0]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🎯 Score Distribution")
            fig = px.bar(
                df, x="Model", y=metric_col, color="Model",
                color_discrete_sequence=px.colors.qualitative.Bold,
                text=metric_col
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("🔢 Trials Used per Model")
            fig2 = px.pie(
                df, names="Model", values="Trials",
                color_discrete_sequence=px.colors.qualitative.Bold,
                hole=0.4
            )
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("📊 Model Performance Radar")
        # Normalize scores for radar chart
        categories = ["ROC-AUC", "Trials Efficiency", "Rank Score"]
        fig3 = go.Figure()
        for _, row in df.iterrows():
            fig3.add_trace(go.Scatterpolar(
                r=[row[metric_col],
                   row["Trials"] / df["Trials"].max(),
                   1 - (row["Rank"] - 1) / len(df)],
                theta=categories,
                fill="toself",
                name=row["Model"]
            ))
        fig3.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("🔍 Live Prediction Simulator")
        st.markdown("Generate random samples and see how the model responds:")
        n_samples = st.slider("Number of random samples", 5, 50, 10)
        if st.button("🎲 Generate & Predict", use_container_width=True):
            random_features = np.random.uniform(-2, 2, (n_samples, 20)).tolist()
            result = post_predict(random_features)
            if result:
                proba_arr = np.array(result["probabilities"])
                sim_df = pd.DataFrame({
                    "Sample":     [f"S{i+1}" for i in range(n_samples)],
                    "Prediction": result["predictions"],
                    "P(Class 1)": proba_arr[:, 1].round(4),
                    "Confidence": (np.max(proba_arr, axis=1) * 100).round(1)
                })
                fig4 = px.bar(
                    sim_df, x="Sample", y="P(Class 1)",
                    color="Prediction", text="Confidence",
                    color_continuous_scale="RdYlGn",
                    title="P(Class 1) for Random Samples"
                )
                fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                                   paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig4, use_container_width=True)
                st.dataframe(sim_df, use_container_width=True)