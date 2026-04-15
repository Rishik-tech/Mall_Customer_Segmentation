
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import DBSCAN, KMeans
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

# Configuration & Aesthetics
st.set_page_config(page_title="Mall Customer ML Dashboard", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #FAFAFA; }
    .main-header { font-size: 36px; font-weight: bold; color: #1E3A8A; margin-bottom: 20px; text-align: center; }
    .section-header { font-size: 24px; font-weight: 600; color: #2563EB; border-bottom: 2px solid #E5E7EB; padding-bottom: 5px; margin-top: 20px;}
    </style>
    """, unsafe_allow_html=True)

st.markdown('<div class="main-header">🛍️ Mall Customer Segmentation Pipeline</div>', unsafe_allow_html=True)

# Data Loading
if 'data' not in st.session_state:
    st.session_state['data'] = pd.read_csv('Mall_Customers.csv')

# Sidebar for Global Settings
st.sidebar.header("Pipeline Settings")
problem_type = st.sidebar.radio("1. Problem Type", ["Classification", "Regression"])

# Horizontal Navigation
tabs = st.tabs(["📥 Data & PCA", "📊 EDA", "🧹 Engineering", "🔍 Features", "🤖 Training", "📈 Tuning"])

# 1. Data Input & PCA
with tabs[0]:
    st.markdown('<div class="section-header">1. Data Input & Projection</div>', unsafe_allow_html=True)
    df = st.session_state['data']
    col1, col2 = st.columns([1, 2])
    with col1:
        st.write("### Dataset Preview")
        st.dataframe(df.head(10))
        target_col = st.selectbox("Select Target Feature", df.columns, index=4)
        features = st.multiselect("Select Features to Include", df.columns.tolist(), 
                                   default=['Age', 'Annual Income (k$)', 'Spending Score (1-100)'])
    with col2:
        # PCA Logic
        df_num = df.select_dtypes(include=[np.number]).fillna(0)
        pca = PCA(n_components=2)
        pcs = pca.fit_transform(StandardScaler().fit_transform(df_num))
        pdf = pd.DataFrame(pcs, columns=['PC1', 'PC2'])
        pdf['Target'] = df[target_col]
        st.plotly_chart(px.scatter(pdf, x='PC1', y='PC2', color='Target', 
                                   title="Overall Data Shape (PCA Projection)",
                                   color_continuous_scale="Portland"), use_container_width=True)

# 2. Exploratory Data Analysis
with tabs[1]:
    st.markdown('<div class="section-header">2. Exploratory Data Analysis (EDA)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1: 
        st.plotly_chart(px.histogram(df, x="Annual Income (k$)", color="Gender", marginal="box", 
                                     title="Income Distribution"), use_container_width=True)
    with c2: 
        st.plotly_chart(px.scatter(df, x="Age", y="Spending Score (1-100)", color="Gender", 
                                   title="Age vs Spending Score"), use_container_width=True)

# 3. Data Engineering & Outliers
with tabs[2]:
    st.markdown('<div class="section-header">3. Data Engineering & Cleaning</div>', unsafe_allow_html=True)
    st.write("#### Imputation")
    impute_method = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Mode"])
    
    st.write("#### Outlier Detection")
    o_method = st.selectbox("Algorithm", ["IQR", "Isolation Forest"])
    X_out = df.select_dtypes(include=[np.number])
    
    if o_method == "IQR":
        q1, q3 = X_out.quantile(0.25), X_out.quantile(0.75)
        iqr = q3 - q1
        outliers = ((X_out < (q1 - 1.5 * iqr)) | (X_out > (q3 + 1.5 * iqr))).any(axis=1)
    else:
        outliers = (IsolationForest(contamination=0.05).fit_predict(X_out) == -1)
        
    st.warning(f"Detected {sum(outliers)} outliers using {o_method}.")
    if sum(outliers) > 0:
        st.dataframe(df[outliers])
        if st.button("Delete These Records"):
            st.session_state['data'] = df[~outliers].reset_index(drop=True)
            st.success("Data Cleaned!")
            st.rerun()

# 4. Feature Selection
with tabs[3]:
    st.markdown('<div class="section-header">4. Feature Selection</div>', unsafe_allow_html=True)
    fs_m = st.radio("Method", ["Correlation", "Information Gain"])
    df_fs = df.copy()
    for c in df_fs.select_dtypes(include=['object']): 
        df_fs[c] = LabelEncoder().fit_transform(df_fs[c])
    
    X_f, y_f = df_fs.drop(columns=[target_col]), df_fs[target_col]
    if fs_m == "Correlation":
        corr_vals = df_fs.corr()[target_col].sort_values()
        st.plotly_chart(px.bar(corr_vals, title="Feature Correlation with Target"), use_container_width=True)
    else:
        scores = mutual_info_classif(X_f, y_f) if problem_type == "Classification" else mutual_info_regression(X_f, y_f)
        st.plotly_chart(px.bar(x=X_f.columns, y=scores, title="Mutual Information Scores"), use_container_width=True)

# 5. Model Selection & Split
with tabs[4]:
    st.markdown('<div class="section-header">5. Model Selection & Training</div>', unsafe_allow_html=True)
    split_c1, split_c2 = st.columns(2)
    t_size = split_c1.slider("Test Size (%)", 10, 50, 20)
    k_fold = split_c2.number_input("K-Fold (K)", 2, 10, 5)
    
    model_name = st.selectbox("Select Model", ["Linear/Logistic Regression", "SVM", "Random Forest", "KMeans"])
    
    if st.button("🚀 Train Model"):
        # Prepare Data
        df_t = df.copy()
        for c in df_t.select_dtypes(include=['object']): df_t[c] = LabelEncoder().fit_transform(df_t[c])
        X = df_t[features].drop(columns=[target_col], errors='ignore')
        y = df_t[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=t_size/100, random_state=42)
        
        # Initialize
        if model_name == "Linear/Logistic Regression":
            model = LogisticRegression() if problem_type == "Classification" else LinearRegression()
        elif model_name == "SVM":
            model = SVC(kernel='rbf') if problem_type == "Classification" else SVR(kernel='rbf')
        elif model_name == "Random Forest":
            model = RandomForestClassifier() if problem_type == "Classification" else RandomForestRegressor()
        else:
            model = KMeans(n_clusters=5)

        if model_name != "KMeans":
            model.fit(X_train, y_train)
            cv_s = cross_val_score(model, X_train, y_train, cv=k_fold).mean()
            st.session_state['model'] = model
            st.session_state['split'] = (X_train, X_test, y_train, y_test)
            st.success(f"Training Complete! K-Fold Score: {cv_s:.4f}")
        else:
            model.fit(X)
            st.success("KMeans Clustering Finished.")

# 6. Performance & Tuning
with tabs[5]:
    st.markdown('<div class="section-header">6. Evaluation & Hyperparameter Tuning</div>', unsafe_allow_html=True)
    if 'model' in st.session_state:
        X_tr, X_te, y_tr, y_te = st.session_state['split']
        model = st.session_state['model']
        y_pred = model.predict(X_te)
        
        m_c1, m_c2 = st.columns(2)
        score = r2_score(y_te, y_pred) if problem_type == "Regression" else accuracy_score(y_te, y_pred)
        m_c1.metric("Model Performance (Test)", f"{score:.4f}")
        
        # Overfit check
        train_score = model.score(X_tr, y_tr)
        m_c2.write(f"Training Score: {train_score:.4f}")
        if train_score > score + 0.15: st.error("⚠️ Significant Overfitting Detected")
        
        st.divider()
        st.write("#### Hyperparameter Tuning")
        if st.button("Run GridSearch Optimization"):
            with st.spinner("Tuning hyperparameters..."):
                # Example tuning for RF
                param_grid = {'n_estimators': [10, 50], 'max_depth': [None, 5]}
                grid = GridSearchCV(RandomForestRegressor() if problem_type=="Regression" else RandomForestClassifier(), param_grid, cv=3)
                grid.fit(X_tr, y_tr)
                st.write("Best Parameters Found:", grid.best_params_)
    else:
        st.info("Please train a model in the 'Training' tab first.")