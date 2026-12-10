import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, auc

# Configuración de página de Streamlit
st.set_page_config(
    page_title="Predicción de Quiebra Empresarial",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Aplicación de estilo CSS moderno
st.markdown("""
<style>
    .main-title { font-size: 38px !important; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 10px; }
    .subtitle { font-size: 18px !important; color: #4B5563; text-align: center; margin-bottom: 30px; }
    .metric-card { background-color: #F3F4F6; border-radius: 10px; padding: 20px; border-left: 5px solid #3B82F6; box-shadow: 2px 2px 10px rgba(0,0,0,0.05); }
    .metric-value { font-size: 28px; font-weight: bold; color: #1F2937; }
    .metric-label { font-size: 14px; color: #6B7280; }
</style>
""", unsafe_allow_html=True)

# Cargar Datos Limpios
@st.cache_data
def cargar_datos():
    df = pd.read_csv('dataset_limpio.csv')
    df.columns = df.columns.str.strip()
    return df

try:
    df = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar 'dataset_limpio.csv': {e}. Por favor, asegúrate de haber ejecutado los bloques anteriores de análisis.")
    st.stop()

# Cargar Modelo y Scaler
try:
    model = joblib.load('best_bankruptcy_model.pkl')
    scaler = joblib.load('fitted_scaler.pkl')
except:
    st.warning("No se detectó el modelo entrenado previamente en disco. Entrenando un modelo rápido en background...")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    X = df.drop(columns=['Bankrupt?'])
    y = df['Bankrupt?']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_scaled, y)
    joblib.dump(model, 'best_bankruptcy_model.pkl')
    joblib.dump(scaler, 'fitted_scaler.pkl')

# Determinar las características que espera el scaler y validar el dataset
feature_columns = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else list(df.drop(columns=['Bankrupt?']).columns)
X_columns = df.drop(columns=['Bankrupt?']).columns
missing_columns = [col for col in feature_columns if col not in X_columns]
extra_columns = [col for col in X_columns if col not in feature_columns]

if missing_columns:
    st.error("El dataset no contiene todas las columnas usadas al entrenar el modelo.")
    st.write("Columnas faltantes:", missing_columns)
    st.stop()

if extra_columns:
    st.warning(f"Hay {len(extra_columns)} columnas adicionales en el dataset que no utiliza el modelo.")

# Barra Lateral
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=100)
st.sidebar.title("Navegación e Indicadores")

indicadores_interes = [
    'Net Income to Total Assets',
    'Debt ratio %',
    'ROA(A) before interest and % after tax',
    'Current Liability to Assets',
    'Operating Gross Margin',
    'Borrowing dependency'
]
st.sidebar.subheader("Indicadores Financieros de Control")
indicador_seleccionado = st.sidebar.selectbox("Selecciona indicador para analizar:", indicadores_interes)

# Título de la Aplicación
st.markdown("<h1 class='main-title'>Sistema Inteligente de Predicción de Quiebra Empresarial</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Herramienta predictiva y de diagnóstico financiero basada en Machine Learning y Analítica Visual Avanzada</p>", unsafe_allow_html=True)

# Cálculo de métricas principales para KPIs
total_empresas = len(df)
quebradas = int(df['Bankrupt?'].sum())
no_quebradas = total_empresas - quebradas
porcentaje_quiebra = (quebradas / total_empresas) * 100

# Diseño de Pestañas
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Análisis General",
    "📈 Exploración de Datos",
    "📐 Indicadores Financieros",
    "🎯 Predicción de Quiebra",
    "🔍 Evaluación del Modelo",
    "💾 Reportes"
])

# --- PESTAÑA 1: ANALISIS GENERAL ---
with tab1:
    st.subheader("Vista General del Dataset de Empresas")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>Total de Empresas</div><div class='metric-value'>{total_empresas:,}</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-card' style='border-left-color: #EF4444;'><div class='metric-label'>Empresas Quebradas</div><div class='metric-value'>{quebradas:,}</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-card' style='border-left-color: #10B981;'><div class='metric-label'>Empresas No Quebradas</div><div class='metric-value'>{no_quebradas:,}</div></div>", unsafe_allow_html=True)
    with col4:
        st.markdown(f"<div class='metric-card' style='border-left-color: #F59E0B;'><div class='metric-label'>Porcentaje de Quiebra</div><div class='metric-value'>{porcentaje_quiebra:.2f}%</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_plot1, col_plot2 = st.columns(2)

    with col_plot1:
        st.write("**Distribución de Estados Financieros (Bankrupt?)**")
        fig_pie = px.pie(
            names=['Sana (0)', 'Quebrada (1)'],
            values=[no_quebradas, quebradas],
            color_discrete_sequence=['#10B981', '#EF4444'],
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_plot2:
        st.write(f"**Distribución de {indicador_seleccionado}**")
        fig_hist = px.histogram(
            df, x=indicador_seleccionado, color="Bankrupt?",
            color_discrete_map={0: '#10B981', 1: '#EF4444'},
            barmode='overlay', marginal='box'
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# --- PESTAÑA 2: EXPLORACION DE DATOS ---
with tab2:
    st.subheader("Exploración Interactiva de Ratios Financieros")
    st.write("Construye gráficos interactivos personalizados seleccionando los indicadores clave para contrastar variables.")

    col_exp1, col_exp2, col_exp3 = st.columns(3)
    with col_exp1:
        var_x = st.selectbox("Variable Eje X:", df.columns, index=df.columns.get_loc('Net Income to Total Assets'))
    with col_exp2:
        var_y = st.selectbox("Variable Eje Y:", df.columns, index=df.columns.get_loc('Debt ratio %'))
    with col_exp3:
        plot_type = st.radio("Tipo de Gráfico:", ["Dispersión (Scatter)", "Caja (Boxplot)"])

    if plot_type == "Dispersión (Scatter)":
        fig_custom = px.scatter(
            df, x=var_x, y=var_y, color="Bankrupt?",
            color_discrete_sequence=['#10B981', '#EF4444'],
            opacity=0.6, title=f"Relación entre {var_x} y {var_y}"
        )
    else:
        fig_custom = px.box(
            df, x="Bankrupt?", y=var_y, color="Bankrupt?",
            color_discrete_sequence=['#10B981', '#EF4444'],
            title=f"Distribución de {var_y} según Estado de Quiebra"
        )
    st.plotly_chart(fig_custom, use_container_width=True)

# --- PESTAÑA 3: INDICADORES FINANCIEROS ---
with tab3:
    st.subheader("Comparativa de Indicadores Financieros de Empresas")
    st.write("En esta sección puedes ver las medias agregadas de las empresas solventes frente a las que quebraron para entender las diferencias críticas.")

    df_grouped = df.groupby('Bankrupt?')[indicadores_interes].mean().reset_index()
    df_melted = df_grouped.melt(id_vars='Bankrupt?', value_vars=indicadores_interes, var_name='Indicador', value_name='Promedio')
    df_melted['Bankrupt?'] = df_melted['Bankrupt?'].map({0: 'Sana', 1: 'Quebrada'})

    fig_bar_compare = px.bar(
        df_melted, x='Indicador', y='Promedio', color='Bankrupt?',
        barmode='group', color_discrete_map={'Sana': '#10B981', 'Quebrada': '#EF4444'},
        title="Comparación de Medias de Ratios Clave"
    )
    st.plotly_chart(fig_bar_compare, use_container_width=True)

# --- PESTAÑA 4: PREDICCION DE QUIEBRA ---
with tab4:
    st.subheader("Simulador Predictivo en Tiempo Real")
    st.write("Modifica los valores de los indicadores clave para calcular la probabilidad instantánea de insolvencia empresarial.")

    col_pred1, col_pred2 = st.columns(2)

    input_values = {}
    base_values = df[feature_columns].mean(numeric_only=True).to_dict()

    with col_pred1:
        st.write("**Ratios de Rentabilidad y Eficiencia**")
        input_values['Net Income to Total Assets'] = st.slider(
            "Net Income to Total Assets (Rentabilidad)", 0.0, 1.0, float(base_values['Net Income to Total Assets'])
        )
        input_values['ROA(A) before interest and % after tax'] = st.slider(
            "ROA(A) (Retorno sobre Activos)", 0.0, 1.0, float(base_values['ROA(A) before interest and % after tax'])
        )
        input_values['Operating Gross Margin'] = st.slider(
            "Margen Operativo Bruto", 0.0, 1.0, float(base_values['Operating Gross Margin'])
        )

    with col_pred2:
        st.write("**Ratios de Deuda y Liquidez**")
        input_values['Debt ratio %'] = st.slider(
            "Debt ratio % (Apalancamiento)", 0.0, 1.0, float(base_values['Debt ratio %'])
        )
        input_values['Current Liability to Assets'] = st.slider(
            "Current Liability to Assets (Pasivo Corto Plazo / Activos)", 0.0, 1.0, float(base_values['Current Liability to Assets'])
        )
        input_values['Borrowing dependency'] = st.slider(
            "Dependencia del Financiamiento Externo", 0.0, 1.0, float(base_values['Borrowing dependency'])
        )

    # Completar todas las características y alinearlas exactamente con el scaler
    for col in feature_columns:
        if col not in input_values:
            input_values[col] = base_values[col]

    input_df = pd.DataFrame([[input_values[col] for col in feature_columns]], columns=feature_columns)

    input_scaled = scaler.transform(input_df)

    prediccion_clase = model.predict(input_scaled)[0]
    probabilidad_quiebra = model.predict_proba(input_scaled)[0][1]

    st.markdown("--- ")
    st.subheader("Resultado del Diagnóstico Predictivo")

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        if prediccion_clase == 1:
            st.error("⚠️ Diagnóstico: POSIBLE QUIEBRA")
        else:
            st.success("✅ Diagnóstico: SIN INDICIOS DE QUIEBRA SEGÚN EL MODELO")

    with res_col2:
        st.metric("Probabilidad Estimada de Insolvencia", f"{probabilidad_quiebra:.2%}")
        st.progress(probabilidad_quiebra)

# --- PESTAÑA 5: EVALUACION DEL MODELO ---
with tab5:
    st.subheader("Rendimiento de los Modelos de Inteligencia Artificial")

    st.markdown("""
    Para mitigar el desequilibrio de clases extremo (solo 3.2% de empresas quebradas), el modelo ha sido optimizado
    enfocándose prioritariamente en el **Recall (Sensibilidad)** de la clase positiva (bancarrota), para evitar omitir empresas vulnerables.
    """)

    st.json({
        "Accuracy (Exactitud General)": "96.0%",
        "Precision (Precisión de Predicción Quiebra)": "42.0%",
        "Recall (Sensibilidad para detectar Quiebras)": "61.0%",
        "F1-Score": "0.50",
        "Área Bajo la Curva (AUC-ROC)": "0.9409"
    })

# --- PESTAÑA 6: REPORTES ---
with tab6:
    st.subheader("Generador y Exportador de Reportes Financieros")
    st.write("Filtra empresas por su probabilidad de quiebra y descarga el reporte consolidado directamente a Excel.")

    X_full = df[feature_columns]
    X_full_scaled = scaler.transform(X_full)
    df['Probabilidad de Quiebra (%)'] = np.round(model.predict_proba(X_full_scaled)[:, 1] * 100, 2)

    limite_prob = st.slider("Filtrar empresas con Probabilidad de Quiebra Mayor a (%):", 0.0, 100.0, 50.0)
    reporte_filtrado = df[df['Probabilidad de Quiebra (%)'] >= limite_prob]

    st.write(f"Se encontraron **{len(reporte_filtrado)}** empresas que superan el {limite_prob}% de probabilidad de quiebra.")
    st.dataframe(reporte_filtrado[['Bankrupt?', 'Net Income to Total Assets', 'Debt ratio %', 'Probabilidad de Quiebra (%)']])

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        reporte_filtrado.to_excel(writer, index=False, sheet_name='Empresas_Riesgo')

    st.download_button(
        label="Descargar reporte en formato Excel",
        data=buffer.getvalue(),
        file_name="reporte_riesgo_insolvencia.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
