# Modelo de Fidelización y Recompra — Online Retail II

Pipeline completo de **Data Science aplicado a retail online**: desde el análisis exploratorio hasta un sistema de scoring accionable que clasifica clientes en tres tiers de actuación comercial. Práctica final del **Máster en Data Science e Inteligencia Artificial**.

> 📊 **[Ver presentación ejecutiva (PDF)](./presentacion-modelo-fidelizacion.pdf)** · 📓 **[Notebook completo](./MODELO.ipynb)**

---

## Resumen del proyecto

A partir del dataset público **Online Retail II (UCI)** —más de 1M de transacciones reales de un retailer online del Reino Unido entre 2009 y 2011— se construye un modelo de clasificación que estima la **probabilidad de recompra** de cada cliente en los próximos 3 meses. El objetivo de negocio es dotar al equipo comercial de una tabla accionable para diseñar dos tipos de campaña:

- **Fidelización** → incentivar a quien ya muestra tendencia a volver
- **Retención** → actuar antes de perder a quien lleva tiempo sin comprar

| Métrica | Valor |
|---|---|
| Transacciones procesadas | 1M+ |
| Clientes únicos | 5.878 |
| Periodo de observación | 24 meses |
| AUC-ROC del modelo final | **0.79** |
| Clientes clasificados en tabla accionable | 5.196 |

---

## Estructura del análisis

### 1. Decisiones sobre los datos (pre-modelado)

- **Ventana temporal:** 21 meses de observación + 3 meses de evaluación, con fecha de corte el **01/09/2011**
- **Exclusiones razonadas:** registros sin `Customer ID` (~22%), cancelaciones con factura `C`, y transacciones con `Quantity ≤ 0` o `Price ≤ 0` (correcciones contables)
- **Variable derivada:** `n_cancelaciones` se conserva como feature, no como filtro, bajo la hipótesis de que muchas cancelaciones señalan peor experiencia y por tanto menor recompra

### 2. Análisis exploratorio (EDA)

Hallazgos clave que condicionan el modelado:

- El **85.5% del revenue** procede del Reino Unido → mercado dominante
- Estacionalidad clara con **pico en octubre–noviembre** (campaña navideña)
- Mediana de **3 facturas por cliente** en 2 años → base mayoritariamente ocasional
- **44.7% de clientes** recompró tras la fecha de corte → target equilibrado, sin necesidad de técnicas de balanceo

### 3. Detección de anomalías

Un pequeño grupo de **mayoristas atípicos** distorsionaría los coeficientes del modelo. Se aplica **Isolation Forest** (`contamination=1%`) para detectarlos:

| Grupo | Recency media | Frequency media | Monetary media |
|---|---|---|---|
| Outliers (53) | 61.9 días | 80.5 facturas | £77.726 |
| Normales (5.196) | 206 días | 4.9 facturas | £1.915 |

Los 53 outliers se excluyen del modelado supervisado.

### 4. Segmentación K-Means (RFM)

Antes de modelar, se segmenta a los clientes en perfiles RFM. Selección de `k=2` por Silhouette Score = **0.579**, indicando separación clara:

- **Cluster 0** — Ocasionales (88%, 4.576 clientes): recency ~228 días, frequency ~3
- **Cluster 1** — Activos (12%, 620 clientes): recency ~48 días, frequency ~18

El cluster se usa como **feature adicional** en el modelo supervisado.

### 5. Modelado supervisado y comparativa

Pipeline con `StandardScaler` + clasificador, train/test split 80/20.

| Modelo | AUC-ROC | Accuracy | Kappa | MCC |
|---|---|---|---|---|
| ★ **Regresión Logística** | **0.7903** | 71.4% | 0.427 | 0.429 |
| Random Forest (base) | 0.7609 | 69.9% | — | — |
| Random Forest (GridSearchCV) | 0.7869 | 72.1% | 0.435 | 0.435 |

**Decisión:** Regresión Logística como modelo final. AUC ligeramente superior y coeficientes directamente interpretables para el equipo comercial. Con solo 5 features la relación es esencialmente lineal — la complejidad del Random Forest no aporta valor adicional.

### 6. Explicabilidad y scoring accionable

Coeficientes del modelo final:

| Feature | Coeficiente | Lectura de negocio |
|---|---|---|
| **Recency** | −0.83 | A más tiempo sin comprar, menos probable que vuelva |
| **Frequency** | +0.57 | El hábito de compra instalado es la mejor señal predictiva |
| **n_cancelaciones** | +0.46 | Hallazgo inesperado: cancelar también es interactuar |
| **Cluster** | (efecto) | El segmento activo eleva la probabilidad base |
| **Monetary** | +0.03 | Gastar mucho sin frecuencia no predice recompra |

**Tabla accionable resultante:**

| Tier | Clientes | % | Acción comercial |
|---|---|---|---|
| Fidelización (prob ≥ 0.65) | 1.420 | 27% | Programa de recompensas, cross-sell |
| Seguimiento (0.40–0.65) | 1.627 | 31% | Comunicación regular, encuestas |
| Retención (prob < 0.40) | 2.149 | 42% | Descuentos, recordatorios, recuperación |

### 7. Bonus — Sistema de recomendación

Como complemento, se implementan **tres enfoques de recomendación** sobre la matriz usuario-producto (5.878 × 4.631 con 98.23% de esparsidad):

- **Popularidad ponderada** — top productos por nº de clientes distintos. Resuelve cold start de usuarios nuevos
- **Content-Based (TF-IDF + similitud coseno)** — vectoriza descripciones de producto. Resuelve cold start de ítems nuevos
- **Filtrado Colaborativo (TruncatedSVD, 20 factores)** — captura afinidades ocultas. RMSE = 1.52

Estrategia híbrida pensada para producción: **SVD** para usuarios con historial, **Popularidad** para nuevos, **Content-Based** para productos sin interacciones.

---

## Stack técnico

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` (`KMeans`, `IsolationForest`, `LogisticRegression`, `RandomForestClassifier`, `GridSearchCV`, `TfidfVectorizer`, `TruncatedSVD`) · `Jupyter`

---

## Dataset

**Online Retail II** — UCI Machine Learning Repository
🔗 https://archive.ics.uci.edu/dataset/502/online+retail+ii

El dataset no se incluye en este repositorio por su tamaño (>100MB). Para reproducir el análisis, descárgalo desde el enlace anterior y colócalo en la raíz del proyecto con el nombre `online_retail_II.xlsx`.

---

## Conclusiones principales

1. **El modelo funciona:** AUC 0.79 indica que en el 79% de los casos clasifica correctamente al cliente que recompró frente al que no
2. **La frecuencia manda:** el hábito de compra histórico es el predictor más potente
3. **La recencia marca urgencia:** los clientes con alta recency necesitan acción comercial inmediata
4. **La simplicidad ganó:** Regresión Logística > Random Forest optimizado, con la ventaja añadida de interpretabilidad
5. **Hallazgo inesperado:** las cancelaciones correlacionan positivamente con la recompra (interactuar, aunque sea para cancelar, sigue siendo señal de relación)

---

## Próximos pasos

- Incorporar features adicionales: categoría de producto, ticket medio, ratio cancelaciones/compras, mes de última compra
- Validación rolling con múltiples fechas de corte para verificar estabilidad temporal
- Probar XGBoost o LightGBM cuando el espacio de features crezca
- Productivizar como pipeline mensual de scoring para alimentar la herramienta de campañas

---

## Autor

**Alejandro Rodríguez de la Rosa**
Marketing · Data Science · IA
📧 alejandrorodriguezdelarosa@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/alejandro-rodríguez-de-la-rosa-015956301)
