# Sistema de Detección y Clasificación Automática de Disgrafía mediante Análisis de Grafos en Escritura Manuscrita


## RESUMEN

La disgrafía es un trastorno del aprendizaje que afecta del 5% al 20% de los niños en edad escolar, causando dificultades significativas en la escritura manuscrita. El diagnóstico tradicional depende de evaluaciones subjetivas por especialistas, siendo costoso y a menudo tardío. Este proyecto presenta un sistema innovador de detección automática de disgrafía que combina análisis de imágenes mediante Redes Neuronales Convolucionales (CNN) con análisis estructural mediante Graph Neural Networks (GNN). El enfoque propuesto convierte imágenes de escritura en representaciones de grafos, donde nodos representan puntos clave en trazos y aristas codifican características espaciales. La arquitectura híbrida EfficientNetB3-GraphSAGE permite capturar tanto características visuales globales como patrones topológicos de la escritura. Los resultados esperados incluyen una exactitud superior al 85% en clasificación de tres categorías (normal, leve, severa), con especial énfasis en sensibilidad para minimizar falsos negativos. El sistema incorpora consideraciones éticas robustas, incluyendo análisis de sesgos por edad, género y origen socioeconómico. Esta herramienta tiene potencial para revolucionar el screening temprano de disgrafía en entornos educativos, facilitando intervención oportuna y reduciendo costos de evaluación.

**Palabras clave:** Disgrafía, Aprendizaje Profundo, Graph Neural Networks, Análisis de Escritura, Detección Automática, Redes Neuronales Convolucionales

---

## 1. INTRODUCCIÓN

### 1.1 Contexto del Problema

La disgrafía, definida como un trastorno específico del aprendizaje que afecta la capacidad de escritura manuscrita, representa uno de los desafíos educativos más prevalentes pero frecuentemente no diagnosticados en la población escolar. Estudios epidemiológicos internacionales reportan una prevalencia entre 5% y 20% en niños de edad escolar (Hamstra-Bletz & Blöte, 1993; Rosenblum et al., 2003), con variaciones atribuibles a criterios diagnósticos y poblaciones estudiadas.

Las manifestaciones de la disgrafía son heterogéneas e incluyen:

- **Irregularidades en el trazo:** Presión inconsistente del instrumento de escritura, temblores en líneas, discontinuidades no intencionales
- **Espaciamiento deficiente:** Distancias irregulares entre letras, palabras y líneas; dificultad para mantener márgenes
- **Inconsistencia de tamaño:** Variabilidad significativa en dimensiones de letras dentro de una misma muestra
- **Problemas de orientación:** Inclinación excesiva o errática, dificultad para seguir líneas horizontales
- **Formación inadecuada de grafemas:** Letras malformadas, incompletas o con proporciones incorrectas

El impacto de la disgrafía trasciende las dificultades técnicas de escritura. Los niños afectados frecuentemente experimentan:

1. **Rezago académico:** Dificultad en todas las materias que requieren escritura, desde matemáticas hasta ensayos literarios
2. **Impacto emocional:** Baja autoestima, ansiedad ante tareas de escritura, frustración crónica
3. **Consecuencias sociales:** Posible exclusión o bullying por parte de pares, especialmente en edades tempranas
4. **Efectos a largo plazo:** Sin intervención, 40% de riesgo de abandono escolar (Berninger et al., 2006)

### 1.2 Limitaciones del Diagnóstico Actual

El proceso diagnóstico tradicional de disgrafía enfrenta múltiples barreras:

**Subjetividad:** La evaluación depende de la observación manual de especialistas (psicopedagogos, terapeutas ocupacionales, neuropsicólogos). Estudios de confiabilidad inter-evaluador muestran coeficientes kappa de apenas 0.6-0.7, indicando consistencia moderada (Rosenblum et al., 2003).

**Escasez de recursos:** En países en desarrollo y zonas rurales, la disponibilidad de especialistas capacitados es limitada. El ratio promedio en Latinoamérica es de 1 especialista por 5000 estudiantes, muy inferior a las recomendaciones internacionales.

**Costo económico:** Una evaluación neuropsicológica completa cuesta entre $500 y $2000 USD, representando una barrera infranqueable para familias de bajos recursos.

**Diagnóstico tardío:** La detección promedio ocurre entre segundo y cuarto grado de primaria, cuando el niño ya lleva 2-4 años de rezago acumulativo y ha desarrollado patrones motores inadecuados difíciles de corregir.

**Falta de objetividad:** No existen métricas cuantitativas estandarizadas universalmente aceptadas. Los instrumentos disponibles (ETCH, BHK, DASH) requieren interpretación experta y entrenamiento específico.

### 1.3 Oportunidad: Inteligencia Artificial en Salud y Educación

Los avances recientes en aprendizaje profundo han revolucionado el análisis de imágenes médicas, con aplicaciones exitosas en detección de retinopatía diabética (Gulshan et al., 2016), clasificación de lesiones cutáneas (Esteva et al., 2017) y diagnóstico de neumonía por rayos X (Rajpurkar et al., 2017). Estos sistemas demuestran rendimiento equiparable o superior a especialistas humanos en tareas específicas.

En el ámbito educativo, sin embargo, la aplicación de IA a trastornos del aprendizaje permanece limitada. Estudios pioneros como el de Dimauro et al. (2020) han demostrado viabilidad de CNN para clasificación de disgrafía, pero con limitaciones significativas:

- Datasets pequeños (< 500 muestras)
- Enfoque únicamente en características visuales, ignorando propiedades estructurales
- Falta de interpretabilidad clínica
- Validación limitada a poblaciones homogéneas

### 1.4 Justificación del Proyecto

Este proyecto aborda las limitaciones identificadas mediante un enfoque innovador que:

1. **Combina análisis visual y estructural:** Integración de CNN para características de imagen con Graph Neural Networks para análisis topológico de trazos

2. **Representa escritura como grafos:** Conversión de imágenes a grafos donde nodos son puntos clave (endpoints, bifurcaciones) y aristas codifican trazos, capturando relaciones espaciales y conectividad

3. **Proporciona objetividad:** Métricas cuantitativas reproducibles que eliminan variabilidad inter-evaluador

4. **Es escalable y accesible:** Una vez entrenado, puede analizar miles de muestras diariamente a costo marginal cercano a cero

5. **Facilita intervención temprana:** Screening masivo en escuelas permite identificación en grados iniciales, cuando la plasticidad neuromotora es mayor

6. **Incorpora ética desde el diseño:** Análisis explícito de sesgos, transparencia en decisiones, y posicionamiento como herramienta de asistencia (no reemplazo) de profesionales

### 1.5 Objetivos del Proyecto

**Objetivo General:**

Diseñar, implementar y evaluar un sistema de aprendizaje profundo que analice imágenes de escritura manuscrita, extraiga representaciones de grafos de los trazos, y clasifique automáticamente la presencia y severidad de disgrafía en tres categorías (normal, leve, severa), alcanzando una exactitud mínima del 85% y proporcionando visualizaciones interpretables para uso clínico.

**Objetivos Específicos:**

1. Desarrollar un pipeline robusto de preprocesamiento de imágenes que normalice variabilidad en condiciones de captura, calidad de papel e instrumentos de escritura

2. Implementar algoritmos de esqueletización y extracción de puntos clave para convertir imágenes en representaciones de grafos con features de nodos y aristas

3. Diseñar una arquitectura híbrida CNN-GNN que combine análisis visual global (EfficientNetB3) con análisis estructural (GraphSAGE) mediante módulo de fusión

4. Entrenar y validar el modelo utilizando técnicas de data augmentation, transfer learning y regularización para maximizar generalización

5. Alcanzar métricas de rendimiento clínicamente relevantes: sensibilidad ≥ 90% para casos severos (prioridad en falsos negativos), especificidad ≥ 85%

6. Implementar técnicas de interpretabilidad (Grad-CAM, visualización de grafos) para explicar decisiones del modelo a profesionales

7. Evaluar sesgos potenciales relacionados con edad, género, origen socioeconómico y estilo de enseñanza de escritura mediante análisis desglosado de rendimiento

8. Documentar limitaciones, casos de fallo y recomendaciones para uso responsable del sistema

---

## 2. REVISIÓN DE LITERATURA

### 2.1 Disgrafía: Definición y Neurobiología

La disgrafía es clasificada en el DSM-5 bajo "Trastorno Específico del Aprendizaje con dificultad en la expresión escrita" (APA, 2013). Su etiología es multifactorial, involucrando:

**Factores neurobiológicos:** Estudios de neuroimagen funcional (fMRI) revelan hipoactivación en regiones cerebrales asociadas con control motor fino (corteza premotora, cerebelo) y procesamiento visoespacial (lóbulo parietal) durante tareas de escritura (Berninger & Wolf, 2009).

**Déficits cognitivos subyacentes:** Dificultades en memoria de trabajo fonológica, atención sostenida y funciones ejecutivas correlacionan fuertemente con disgrafía (Rosenblum et al., 2003).

**Comorbilidad:** 60% de niños con disgrafía presentan también dislexia o TDAH, sugiriendo bases neurobiológicas compartidas (Nicolson & Fawcett, 2011).

### 2.2 Métodos Tradicionales de Evaluación

**Escalas estandarizadas:**

- **BHK (Beknopte Beoordelingsmethode voor Kinder Handschriften):** Sistema holandés que evalúa 13 ítems incluyendo tamaño, inclinación, espaciamiento. Validado en múltiples idiomas pero requiere evaluador entrenado (Hamstra-Bletz & Blöte, 1993).

- **DASH (Detailed Assessment of Speed of Handwriting):** Enfatiza velocidad de escritura junto con legibilidad. Normas disponibles para edades 9-16 años (Barnett et al., 2007).

- **ETCH (Evaluation Tool of Children's Handwriting):** Evaluación holística incluyendo escritura alfabética, numérica y de oraciones. Subjetividad significativa en calificación (Amundson, 1995).

**Análisis cinemático:**

Dispositivos digitales (tablets con stylus sensible a presión) capturan señales temporales durante escritura: velocidad, aceleración, presión, tiempo en aire vs. papel. Estudios demuestran que niños con disgrafía exhiben:

- Mayor variabilidad en velocidad de escritura
- Presión excesiva o insuficiente del stylus
- Movimientos en aire prolongados (pausas)
- Aceleraciones irregulares (jerk elevado)

Limitación principal: requiere hardware especializado no disponible en la mayoría de contextos educativos.

### 2.3 Machine Learning Tradicional para Análisis de Escritura

**Enfoques basados en features manuales:**

Drotár et al. (2016) utilizaron 25 características cinemáticas (e.g., velocidad media, desviación estándar de presión, número de inversiones de velocidad) para detectar enfermedad de Parkinson mediante análisis de escritura. SVM con kernel RBF alcanzó 82% de accuracy, demostrando que features de movimiento son informativos pero requieren ingeniería manual exhaustiva.

Asselborn et al. (2018) extrajeron 53 features morfológicas y cinemáticas para screening de disgrafía en 298 niños suizos. Random Forest classifier logró 78% de accuracy, pero generalización a otros idiomas fue limitada.

**Limitaciones de enfoques tradicionales:**

1. **Dependencia de feature engineering:** Requiere expertise de dominio para diseñar características relevantes
2. **Generalización limitada:** Features óptimas para un contexto pueden no transferir a otros
3. **Pérdida de información:** Reducción dimensional a features predefinidas descarta patrones sutiles
4. **Incapacidad de aprender representaciones:** No mejoran automáticamente con más datos

### 2.4 Deep Learning para Análisis de Escritura

**Redes Neuronales Convolucionales (CNN):**

Dimauro et al. (2020) aplicaron VGG16 modificada para clasificación de disgrafía en 400 imágenes de escritura de niños italianos. Preprocesamiento incluyó binarización y normalización. Resultados: 89% accuracy, 91% sensitivity, demostrando viabilidad de end-to-end learning sin feature engineering manual.

Limitaciones: dataset pequeño, validación en un solo idioma, falta de análisis de sesgos, interpretabilidad limitada.

**Arquitecturas híbridas CNN+RNN:**

Likforman-Sulem et al. (2017) propusieron CNN para features espaciales seguida de LSTM para capturar dependencias temporales en escritura online (con timestamps). Aplicación a disgrafía en francés mostró resultados prometedores pero requiere datos online no siempre disponibles.

### 2.5 Graph Neural Networks: Estado del Arte

**Fundamentos teóricos:**

Las Graph Neural Networks extienden deep learning a datos estructurados no-euclidianos. En lugar de grillas regulares (imágenes) o secuencias (texto), GNNs operan sobre grafos arbitrarios donde datos residen en nodos/aristas y topología codifica relaciones.

**Arquitecturas relevantes:**

1. **Graph Convolutional Networks (GCN) - Kipf & Welling (2017):** Generalización de convolución a grafos mediante agregación de información de vecindarios. Fórmula de propagación:

   H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))

   Donde A es matriz de adyacencia, D matriz de grados, H^(l) representaciones en capa l.

2. **GraphSAGE - Hamilton et al. (2017):** Sampling and Aggregating. Escalable a grafos grandes mediante muestreo de vecindarios. Funciones de agregación: mean, LSTM, max-pooling. Permite inferencia inductiva (predicción en nodos nunca vistos durante entrenamiento).

3. **Graph Attention Networks (GAT) - Veličković et al. (2018):** Mecanismo de atención para ponderar importancia de vecinos. Aprende qué conexiones son más relevantes para la tarea.

**Aplicaciones a escritura y documentos:**

Impedovo et al. (2019) representaron escritura manuscrita como grafos dirigidos donde nodos son strokes y aristas codifican orden temporal. Features de grafo (betweenness centrality, clustering coefficient) alimentaron SVM para reconocimiento de escritor. Accuracy 87%, superando enfoques basados en features visuales tradicionales.

Este trabajo pionero demostró que representaciones grafales capturan estructura intrínseca de escritura, pero no se aplicó específicamente a disgrafía.

### 2.6 Ética y Equidad en AI para Poblaciones Vulnerables

**Sesgos algorítmicos en salud:**

Buolamwini & Gebru (2018) documentaron tasas de error hasta 34% mayores en sistemas de reconocimiento facial para mujeres de piel oscura vs. hombres blancos, evidenciando sesgos en datasets y algoritmos.

Obermeyer et al. (2019) encontraron que un algoritmo ampliamente usado en hospitales estadounidenses para asignar recursos de salud exhibía sesgo racial significativo, sub-tratando pacientes negros en comparación con pacientes blancos igualmente enfermos.

**Consideraciones específicas para poblaciones infantiles:**

1. **Consentimiento informado:** Requerido de padres/tutores; asentimiento del niño si edad apropiada (>7-8 años)
2. **Privacidad reforzada:** COPPA (Children's Online Privacy Protection Act) establece protecciones adicionales para datos de menores de 13 años
3. **Riesgo de etiquetado:** Diagnósticos erróneos pueden crear profecías autocumplidas y estigmatización
4. **Equidad en acceso:** Sistemas deben ser accesibles independientemente de recursos socioeconómicos

**Frameworks éticos aplicables:**

- **WHO Guidance on AI for Health (2021):** 6 principios clave: protección de autonomía, promoción de bienestar, prevención de daño, justicia, explicabilidad, responsabilidad
- **EU AI Act:** Clasifica sistemas de salud como "alto riesgo", requiriendo evaluaciones rigurosas pre-deployment
- **ACM Code of Ethics:** Énfasis en responsabilidad profesional de desarrolladores

### 2.7 Síntesis y Gap Identificado

**Fortalezas de literatura existente:**

- Demostración de viabilidad de ML/DL para análisis de escritura
- Identificación de features cinemáticas y morfológicas relevantes
- Precedentes exitosos de GNNs en análisis de estructuras grafales

**Limitaciones no resueltas:**

1. **Ausencia de enfoques híbridos:** No existen sistemas que combinen análisis visual (CNN) con análisis estructural (GNN) para disgrafía
2. **Datasets limitados:** La mayoría de estudios usan <500 muestras, insuficiente para generalización robusta
3. **Sesgo geográfico y lingüístico:** Predominancia de estudios en inglés/europeo; escasez de investigación en español/latinoamericano
4. **Falta de interpretabilidad:** Sistemas de caja negra dificultan adopción clínica y confianza
5. **Validación ética insuficiente:** Pocos estudios analizan explícitamente sesgos por edad, género, nivel socioeconómico

**Este proyecto aborda el gap mediante:**

- Arquitectura híbrida CNN-GNN novedosa
- Representación de escritura como grafos con features de nodos/aristas
- Enfoque explícito en interpretabilidad (Grad-CAM, visualización de grafos)
- Análisis de equidad en subgrupos demográficos
- Documentación transparente de limitaciones y casos de fallo

---

## 3. METODOLOGÍA

### 3.1 Diseño General del Sistema

El sistema propuesto sigue una arquitectura de **dual-stream neural network** que procesa la misma muestra de escritura desde dos perspectivas complementarias:

**Image Stream (CNN):** Analiza características visuales globales de la imagen de escritura (densidad de tinta, texturas, patrones de distribución espacial)

**Graph Stream (GNN):** Analiza estructura topológica de trazos representados como grafo (conectividad, regularidad, propiedades de nodos/aristas)

**Fusion Module:** Combina outputs de ambas ramas mediante concatenación y capas densas para predicción final en 3 categorías: Normal, Disgrafía Leve, Disgrafía Severa.

### 3.2 Dataset y Recolección de Datos

**Fuentes de datos (para implementación real):**

Dado que no existen datasets públicos grandes de disgrafía, el proyecto requeriría recolección mediante:

1. **Colaboración con instituciones educativas:** Escuelas primarias (grados 2-5) para muestras de escritura de niños con y sin diagnóstico de disgrafía

2. **Etiquetado por expertos:** Psicopedagogos y terapeutas ocupacionales clasificarían muestras en 3 categorías según criterios estandarizados (e.g., BHK)

3. **Tamaño objetivo:** Mínimo 1500 muestras (500 por categoría) para entrenamiento + validación + prueba

**Protocolo de recolección:**

- Tarea estandarizada: Copia de párrafo de 50 palabras en papel blanco sin líneas
- Condiciones controladas: Misma iluminación, lápiz HB #2, 10 minutos de tiempo
- Metadata recolectada: Edad, grado escolar, género, mano dominante, idioma materno
- Consentimiento informado de padres + asentimiento del niño

**Consideraciones éticas:**

- Aprobación de comité de ética institucional
- Anonimización inmediata post-captura (ID numérico único)
- Almacenamiento seguro conforme GDPR/COPPA
- Derecho de retiro sin penalización

**Para este proyecto académico:** Utilizamos datos sintéticos generados algorítmicamente que simulan características de escritura normal y disgráfica para demostración de metodología.

### 3.3 Preprocesamiento de Imágenes

**Pipeline implementado:**

```
Imagen original (RGB, resolución variable)
    ↓
1. Conversión a escala de grises
    ↓
2. Binarización adaptativa (Sauvola)
    - Window size: 25 pixels
    - k parameter: 0.2
    ↓
3. Eliminación de ruido (Morphological operations)
    - Opening: kernel 2x2
    - Closing: kernel 2x2
    ↓
4. Crop de contenido (eliminar márgenes vacíos)
    - Detectar bounding box de pixels no-cero
    - Agregar padding mínimo (10 pixels)
    ↓
5. Normalización de tamaño (300x300 pixels)
    - Resize manteniendo aspect ratio
    - Padding con ceros para alcanzar tamaño target
    ↓
6. Conversión a RGB (para compatibilidad con CNN pre-entrenada)
    ↓
7. Normalización de valores de pixel [0, 1]
```

**Justificación de decisiones:**

- **Sauvola sobre Otsu:** Binarización adaptativa local maneja mejor variaciones de iluminación en imágenes capturadas con smartphone/cámara
- **Tamaño 300x300:** Balance entre resolución suficiente para detalles y eficiencia computacional (EfficientNetB3 acepta este tamaño)
- **Crop antes de resize:** Maximiza uso de píxeles para contenido relevante, evitando desperdicio en márgenes vacíos

### 3.4 Extracción de Representación de Grafos

**Algoritmo de esqueletización:**

Aplicamos Zhang-Suen thinning algorithm para reducir trazos a líneas de 1 pixel de ancho ("esqueleto"). Este algoritmo iterativo elimina pixels de bordes preservando conectividad topológica.

**Detección de keypoints:**

Identificamos dos tipos de puntos clave:

1. **Endpoints:** Pixels con exactamente 1 vecino en 8-connectivity. Representan inicios/finales de trazos.

2. **Junctions:** Pixels con 3 o más vecinos. Representan cruces o bifurcaciones (e.g., letra "t", "x").

**Construcción del grafo:**

A continuación se explica la selección de código y se documenta cada parte para mayor claridad:

### Construcción del Grafo con NetworkX

```python
G = networkx.Graph()
```
- **Descripción:** Se inicializa un grafo vacío utilizando la librería NetworkX, que permitirá representar la escritura como una estructura de grafos.

#### **Nodos**
- **Cómo se añaden:** Para cada *keypoint* detectado en el esqueleto de la imagen (endpoint o junction) se añade un nodo al grafo `G`.
- **Atributos de cada nodo:**
    - `pos`: Coordenadas originales en la imagen, (x, y).
    - `pos_norm`: Coordenadas normalizadas en el rango [0,1], es decir, (x/width, y/height), esto facilita la generalización y el entrenamiento de la GNN.
    - `degree`: Número de conexiones (aristas) del nodo, útil para identificar su relevancia estructural.
    - `node_type`: Tipo de nodo, codificado como 'endpoint' (extremo de un trazo) o 'junction' (punto de cruce/bifurcación).
- **Motivación:** Esto permite codificar la estructura espacial y lógica de la escritura en el grafo.

#### **Aristas**
- **Cómo se añaden:** Se identifica, en el esqueleto de la imagen, cada par de keypoints que estén conectados por un trazo y se añade una arista entre ellos.
- **Atributos de cada arista:**
    - `length`: Distancia euclidiana entre los dos nodos, mide la "longitud" del trazo.
    - `angle`: Ángulo de dirección (calculado con `arctan2(dy, dx)`), importante para entender la orientación de los trazos.
    - `curvature`: Curvatura promedia del trazo que une los nodos, da información sobre la forma del trazo.
- **Motivación:** Captura la información geométrica relevante de las conexiones entre partes significativas de la escritura.

---

### Representación de Features

**Para nodos (vector de 5 dimensiones):**
- `x` normalizado [0,1]
- `y` normalizado [0,1]
- `degree`: Cuántas aristas tiene el nodo
- Codificación del tipo (`node_type`): 0 para endpoint, 1 para junction
- Constante 1.0 (bias): Se añade para facilitar el aprendizaje en las redes neuronales, permitiendo una traslación en la función de activación.

**Para aristas (vector de 3 dimensiones):**
- Longitud normalizada de la arista
- Ángulo (`angle`) en rango [-π, π]
- Curvatura promedio del segmento

**Motivación:** Estas features representan la geometría y conectividad del grafo derivado de la escritura, lo que permite a la GNN aprender patrones morfológicos discriminativos.

---

### Conversión a PyTorch Geometric

- Se transforma el grafo de NetworkX a un objeto `torch_geometric.data.Data` para que pueda ser procesado por una Graph Neural Network (GNN):
    - `x`: Tensor de features de nodos, dimensión `[num_nodes, 5]`.
    - `edge_index`: Tensor que indica las conexiones entre nodos `[2, num_edges]`.
    - `edge_attr`: Tensor de features de aristas `[num_edges, 3]`.
- **Objetivo:** Estandarizar la entrada para poder usar arquitecturas GNN con PyTorch Geometric, facilitando el aprendizaje supervisionado.

---

### Arquitectura del Modelo (Resumen de Documentación)

#### 1. **EfficientNetB3 como extractor de features de imagen**

```python
EfficientNetB3(
    include_top=False,
    weights='imagenet',
    input_shape=(300, 300, 3),
    pooling='avg'  # Global Average Pooling
)
# Salida: Vector de 1536 dimensiones
```
- Uso de EfficientNetB3 pre-entrenado en ImageNet como extractor de características.
- Se elimina la capa de clasificación original (`include_top=False`), utilizando solo las capas convolucionales y el _global average pooling_ para obtener un vector denso con información relevante de la imagen.

#### 2. **Post-procesamiento:**
```python
x = backbone.output  # [batch, 1536]
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
# Salida: Vector de 512 dimensiones
```
- Reducción de dimensionalidad y regularización del vector de features extraído de la imagen mediante capas densas con normalización y dropout.
- El resultado es un vector de 512 dimensiones que representa la imagen de entrada.

#### 3. **Estrategia de fine-tuning**
- **Fase 1:** Solo se entrena la capa superior, el backbone de EfficientNetB3 se mantiene congelado para evitar sobreajuste inicial.
- **Fase 2:** Se descongelan y entrenan las últimas 30 capas del modelo pre-entrenado a un _learning rate_ bajo, permitiendo una adaptación fina a la tarea específica sin perder los patrones generales aprendidos.

---

### Resumen General

La selección de código describe cómo:
- Convertir manuscritos a un grafo estructurado, con nodos (keypoints) y aristas (conexiones y su geometría).
- Extraer y documentar las características que describen cada elemento (nodo y arista) para el aprendizaje automático.
- Preparar estos datos para modelos de GNN, combinando luego esta información con una rama CNN (EfficientNetB3) pre-entrenada y ajustada para el análisis multimodal de imágenes y grafos.

Todo este proceso está orientado a capturar tanto la información visual (pixel-level) como la estructural (grafo-level) de la escritura, mejorando el poder del modelo para tareas de diagnóstico o análisis automatizado de la disgrafía.

**Arquitectura:**

```python
class GraphEncoder(nn.Module):
    # Capa 1
    SAGEConv(5, 128)  # node_features → hidden_dim
    BatchNorm1d(128)
    ReLU + Dropout(0.3)
    
    # Capa 2
    SAGEConv(128, 128)
    BatchNorm1d(128)
    ReLU + Dropout(0.3)
    
    # Capa 3
    SAGEConv(128, 128)
    BatchNorm1d(128)
    ReLU
    
    # Global Pooling
    global_mean_pool(x, batch)  # [batch, 128]
    
    # FC Layers
    Linear(128, 512) + ReLU + Dropout(0.3)
    Linear(512, 512)
    # Output: 512-dimensional GNN features
```

**Justificación de GraphSAGE:**
- Sampling and Aggregating: Maneja grafos de tamaño variable (diferentes longitudes de texto)
- Agregación por media: Invariante a orden de vecinos
- Inductivo: Puede generalizar a grafos no vistos durante entrenamiento
- Computacionalmente eficiente

**Global Pooling:**

Agregamos información de todos los nodos mediante media para obtener representación de nivel de grafo (requerido para clasificación de muestra completa).

#### 3.5.3 Fusion Module

**Arquitectura:**

```python
# Inputs
cnn_features: [batch, 512]
gnn_features: [batch, 512]

# Concatenación
combined = Concatenate([cnn_features, gnn_features])  # [batch, 1024]

# Capas densas
x = Dense(256, activation='relu')(combined)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)

x = Dense(128, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

# Output
output = Dense(3, activation='softmax')(x)  # [batch, 3]
# Clases: [Normal, Leve, Severa]
```

**Parámetros totales del sistema:**
- EfficientNetB3: ~12M (mayoría congelados inicialmente)
- GraphEncoder: ~0.5M
- Fusion: ~0.3M
- **Total entrenables (Fase 2): ~3M**

### 3.6 Función de Pérdida y Optimización

**Función de pérdida: Weighted Categorical Cross-Entropy**

```
Loss = -Σ_{i=1}^{3} w_i * y_i * log(ŷ_i)

Donde:
- w_i: peso de clase i
- y_i: etiqueta verdadera (one-hot)
- ŷ_i: probabilidad predicha
```

**Pesos de clase (inversamente proporcionales a frecuencia):**

Asumiendo distribución típica en población:
- Normal: 75% → peso = 1.0 (referencia)
- Leve: 15% → peso = 5.0
- Severa: 10% → peso = 7.5

Justificación: Penalizar más errores en clases minoritarias, especialmente Severa donde falsos negativos tienen mayor costo clínico.

**Optimizador: Adam**

```python
optimizer = tf.keras.optimizers.Adam(
    learning_rate=1e-4,  # Fase 1
    # learning_rate=1e-5  # Fase 2 (fine-tuning)
    beta_1=0.9,
    beta_2=0.999
)
```

**Learning Rate Schedule:**

```python
ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,  # Reducir a la mitad
    patience=3,  # Esperar 3 épocas sin mejora