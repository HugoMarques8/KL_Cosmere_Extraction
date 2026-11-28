# 🌌 Cosmere Universe & Brandon Sanderson Master Dataset

Dataset definitivo, canónico, estructurado, relacional y multidimensional del universo del **Cosmere** y la bibliografía completa de **Brandon Sanderson**.

Diseñado para análisis de datos, **Machine Learning**, **RAG (Retrieval-Augmented Generation)**, **Fine-Tuning de LLMs**, grafos de conocimiento y exploración literaria en **Kaggle**.

---

## 🚀 Formatos Disponibles

El dataset se distribuye en 4 formatos optimizados:

1. **`Dataset/parquet/` (Recomendado para Python/Kaggle/Polars/DuckDB):** 19 archivos Apache Parquet con compresión Snappy y tipado estricto.
2. **`Dataset/csv/` (Codificación UTF-8-SIG):** 19 tablas CSV compatibles con Pandas, Excel, R y Power BI.
3. **`Dataset/excel/`:** Libro maestro [`Cosmere_Master_Dataset.xlsx`](file:///d:/Documentos/GitHub/Dabook/Dataset/excel/Cosmere_Master_Dataset.xlsx) con todas las hojas interconectadas.
4. **`Dataset/json/`:** Datasets anidados tipo MongoDB/GraphQL y grafos de conocimiento en formato `nodes` & `links`.

---

## 📁 Catálogo Completo de Tablas y Archivos

### 📚 Bibliografía y Libros
* **[`sanderson_complete_bibliography.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/sanderson_complete_bibliography.csv)** (52 obras):
  Catálogo exhaustivo de todas las novelas, novelas cortas y antologías de Brandon Sanderson. Incluye columna **`is_cosmere` (Yes / No)**, etiquetas de género (`genres` / `tags`), mundos (`world_setting`), personajes POV, conteo de palabras y sinopsis.
* **[`cosmere_books.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_books.csv)** (52 obras):
  Tabla de libros unificada con clasificación directa del Cosmere vs No-Cosmere (*Cytoverse, Reckoners, Legión, Alcatraz, La Rueda del Tiempo, El Mago Frugal*).

### 🤖 Datasets para Inteligencia Artificial y LLMs
* **[`cosmere_qa_instruction_dataset.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_qa_instruction_dataset.csv)**:
  Pares de instrucción (`instruction`, `context`, `response`, `world`, `magic_system`) con explicaciones detalladas y razonamiento de lore para Fine-Tuning y benchmarks de modelos de lenguaje.
* **[`cosmere_character_quotes_and_dialogues.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_character_quotes_and_dialogues.csv)**:
  Citas icónicas, Ideales Radiantes jurados y momentos filosóficos clave vinculados a personajes, libros y contextos (bilingüe EN/ES).

### 👥 Personajes y Relaciones
* **[`cosmere_characters.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_characters.csv)** (2.108 personajes):
  Base canónica de todos los personajes del Cosmere (planeta de origen, especies, alias, títulos, habilidades, biografía y enlaces a Coppermind).
* **[`cosmere_character_magic_users.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_character_magic_users.csv)** (581 relaciones):
  Relaciones de Personaje ↔ Sistema de Magia, rangos (*Nacido de la Bruma*, *Radiante*, *Retornado*, etc.) y esquirlas asociadas.
* **[`cosmere_companions_and_bonds.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_companions_and_bonds.csv)** (130 vínculos):
  Vínculos y compañeros (*Spren Nahel*, *Seones*, *Sangre Nocturna*, *Kandras*, *Aviares*, *Ryshadium*...).
* **[`cosmere_worldhoppers.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_worldhoppers.csv)** (66 viajeros):
  Viajeros interplanetarios que cruzan entre mundos a través de Shadesmar (Hoid, Kelsier, Vasher, Khriss, Nazh...).
* **[`cosmere_organizations.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_organizations.csv)** (105 organizaciones):
  Facciones, órdenes y sociedades secretas (*Ghostbloods / Sangre de Espectro, Hijos de Honor, Diagrama, Diecisieteava Esquirla*...).

### 🔮 Magia, Metales, Dioses y Artefactos
* **[`cosmere_heralds_and_unmade.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_heralds_and_unmade.csv)** (19 entidades):
  Los **10 Heraldos del Todopoderoso** (Jezrien, Taln, Ishar, Nale, Ash...) y los **9 Deshechos de Odium** (Ba-Ado-Mishram, Sja-anat, Nergaoul, Re-Shephir...).
* **[`cosmere_artifacts_and_weapons.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_artifacts_and_weapons.csv)** (17 armas y reliquias):
  Artefactos legendarios (*Sangre Nocturna, Brazales de Duelo, Hojas de Honor, Esquirlas del Amanecer, Rompejuramentos, Cetro Lunar, Bombas de Ettmetal*).
* **[`cosmere_metals_chart.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_metals_chart.csv)** (22 metales):
  Tabla completa de los 16 metales base + metales divinos (*Atium, Lerasium, Harmonium, Trellium, Raysium, Tanavastium*) con efectos alománticos, feruquímicos y hemalúrgicos.
* **[`cosmere_investiture_glossary.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_investiture_glossary.csv)** (30 conceptos):
  Glosario realmático de conceptos de Investidura (*Teoría Realmática, Conexión, Identidad, Intención, Fortuna, Perpendicularidades, Composición, Anti-Investidura*).
* **[`cosmere_magic_systems.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_magic_systems.csv)** (178 sistemas):
  Manifestaciones de Investidura documentadas a lo largo de todos los mundos.
* **[`cosmere_radiant_orders_and_surges.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_radiant_orders_and_surges.csv)** (10 órdenes):
  Las 10 Órdenes de Caballeros Radiantes, sus dos Potencias asociadas, spren, heraldo patrón y filosofía.
* **[`cosmere_shards.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_shards.csv)** (21 registros):
  Esquirlas de Adonalsium, sus recipientes/portadores, planetas asociados, estado y metales divinos.
* **[`cosmere_planets_systems.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_planets_systems.csv)** (61 mundos):
  Planetas y sistemas estelares (Roshar, Scadrial, Sel, Nalthis, Taldain, Lumar, Canticle, Komashi...).
* **[`cosmere_timeline_eras.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_timeline_eras.csv)** (7 eras):
  Cronología oficial desde la Era 0 (Pre-Fragmentación en Yolen) hasta la Era Espacial (Space Age Sci-Fi).

### 🕸️ Grafos y Redes de Conocimiento
* **[`cosmere_connections_graph.parquet / .csv`](file:///d:/Documentos/GitHub/Dabook/Dataset/csv/cosmere_connections_graph.csv)** (3.745 conexiones):
  Aristas y relaciones de red entre personajes, organizaciones, mundos y sistemas de magia.
* **[`cosmere_knowledge_graph.json`](file:///d:/Documentos/GitHub/Dabook/Dataset/json/cosmere_knowledge_graph.json)**:
  Grafo de conocimiento estructurado en formato estándar `nodes` (2.628) y `links` (3.745) compatible con NetworkX, D3.js, Gephi y Neo4j.

---

## ⚡ Ejemplo Rápido de Uso en Python (Kaggle)

```python
import pandas as pd

# Cargar catálogo de libros directamente desde Parquet
books = pd.read_parquet("Dataset/parquet/sanderson_complete_bibliography.parquet")

# Filtrar solo libros del Cosmere
cosmere_books = books[books["is_cosmere"] == "Yes"]
print(f"Total obras canónicas del Cosmere: {len(cosmere_books)}")

# Filtrar libros con elementos de acción o atracos
heist_books = books[books["genres"].str.contains("Heist", case=False, na=False)]
print(heist_books[["title", "series_saga"]])

# Cargar tabla de metales y alomancia
metals = pd.read_parquet("Dataset/parquet/cosmere_metals_chart.parquet")
print(metals[["metal_name", "metal_type", "allomantic_effect"]])
```

---

## 📜 Licencia y Atribución
- **Licencia:** CC-BY-SA 4.0
- **Fuente Canónica:** Compilado a partir de los datos públicos y canónicos de [The Coppermind Wiki](https://coppermind.net/) y las obras publicadas de Brandon Sanderson (Dragonsteel Entertainment).
