# 🌌 Cosmere Universe Master Dataset (Brandon Sanderson)

Dataset definitivo, canónico, estructurado, relacional y multidimensional del universo del **Cosmere**, compilado y normalizado a partir de los datos oficiales de Coppermind.

---

## 📁 Catálogo Completo de Archivos

### 📊 Archivo Maestro Excel
- [`Cosmere_Master_Dataset.xlsx`](file:///d:/Descargas/archive/Cosmere_Master_Dataset.xlsx) (Libro Excel con **16 hojas de cálculo** formateadas e interconectadas).

### 🧩 Archivos JSON Especializados (Para LLMs / RAG / Grafos / APIs / Frontends)
1. [`cosmere_dataset_master.json`](file:///d:/Descargas/archive/cosmere_dataset_master.json): **Dataset Maestro Global** con todas las 16 entidades y metadatos en un único archivo.
2. [`cosmere_knowledge_graph.json`](file:///d:/Descargas/archive/cosmere_knowledge_graph.json): **Grafo de Conocimiento Estructurado** en formato estándar `nodes` & `links` (compatible con D3.js, Cytoscape, NetworkX, Neo4j). Contiene **2.628 nodos** y **3.745 aristas**.
3. [`cosmere_relational_profiles.json`](file:///d:/Descargas/archive/cosmere_relational_profiles.json): **Documentos Anidados Tipo MongoDB/GraphQL** donde cada personaje tiene embebidos sus sistemas de magia, compañeros y vínculos.
4. [`cosmere_characters.json`](file:///d:/Descargas/archive/cosmere_characters.json): **Array JSON puro de los 2.108 personajes** optimizado para consumo directo desde APIs y búsqueda en frontend.

---

### 📑 Tablas CSV (Codificación UTF-8-SIG para Excel / Pandas / PowerBI / RAG / Grafos)
1. [`cosmere_characters.csv`](file:///d:/Descargas/archive/cosmere_characters.csv): **2.108 personajes** (mundo de origen, habilidades, alias, títulos, biografía canónica).
2. [`cosmere_character_magic_users.csv`](file:///d:/Descargas/archive/cosmere_character_magic_users.csv): **581 relaciones** de Personaje ↔ Sistema de Magia, rangos (*Nacido de la Bruma*, *Radiante*, *Retornado*, etc.) y esquirlas.
3. [`cosmere_companions_and_bonds.csv`](file:///d:/Descargas/archive/cosmere_companions_and_bonds.csv): **130 vínculos y compañeros** (*Spren Nahel*, *Seones*, *Sangre Nocturna*, *Kandras*, *Aviares*, *Ryshadium*...).
4. [`cosmere_books.csv`](file:///d:/Descargas/archive/cosmere_books.csv): **27 obras maestras canónicas** (novelas, novelas cortas y antologías con conteo de palabras, páginas, fecha, personajes POV y sinopsis).
5. [`cosmere_artifacts_and_weapons.csv`](file:///d:/Descargas/archive/cosmere_artifacts_and_weapons.csv): **Artefactos y armas legendarias** (*Sangre Nocturna, Brazaletes de Duelo, Hojas de Honor, Esquirlas del Amanecer/Dawnshards, Rompejuramentos, Cetro Lunar*...).
6. [`cosmere_heralds_and_unmade.csv`](file:///d:/Descargas/archive/cosmere_heralds_and_unmade.csv): **Los 10 Heraldos del Todopoderoso y los 9 Deshechos de Odium** (*Jezrien, Taln, Ishar, Nale, Ba-Ado-Mishram, Sja-anat, Nergaoul, Re-Shephir*...).
7. [`cosmere_timeline_eras.csv`](file:///d:/Descargas/archive/cosmere_timeline_eras.csv): **Cronología y Eras del Cosmere** (Desde la Era 0 Pre-Fragmentación hasta la Era 6 Space Age Sci-Fi).
8. [`cosmere_metals_chart.csv`](file:///d:/Descargas/archive/cosmere_metals_chart.csv): **Tabla de los 16 metales + metales divinos** con sus efectos exactos en Alomancia, Feruquimia y Hemalurgia.
9. [`cosmere_radiant_orders_and_surges.csv`](file:///d:/Descargas/archive/cosmere_radiant_orders_and_surges.csv): **Las 10 Órdenes de Caballeros Radiantes y las 10 Potencias** (Spren asociados, Heraldos patrones, ideales y miembros destacados).
10. [`cosmere_investiture_glossary.csv`](file:///d:/Descargas/archive/cosmere_investiture_glossary.csv): **Glosario de conceptos realmáticos** (Teoría Realmática, Red Espiritual, Conexión, Identidad, Intención, Perpendicularidades, etc.).
11. [`cosmere_planets_systems.csv`](file:///d:/Descargas/archive/cosmere_planets_systems.csv): **61 planetas y sistemas celestes** (Roshar, Scadrial, Sel, Nalthis, Taldain, etc.).
12. [`cosmere_magic_systems.csv`](file:///d:/Descargas/archive/cosmere_magic_systems.csv): **178 manifestaciones de Investidura**.
13. [`cosmere_shards.csv`](file:///d:/Descargas/archive/cosmere_shards.csv): **21 Esquirlas de Adonalsium**, recipientes y metales divinos.
14. [`cosmere_worldhoppers.csv`](file:///d:/Descargas/archive/cosmere_worldhoppers.csv): **66 viajeros interplanetarios** (Hoid, Kelsier, Vasher, Khriss, Nazh...).
15. [`cosmere_organizations.csv`](file:///d:/Descargas/archive/cosmere_organizations.csv): **105 facciones, órdenes y sociedades secretas**.
16. [`cosmere_connections_graph.csv`](file:///d:/Descargas/archive/cosmere_connections_graph.csv): **3.745 aristas/relaciones** para grafos de conocimiento o redes.
