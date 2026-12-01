# ai-text-validator

Auditoría de señales de texto generado por IA en español. Combina:

- **Análisis estilístico (CPU, spaCy `es_core_news_md` + regex):** burstiness (CV de longitud
  de oración), diversidad sintáctica (simples vs. compuestas/complejas), construcción con
  plantillas (3 primeros tags POS repetidos en oraciones consecutivas), conectores predecibles
  y densidad de signos expresivos.
- **Análisis estadístico (GPU, `mistralai/Ministral-3-3B-Base-2512` en 4-bit NF4):**
  perplejidad global, por ventana y por segmento, y rangos GLTR (Top-10/100/1000/>1000)
  calculados de forma vectorizada.

## Instalación

```bash
uv sync          # torch cu128, transformers 5, bitsandbytes, spaCy + es_core_news_md
```

El modelo (~8 GB en BF16) se descarga desde Hugging Face en la primera ejecución y se
cuantiza al vuelo a NF4 (≈2.7 GB de VRAM).

## Uso

```bash
uv run validate-text --file ensayo.txt
uv run validate-text --text "..." --json
uv run validate-text --file ensayo.txt --model unsloth/Ministral-3-3B-Base-2512-bnb-4bit
uv run validate-text --file ensayo.txt --stylistic-only   # sin GPU
cat ensayo.txt | uv run validate-text
```

```python
from ai_text_validator import AITextValidator

validator = AITextValidator()          # el modelo se carga una vez y se reutiliza
report = validator.validate(texto)
print(report.risk_level, report.verdict, report.peak_vram_gb)
```

## Servidor MCP (stdio)

```bash
uv run ai-text-mcp                      # stdio (por defecto); precarga el modelo en segundo plano
uv run ai-text-mcp --stylistic-only     # sin GPU
uv run ai-text-mcp --transport streamable-http --port 8765
```

Registro en Claude Code:

```bash
claude mcp add ai-text-validator -- uv run --directory /ruta/al/proyecto ai-text-mcp
```

O en cualquier cliente MCP (`mcpServers` en JSON):

```json
{
  "mcpServers": {
    "ai-text-validator": {
      "command": "uv",
      "args": ["run", "--directory", "/ruta/al/proyecto", "ai-text-mcp"]
    }
  }
}
```

Tools (todas con salida JSON estructurada):

| Tool | Devuelve |
|---|---|
| `detect_ai_paragraphs(text \| file_path, include_text, top_n, stylistic_only)` | Cada párrafo con `ai_probability` (0-1), `risk_level`, `rank`, offsets `start_char`/`end_char`, `reasons`, `suggestions` y desglose de `signals`; además `most_suspicious`, `document_ai_probability` y `ai_word_share`. |
| `validate_text(text \| file_path)` | El `ValidationReport` global. |
| `server_status()` | Modelo cargado, GPU y VRAM. |

El modelo se ejecuta una sola vez sobre el documento completo: cada párrafo se
puntúa con el contexto de los anteriores y las métricas se agregan por párrafo con
`scatter_add_`. Los párrafos de más de 220 palabras (o un texto sin saltos de línea)
se trocean por oraciones en fragmentos de ~120 palabras.

`ai_probability` es una **puntuación heurística**: cada señal se lleva a [0, 1] con
una rampa entre un valor típico humano y uno típico de IA (calibrados con Ministral 3
3B), y se pondera por su fiabilidad según el tamaño del párrafo. No es una
probabilidad calibrada estadísticamente.

## Diseño

| Módulo | Función |
|---|---|
| `models.py` | Modelos Pydantic v2: umbrales, métricas, alertas e informe. |
| `stylistic_analyzer.py` | Métricas estilísticas en CPU. |
| `statistical_analyzer.py` | Carga 4-bit (`Mistral3ForConditionalGeneration` → `AutoModelForImageTextToText` → `AutoModelForCausalLM`), ventana deslizante de 512 tokens con 128 de contexto solapado, PPL y GLTR. Solo se pasan `input_ids`/`attention_mask`, así que el encoder de visión no se ejecuta. |
| `validator.py` | `AITextValidator`: orquesta, pondera alertas, calcula riesgo y pico de VRAM. |
| `cli.py` | CLI `validate-text`. |
| `paragraph_detector.py` | Segmentación y puntuación 0-1 por párrafo. |
| `mcp_server.py` | Servidor MCP `ai-text-mcp` (stdio / streamable-http). |

La puntuación de riesgo es la suma de los pesos de las alertas disparadas sobre el total
disponible (`bajo` < 0.30 ≤ `medio` < 0.60 ≤ `alto`). Todos los umbrales están en
`ValidationThresholds` y pueden ajustarse.

**Limitaciones:** son heurísticas, no una prueba de autoría. Textos muy formales o técnicos
escritos por personas pueden disparar alertas, y un texto de IA reescrito puede no hacerlo.
Úsalo como apoyo a una revisión humana.

## Tests

```bash
uv run pytest -v            # los tests de GPU se omiten si no hay CUDA
```
