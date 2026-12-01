"""Modelos de datos (Pydantic v2) para las métricas y el informe de validación."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class RiskLevel(StrEnum):
    BAJO = "bajo"
    MEDIO = "medio"
    ALTO = "alto"


class Severity(StrEnum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class AlertCategory(StrEnum):
    ESTILISTICA = "estilística"
    ESTADISTICA = "estadística"


class ValidationThresholds(BaseModel):
    """Umbrales de disparo de alertas. Todos son configurables."""

    model_config = ConfigDict(frozen=True)

    # --- Estilísticos ---
    burstiness_cv_min: float = Field(0.35, description="CV mínimo de longitud de oración.")
    simple_sentence_ratio_max: float = Field(
        0.70, description="Proporción máxima tolerada de oraciones simples."
    )
    template_run_min: int = Field(
        2, ge=2, description="Repeticiones consecutivas del mismo patrón POS inicial."
    )
    template_pos_prefix: int = Field(3, ge=1, description="Nº de tags POS iniciales por oración.")
    transition_density_max: float = Field(
        1.0, description="Conectores predecibles por cada 100 palabras."
    )
    expressive_min_words: int = Field(
        250, description="Longitud a partir de la cual se exige matiz expresivo."
    )
    min_words_for_verdict: int = Field(
        80, description="Por debajo de este tamaño el informe se marca como poco fiable."
    )

    # --- Estadísticos (modelo base Ministral 3 3B) ---
    perplexity_max: float = Field(
        8.0, description="Perplejidad global por debajo de la cual el texto es sospechoso."
    )
    segment_ppl_cv_min: float = Field(
        0.30,
        description=(
            "CV mínimo de la perplejidad entre segmentos. Solo se evalúa si la perplejidad "
            "global ya es baja: por sí sola no discrimina (el texto humano también puede ser "
            "homogéneamente impredecible)."
        ),
    )
    top10_ratio_max: float = Field(
        0.85, description="Fracción máxima de tokens en el Top-10 (GLTR)."
    )


class StylisticMetrics(BaseModel):
    """Métricas estilísticas calculadas en CPU con spaCy + regex."""

    word_count: int
    sentence_count: int
    paragraph_count: int

    # Expansión (burstiness)
    sentence_lengths: list[int]
    sentence_length_mean: float
    sentence_length_std: float
    sentence_length_cv: float

    # Diversidad sintáctica
    simple_sentence_count: int
    complex_sentence_count: int
    simple_sentence_ratio: float

    # Plantillas
    pos_templates: list[str] = Field(description="Primeros N tags POS de cada oración.")
    template_runs: list[TemplateRun]
    max_template_run: int

    # Transiciones
    transitions: dict[str, int]
    transition_count: int
    transition_density: float = Field(description="Por cada 100 palabras.")

    # Matiz estilístico
    expressive_counts: dict[str, int]
    expressive_count: int
    expressive_density: float = Field(description="Por cada 100 palabras.")


class TemplateRun(BaseModel):
    pattern: str
    start_sentence: int
    length: int


class StatisticalMetrics(BaseModel):
    """Métricas estadísticas calculadas en GPU con el modelo de lenguaje base."""

    model_id: str
    token_count: int = Field(description="Tokens del texto (incluido BOS).")
    scored_tokens: int
    window_size: int
    stride: int
    window_count: int

    perplexity: float
    mean_nll: float
    window_perplexities: list[float]
    segment_size: int
    segment_perplexities: list[float]
    segment_ppl_mean: float
    segment_ppl_std: float
    segment_ppl_cv: float

    # GLTR (acumulados) – suman: top1000 + beyond_1000 == 1
    top10_ratio: float
    top100_ratio: float
    top1000_ratio: float
    beyond_1000_ratio: float
    mean_log_rank: float

    peak_vram_bytes: int = Field(description="torch.cuda.max_memory_allocated() durante el análisis.")


class Alert(BaseModel):
    code: str
    category: AlertCategory
    severity: Severity
    weight: float
    message: str
    value: float
    threshold: float
    suggestion: str


class ValidationReport(BaseModel):
    """Informe consolidado de auditoría."""

    word_count: int
    model_id: str | None
    stylistic: StylisticMetrics
    statistical: StatisticalMetrics | None
    alerts: list[Alert]
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    verdict: str
    reliable: bool = Field(description="False si el texto es demasiado corto para concluir.")
    suggestions: list[str]
    peak_vram_bytes: int | None = Field(
        None, description="Pico de VRAM (carga + inferencia) según torch.cuda.max_memory_allocated()."
    )
    peak_vram_gb: float | None = None
    elapsed_seconds: float
    thresholds: ValidationThresholds

    @property
    def alert_codes(self) -> set[str]:
        return {a.code for a in self.alerts}


StylisticMetrics.model_rebuild()


# ---------------------------------------------------------------------------
# Detección por párrafos
# ---------------------------------------------------------------------------


class SignalScore(BaseModel):
    """Contribución de una señal a la probabilidad de IA de un fragmento."""

    name: str
    category: AlertCategory
    value: float | None = Field(description="Valor bruto de la métrica.")
    score: float = Field(ge=0.0, le=1.0, description="0 = típico humano, 1 = típico IA.")
    weight: float = Field(ge=0.0, description="Peso efectivo (peso base × fiabilidad).")
    reliability: float = Field(ge=0.0, le=1.0, description="Según el tamaño del fragmento.")


class ParagraphAnalysis(BaseModel):
    index: int = Field(description="Posición del fragmento en el documento (0-based).")
    rank: int = Field(description="1 = fragmento más sospechoso.")
    start_char: int
    end_char: int
    text: str | None = None
    word_count: int
    sentence_count: int
    token_count: int | None = None
    ai_probability: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    reasons: list[str] = Field(description="Señales que más empujan hacia IA.")
    suggestions: list[str]
    signals: list[SignalScore]


class ParagraphDetectionReport(BaseModel):
    model_id: str | None
    segmentation: str = Field(description="'paragraph' o 'paragraph+sentences' si se trocearon.")
    document_ai_probability: float = Field(ge=0.0, le=1.0)
    document_risk_level: RiskLevel
    ai_word_share: float = Field(
        ge=0.0, le=1.0, description="Fracción de palabras en fragmentos de riesgo alto."
    )
    paragraph_count: int
    word_count: int
    most_suspicious: list[int] = Field(description="Índices de los fragmentos más sospechosos.")
    paragraphs: list[ParagraphAnalysis] = Field(description="En orden del documento.")
    peak_vram_gb: float | None = None
    elapsed_seconds: float
    disclaimer: str
