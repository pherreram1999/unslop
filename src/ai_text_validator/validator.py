"""Orquestador: ejecuta ambos analizadores y consolida el `ValidationReport`."""

from __future__ import annotations

import time

from .models import (
    Alert,
    AlertCategory,
    RiskLevel,
    Severity,
    StatisticalMetrics,
    StylisticMetrics,
    ValidationReport,
    ValidationThresholds,
)
from .statistical_analyzer import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_ID,
    DEFAULT_STRIDE,
    StatisticalAnalyzer,
)
from .stylistic_analyzer import StylisticAnalyzer

#: Peso de cada señal en la puntuación de riesgo (suman 1.0).
WEIGHTS: dict[str, float] = {
    "low_burstiness": 0.15,
    "low_syntactic_diversity": 0.10,
    "template_construction": 0.10,
    "predictable_transitions": 0.15,
    "no_expressive_nuance": 0.10,
    "low_perplexity": 0.20,
    "uniform_perplexity": 0.05,
    "high_top10_ratio": 0.15,
}
_STATISTICAL_CODES = {"low_perplexity", "uniform_perplexity", "high_top10_ratio"}

SUGGESTIONS: dict[str, str] = {
    "low_burstiness": (
        "Alterna oraciones muy cortas (3-6 palabras) con otras largas y subordinadas; "
        "rompe la cadencia uniforme."
    ),
    "low_syntactic_diversity": (
        "Combina ideas en oraciones compuestas o complejas (porque, aunque, mientras, que...) "
        "en lugar de encadenar sujeto-verbo-objeto."
    ),
    "template_construction": (
        "Varía el arranque de las oraciones: empieza con un complemento, una pregunta, "
        "un verbo o una cita en vez de repetir la misma estructura."
    ),
    "predictable_transitions": (
        "Elimina conectores de manual (además, asimismo, en conclusión...) o sustitúyelos "
        "por transiciones implícitas basadas en el contenido."
    ),
    "no_expressive_nuance": (
        "Introduce matiz: preguntas retóricas, incisos entre rayas o paréntesis, "
        "punto y coma o alguna exclamación donde tenga sentido."
    ),
    "low_perplexity": (
        "Sustituye frases hechas y vocabulario genérico por términos concretos, ejemplos "
        "propios, datos o giros personales menos previsibles."
    ),
    "uniform_perplexity": (
        "Introduce pasajes con densidad informativa distinta (anécdotas, detalles técnicos, "
        "opiniones) para romper la previsibilidad homogénea."
    ),
    "high_top10_ratio": (
        "Reemplaza las palabras más obvias en cada contexto por sinónimos precisos o "
        "expresiones idiomáticas; reduce el relleno."
    ),
}


def _severity(ratio: float) -> Severity:
    """Severidad según cuánto se excede el umbral (ratio ≥ 1 = superado)."""
    if ratio >= 2.0:
        return Severity.ALTA
    if ratio >= 1.3:
        return Severity.MEDIA
    return Severity.BAJA


def _alert(
    code: str, category: AlertCategory, message: str, value: float, threshold: float, ratio: float
) -> Alert:
    return Alert(
        code=code,
        category=category,
        severity=_severity(ratio),
        weight=WEIGHTS[code],
        message=message,
        value=round(value, 4),
        threshold=threshold,
        suggestion=SUGGESTIONS[code],
    )


def stylistic_alerts(m: StylisticMetrics, th: ValidationThresholds) -> list[Alert]:
    cat = AlertCategory.ESTILISTICA
    alerts: list[Alert] = []
    if m.sentence_count >= 3 and m.sentence_length_cv < th.burstiness_cv_min:
        alerts.append(
            _alert(
                "low_burstiness", cat,
                f"Longitud de oración demasiado uniforme (CV={m.sentence_length_cv:.2f}, "
                f"μ={m.sentence_length_mean:.1f}, σ={m.sentence_length_std:.1f}).",
                m.sentence_length_cv, th.burstiness_cv_min,
                th.burstiness_cv_min / max(m.sentence_length_cv, 1e-6),
            )
        )
    if m.sentence_count >= 3 and m.simple_sentence_ratio > th.simple_sentence_ratio_max:
        alerts.append(
            _alert(
                "low_syntactic_diversity", cat,
                f"{m.simple_sentence_ratio:.0%} de oraciones simples "
                f"({m.simple_sentence_count}/{m.sentence_count}).",
                m.simple_sentence_ratio, th.simple_sentence_ratio_max,
                # 70% → 1.0; 100% → ~2.0
                1.0 + (m.simple_sentence_ratio - th.simple_sentence_ratio_max)
                / max(1.0 - th.simple_sentence_ratio_max, 1e-6),
            )
        )
    if m.template_runs:
        worst = max(m.template_runs, key=lambda r: r.length)
        alerts.append(
            _alert(
                "template_construction", cat,
                f"{len(m.template_runs)} secuencia(s) de oraciones consecutivas con el mismo "
                f"arranque POS; la más larga: «{worst.pattern}» ×{worst.length} "
                f"(desde la oración {worst.start_sentence + 1}).",
                m.max_template_run, th.template_run_min,
                len(m.template_runs) * m.max_template_run / th.template_run_min / 2,
            )
        )
    if m.transition_density > th.transition_density_max:
        top = ", ".join(f"{k} ×{v}" for k, v in sorted(m.transitions.items(), key=lambda x: -x[1]))
        alerts.append(
            _alert(
                "predictable_transitions", cat,
                f"{m.transition_count} conectores predecibles al inicio de oración "
                f"({m.transition_density:.2f}/100 palabras): {top}.",
                m.transition_density, th.transition_density_max,
                m.transition_density / th.transition_density_max,
            )
        )
    if m.word_count > th.expressive_min_words and m.expressive_count == 0:
        alerts.append(
            _alert(
                "no_expressive_nuance", cat,
                f"Ningún signo expresivo (? ! — ( ) ;) en {m.word_count} palabras.",
                0.0, 0.0, 1.5,
            )
        )
    return alerts


def statistical_alerts(m: StatisticalMetrics, th: ValidationThresholds) -> list[Alert]:
    cat = AlertCategory.ESTADISTICA
    alerts: list[Alert] = []
    if m.perplexity < th.perplexity_max:
        alerts.append(
            _alert(
                "low_perplexity", cat,
                f"Perplejidad muy baja ({m.perplexity:.2f} < {th.perplexity_max}): "
                "el modelo predice el texto con demasiada facilidad.",
                m.perplexity, th.perplexity_max, th.perplexity_max / max(m.perplexity, 1e-6),
            )
        )
    if (
        len(m.segment_perplexities) >= 3
        and m.perplexity < th.perplexity_max
        and m.segment_ppl_cv < th.segment_ppl_cv_min
    ):
        alerts.append(
            _alert(
                "uniform_perplexity", cat,
                f"Perplejidad homogénea entre segmentos de {m.segment_size} tokens "
                f"(CV={m.segment_ppl_cv:.2f}).",
                m.segment_ppl_cv, th.segment_ppl_cv_min,
                th.segment_ppl_cv_min / max(m.segment_ppl_cv, 1e-6),
            )
        )
    if m.top10_ratio > th.top10_ratio_max:
        alerts.append(
            _alert(
                "high_top10_ratio", cat,
                f"{m.top10_ratio:.0%} de los tokens están en el Top-10 del modelo "
                f"(Top-100: {m.top100_ratio:.0%}, >1000: {m.beyond_1000_ratio:.1%}).",
                m.top10_ratio, th.top10_ratio_max,
                1.0 + (m.top10_ratio - th.top10_ratio_max) / max(1.0 - th.top10_ratio_max, 1e-6),
            )
        )
    return alerts


def risk_from_alerts(alerts: list[Alert], statistical_available: bool) -> tuple[float, RiskLevel]:
    available = sum(
        w for code, w in WEIGHTS.items() if statistical_available or code not in _STATISTICAL_CODES
    )
    score = min(sum(a.weight for a in alerts) / available, 1.0)
    if score >= 0.6:
        return score, RiskLevel.ALTO
    if score >= 0.3:
        return score, RiskLevel.MEDIO
    return score, RiskLevel.BAJO


_VERDICTS: dict[RiskLevel, str] = {
    RiskLevel.BAJO: "Sin señales relevantes: el texto parece de autoría humana.",
    RiskLevel.MEDIO: "Señales mixtas: se recomienda revisión y reescritura parcial.",
    RiskLevel.ALTO: "Alta probabilidad de texto generado (o fuertemente asistido) por IA.",
}


class AITextValidator:
    """Ejecuta los analizadores reutilizando modelos ya cargados en memoria.

    El modelo de lenguaje se carga de forma perezosa en el primer `validate()` y
    se cachea a nivel de proceso, de modo que varias instancias lo comparten.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        thresholds: ValidationThresholds | None = None,
        use_statistical: bool = True,
        max_length: int = DEFAULT_MAX_LENGTH,
        stride: int = DEFAULT_STRIDE,
    ) -> None:
        self.model_id = model_id
        self.thresholds = thresholds or ValidationThresholds()
        self.use_statistical = use_statistical
        self.max_length = max_length
        self.stride = stride
        self.stylistic = StylisticAnalyzer(self.thresholds)
        self._statistical: StatisticalAnalyzer | None = None

    @property
    def statistical(self) -> StatisticalAnalyzer:
        if self._statistical is None:
            self._statistical = StatisticalAnalyzer(self.model_id, self.max_length, self.stride)
        return self._statistical

    def validate(self, text: str) -> ValidationReport:
        if not text.strip():
            raise ValueError("El texto está vacío.")
        t0 = time.perf_counter()
        th = self.thresholds

        sty = self.stylistic.analyze(text)
        alerts = stylistic_alerts(sty, th)

        stat: StatisticalMetrics | None = None
        peak: int | None = None
        if self.use_statistical:
            analyzer = self.statistical
            stat = analyzer.analyze(text)
            alerts += statistical_alerts(stat, th)
            peak = max(stat.peak_vram_bytes, analyzer.load_peak_vram_bytes)

        alerts.sort(key=lambda a: -a.weight)
        score, level = risk_from_alerts(alerts, stat is not None)
        reliable = sty.word_count >= th.min_words_for_verdict
        verdict = _VERDICTS[level]
        if not reliable:
            verdict += f" (Poco fiable: solo {sty.word_count} palabras.)"

        return ValidationReport(
            word_count=sty.word_count,
            model_id=self.model_id if stat else None,
            stylistic=sty,
            statistical=stat,
            alerts=alerts,
            risk_score=round(score, 4),
            risk_level=level,
            verdict=verdict,
            reliable=reliable,
            suggestions=[a.suggestion for a in alerts],
            peak_vram_bytes=peak,
            peak_vram_gb=round(peak / 1024**3, 3) if peak is not None else None,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            thresholds=th,
        )
