"""Mapa de probabilidad de IA por párrafo (o fragmento).

Cada señal se convierte en una puntuación continua en [0, 1] mediante una rampa
lineal entre un ancla «típico humano» y otra «típico IA», calibradas con
Ministral 3 3B Base en 4-bit. Las señales se ponderan por un peso base y por su
fiabilidad, que depende del tamaño del fragmento (p. ej. el CV de longitud de
oración no significa nada con una sola oración).

La «probabilidad» resultante es una puntuación heurística, no una probabilidad
calibrada estadísticamente.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from threading import Lock

from .models import (
    AlertCategory,
    ParagraphAnalysis,
    ParagraphDetectionReport,
    RiskLevel,
    SignalScore,
    StylisticMetrics,
)
from .statistical_analyzer import SegmentStats
from .validator import SUGGESTIONS, AITextValidator

DISCLAIMER = (
    "Puntuaciones heurísticas (no probabilidades calibradas) basadas en estilo y en la "
    "previsibilidad del texto para un modelo de lenguaje. No prueban autoría: úsalas como "
    "guía para revisar y reescribir, no como veredicto."
)

_STY = AlertCategory.ESTILISTICA
_STAT = AlertCategory.ESTADISTICA


@dataclass(frozen=True)
class SignalSpec:
    name: str
    category: AlertCategory
    weight: float
    human: float  # valor típico humano  → puntuación 0
    ai: float  # valor típico de IA → puntuación 1
    suggestion_code: str
    label: str
    log_scale: bool = False


SIGNALS: tuple[SignalSpec, ...] = (
    SignalSpec("burstiness_cv", _STY, 0.12, 0.60, 0.20, "low_burstiness",
               "longitud de oración uniforme (CV={v:.2f})"),
    SignalSpec("simple_sentence_ratio", _STY, 0.08, 0.40, 0.95, "low_syntactic_diversity",
               "{v:.0%} de oraciones simples"),
    SignalSpec("template_ratio", _STY, 0.06, 0.0, 0.5, "template_construction",
               "{v:.0%} de oraciones con arranque sintáctico repetido"),
    SignalSpec("transition_density", _STY, 0.12, 0.0, 4.0, "predictable_transitions",
               "conectores predecibles ({v:.1f}/100 palabras)"),
    SignalSpec("expressive_density", _STY, 0.07, 3.0, 0.0, "no_expressive_nuance",
               "sin matiz expresivo ({v:.1f} signos/100 palabras)"),
    SignalSpec("perplexity", _STAT, 0.25, 12.0, 5.0, "low_perplexity",
               "perplejidad baja ({v:.1f})", log_scale=True),
    SignalSpec("top10_ratio", _STAT, 0.10, 0.78, 0.92, "high_top10_ratio",
               "{v:.0%} de tokens en el Top-10 del modelo"),
    SignalSpec("mean_log_rank", _STAT, 0.20, 1.25, 0.65, "low_perplexity",
               "rango medio de token muy bajo (log-rank={v:.2f})"),
)


def _ramp(value: float, spec: SignalSpec) -> float:
    lo, hi, v = spec.human, spec.ai, value
    if spec.log_scale:
        lo, hi, v = math.log(lo), math.log(hi), math.log(max(v, 1e-6))
    return min(max((v - lo) / (hi - lo), 0.0), 1.0)


def _risk(p: float) -> RiskLevel:
    if p >= 0.6:
        return RiskLevel.ALTO
    if p >= 0.3:
        return RiskLevel.MEDIO
    return RiskLevel.BAJO


def score_signals(
    sty: StylisticMetrics, stat: SegmentStats | None
) -> tuple[float, list[SignalScore]]:
    """Combina las señales de un fragmento en una puntuación 0-1."""
    n_sent, words = sty.sentence_count, sty.word_count
    in_runs = sum(r.length for r in sty.template_runs)
    multi_sentence = 1.0 if n_sent >= 4 else {3: 0.7, 2: 0.3}.get(n_sent, 0.0)

    raw: dict[str, tuple[float | None, float]] = {  # nombre → (valor, fiabilidad)
        "burstiness_cv": (sty.sentence_length_cv, multi_sentence),
        "simple_sentence_ratio": (sty.simple_sentence_ratio, min(1.0, n_sent / 4)),
        "template_ratio": (in_runs / n_sent if n_sent else 0.0, multi_sentence),
        "transition_density": (sty.transition_density, min(1.0, words / 40)),
        "expressive_density": (sty.expressive_density, min(1.0, words / 120)),
    }
    if stat is not None and stat.tokens > 0:
        r_tok = min(1.0, stat.tokens / 40)
        raw |= {
            "perplexity": (stat.perplexity, r_tok),
            "top10_ratio": (stat.top10_ratio, r_tok),
            "mean_log_rank": (stat.mean_log_rank, r_tok),
        }

    signals: list[SignalScore] = []
    num = den = 0.0
    for spec in SIGNALS:
        if spec.name not in raw:
            continue
        value, reliability = raw[spec.name]
        score = _ramp(value, spec) if value is not None else 0.0
        w = spec.weight * reliability
        num += w * score
        den += w
        signals.append(
            SignalScore(
                name=spec.name,
                category=spec.category,
                value=round(value, 4) if value is not None else None,
                score=round(score, 4),
                weight=round(w, 4),
                reliability=round(reliability, 4),
            )
        )
    return (num / den if den else 0.0), signals


def _explain(signals: list[SignalScore]) -> tuple[list[str], list[str]]:
    specs = {s.name: s for s in SIGNALS}
    strong = sorted(
        (s for s in signals if s.score >= 0.5 and s.weight > 0),
        key=lambda s: -(s.score * s.weight),
    )
    reasons = [specs[s.name].label.format(v=s.value or 0.0) for s in strong]
    suggestions = list(dict.fromkeys(SUGGESTIONS[specs[s.name].suggestion_code] for s in strong))
    return reasons, suggestions


# ---------------------------------------------------------------------------
# Segmentación
# ---------------------------------------------------------------------------

_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n\s*")
_NEWLINE_RE = re.compile(r"\n\s*")


def _strip_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    chunk = text[start:end]
    if not chunk.strip():
        return None
    return start + (len(chunk) - len(chunk.lstrip())), end - (len(chunk) - len(chunk.rstrip()))


def split_paragraphs(text: str) -> list[tuple[int, int]]:
    """Spans ``(inicio, fin)`` de párrafos separados por línea en blanco.

    Si no hay líneas en blanco pero sí saltos simples, se usan éstos.
    """
    for sep in (_BLANK_LINE_RE, _NEWLINE_RE):
        spans: list[tuple[int, int]] = []
        pos = 0
        for m in sep.finditer(text):
            if (s := _strip_span(text, pos, m.start())) is not None:
                spans.append(s)
            pos = m.end()
        if (s := _strip_span(text, pos, len(text))) is not None:
            spans.append(s)
        if len(spans) > 1:
            return spans
    return spans


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class ParagraphDetector:
    """Calcula la probabilidad heurística de IA de cada párrafo.

    Reutiliza los analizadores (y el modelo cargado) de un `AITextValidator`.
    Las llamadas se serializan con un lock porque comparten la GPU.
    """

    def __init__(
        self,
        validator: AITextValidator | None = None,
        max_paragraph_words: int = 220,
        chunk_words: int = 120,
    ) -> None:
        self.validator = validator or AITextValidator()
        self.max_paragraph_words = max_paragraph_words
        self.chunk_words = chunk_words
        self._lock = Lock()

    def _segments(self, text: str) -> tuple[list[tuple[int, int]], bool]:
        """Párrafos; los demasiado largos se trocean por oraciones completas."""
        nlp = self.validator.stylistic.nlp
        spans: list[tuple[int, int]] = []
        split_any = False
        for start, end in split_paragraphs(text):
            if len(text[start:end].split()) <= self.max_paragraph_words:
                spans.append((start, end))
                continue
            split_any = True
            doc = nlp(text[start:end])
            chunk_start: int | None = None
            words = 0
            for sent in doc.sents:
                if chunk_start is None:
                    chunk_start = start + sent.start_char
                words += len(sent.text.split())
                if words >= self.chunk_words:
                    spans.append((chunk_start, start + sent.end_char))
                    chunk_start, words = None, 0
            if chunk_start is not None:
                # Un resto muy corto se une al fragmento anterior.
                if spans and words < self.chunk_words // 3 and spans[-1][0] >= start:
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((chunk_start, end))
        return spans, split_any

    def detect(
        self,
        text: str,
        include_text: bool = True,
        top_n: int = 3,
        use_statistical: bool | None = None,
    ) -> ParagraphDetectionReport:
        if not text.strip():
            raise ValueError("El texto está vacío.")
        use_stat = self.validator.use_statistical if use_statistical is None else use_statistical
        t0 = time.perf_counter()

        with self._lock:
            spans, split_any = self._segments(text)
            segments = [text[s:e] for s, e in spans]
            analyzer = self.validator.stylistic
            sty_doc = analyzer.analyze(text)
            sty_parts = [analyzer.analyze(seg) for seg in segments]

            stat_parts: list[SegmentStats | None] = [None] * len(segments)
            doc_stat: SegmentStats | None = None
            peak_gb: float | None = None
            if use_stat:
                stat_an = self.validator.statistical
                gaps = [""] + [text[spans[i - 1][1] : spans[i][0]] for i in range(1, len(spans))]
                metrics, parts = stat_an.analyze_segments(segments, gaps)
                stat_parts = list(parts)
                doc_stat = SegmentStats(
                    tokens=metrics.scored_tokens,
                    perplexity=metrics.perplexity,
                    top10_ratio=metrics.top10_ratio,
                    top100_ratio=metrics.top100_ratio,
                    top1000_ratio=metrics.top1000_ratio,
                    mean_log_rank=metrics.mean_log_rank,
                )
                peak = max(metrics.peak_vram_bytes, stat_an.load_peak_vram_bytes)
                peak_gb = round(peak / 1024**3, 3)

        doc_prob, _ = score_signals(sty_doc, doc_stat)

        paragraphs: list[ParagraphAnalysis] = []
        for i, ((start, end), sty, stat) in enumerate(zip(spans, sty_parts, stat_parts)):
            prob, signals = score_signals(sty, stat)
            reasons, suggestions = _explain(signals)
            paragraphs.append(
                ParagraphAnalysis(
                    index=i,
                    rank=0,
                    start_char=start,
                    end_char=end,
                    text=text[start:end] if include_text else None,
                    word_count=sty.word_count,
                    sentence_count=sty.sentence_count,
                    token_count=stat.tokens if stat else None,
                    ai_probability=round(prob, 4),
                    risk_level=_risk(prob),
                    reasons=reasons,
                    suggestions=suggestions,
                    signals=signals,
                )
            )

        order = sorted(paragraphs, key=lambda p: -p.ai_probability)
        for rank, p in enumerate(order, start=1):
            p.rank = rank
        most = [p.index for p in order if p.risk_level is not RiskLevel.BAJO][:top_n]
        total_words = sum(p.word_count for p in paragraphs) or 1
        ai_words = sum(p.word_count for p in paragraphs if p.risk_level is RiskLevel.ALTO)

        return ParagraphDetectionReport(
            model_id=self.validator.model_id if use_stat else None,
            segmentation="paragraph+sentences" if split_any else "paragraph",
            document_ai_probability=round(doc_prob, 4),
            document_risk_level=_risk(doc_prob),
            ai_word_share=round(ai_words / total_words, 4),
            paragraph_count=len(paragraphs),
            word_count=sty_doc.word_count,
            most_suspicious=most,
            paragraphs=paragraphs,
            peak_vram_gb=peak_gb,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            disclaimer=DISCLAIMER,
        )
