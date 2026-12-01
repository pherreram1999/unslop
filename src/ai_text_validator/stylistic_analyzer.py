"""Análisis estilístico en CPU (spaCy + regex)."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .models import StylisticMetrics, TemplateRun, ValidationThresholds

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Span

DEFAULT_SPACY_MODEL = "es_core_news_md"

#: Conectores sobreutilizados por los LLM al inicio de oración o párrafo.
PREDICTABLE_TRANSITIONS: tuple[str, ...] = (
    "adicionalmente",
    "además",
    "en conclusión",
    "por otro lado",
    "cabe destacar",
    "en resumen",
    "asimismo",
    "por consiguiente",
)

#: Signos que aportan matiz expresivo (preguntas, exclamaciones, incisos, pausas).
EXPRESSIVE_MARKS: tuple[str, ...] = ("?", "!", "—", "(", ")", ";")

_EXPRESSIVE_RE = re.compile("[" + re.escape("".join(EXPRESSIVE_MARKS)) + "]")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def _transition_regex(transitions: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(t) for t in sorted(transitions, key=len, reverse=True))
    # Saltamos comillas, rayas, ¿, ¡ u otros signos iniciales.
    return re.compile(rf"^[\W_]*({alternatives})(?!\w)", re.IGNORECASE)


@lru_cache(maxsize=4)
def load_spacy(model_name: str = DEFAULT_SPACY_MODEL) -> Language:
    """Carga (una sola vez por proceso) el pipeline de spaCy."""
    import spacy

    return spacy.load(model_name, disable=["ner", "lemmatizer"])


def _words(sent: Span) -> list[str]:
    return [t.text for t in sent if not (t.is_punct or t.is_space)]


def is_complex_sentence(sent: Span) -> bool:
    """Oración compuesta/compleja: ≥2 verbos conjugados, o subordinante + verbo conjugado.

    Se cuentan como conjugados los `VERB`/`AUX` con `VerbForm=Fin`; así en
    perífrasis («ha comido») solo cuenta el auxiliar. Una coordinante (`CCONJ`)
    solo implica composición si une cláusulas, lo que ya refleja el recuento de
    verbos conjugados.
    """
    finite = sum(
        1 for t in sent if t.pos_ in ("VERB", "AUX") and "Fin" in t.morph.get("VerbForm")
    )
    if finite >= 2:  # coordinadas (CCONJ), yuxtapuestas o subordinadas con verbo propio
        return True
    has_sconj = any(t.pos_ == "SCONJ" for t in sent)
    return has_sconj and finite >= 1


def _template_runs(templates: list[str], min_run: int) -> list[TemplateRun]:
    runs: list[TemplateRun] = []
    i = 0
    while i < len(templates):
        j = i
        while j + 1 < len(templates) and templates[j + 1] == templates[i]:
            j += 1
        length = j - i + 1
        if length >= min_run and templates[i]:
            runs.append(TemplateRun(pattern=templates[i], start_sentence=i, length=length))
        i = j + 1
    return runs


class StylisticAnalyzer:
    """Calcula métricas de expansión, sintaxis, plantillas, transiciones y matiz."""

    def __init__(
        self,
        thresholds: ValidationThresholds | None = None,
        spacy_model: str = DEFAULT_SPACY_MODEL,
        transitions: tuple[str, ...] = PREDICTABLE_TRANSITIONS,
    ) -> None:
        self.thresholds = thresholds or ValidationThresholds()
        self.nlp = load_spacy(spacy_model)
        self.transitions = transitions
        self._transition_re = _transition_regex(transitions)

    def analyze(self, text: str) -> StylisticMetrics:
        th = self.thresholds
        doc = self.nlp(text)
        sentences = [s for s in doc.sents if _words(s)]

        # --- Expansión ---
        lengths = np.array([len(_words(s)) for s in sentences], dtype=np.float64)
        word_count = int(lengths.sum())
        mean = float(lengths.mean()) if lengths.size else 0.0
        std = float(lengths.std()) if lengths.size else 0.0
        cv = std / mean if mean else 0.0

        # --- Diversidad sintáctica ---
        complex_flags = [is_complex_sentence(s) for s in sentences]
        n_complex = sum(complex_flags)
        n_simple = len(sentences) - n_complex
        simple_ratio = n_simple / len(sentences) if sentences else 0.0

        # --- Plantillas ---
        templates = [
            " ".join([t.pos_ for t in s if not (t.is_punct or t.is_space)][: th.template_pos_prefix])
            for s in sentences
        ]
        runs = _template_runs(templates, th.template_run_min)
        max_run = max((r.length for r in runs), default=1 if templates else 0)

        # --- Transiciones (inicio de oración; todo inicio de párrafo lo es también) ---
        found: Counter[str] = Counter()
        for s in sentences:
            if m := self._transition_re.match(s.text):
                found[m.group(1).lower()] += 1
        n_trans = sum(found.values())
        per100 = 100.0 / word_count if word_count else 0.0

        # --- Matiz estilístico ---
        marks = Counter(_EXPRESSIVE_RE.findall(text))
        n_marks = sum(marks.values())

        paragraphs = [p for p in _PARAGRAPH_RE.split(text) if p.strip()]

        return StylisticMetrics(
            word_count=word_count,
            sentence_count=len(sentences),
            paragraph_count=len(paragraphs),
            sentence_lengths=[int(x) for x in lengths],
            sentence_length_mean=round(mean, 4),
            sentence_length_std=round(std, 4),
            sentence_length_cv=round(cv, 4),
            simple_sentence_count=n_simple,
            complex_sentence_count=n_complex,
            simple_sentence_ratio=round(simple_ratio, 4),
            pos_templates=templates,
            template_runs=runs,
            max_template_run=max_run,
            transitions=dict(found),
            transition_count=n_trans,
            transition_density=round(n_trans * per100, 4),
            expressive_counts={m: marks.get(m, 0) for m in EXPRESSIVE_MARKS},
            expressive_count=n_marks,
            expressive_density=round(n_marks * per100, 4),
        )
