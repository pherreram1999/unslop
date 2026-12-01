"""Pruebas del validador: métricas estilísticas (CPU) y estadísticas (GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

from texts import AI_TEXT, HUMAN_TEXT  # noqa: E402

from ai_text_validator import AITextValidator, RiskLevel, ValidationReport  # noqa: E402
from ai_text_validator.statistical_analyzer import (  # noqa: E402
    StatisticalAnalyzer,
    token_nll_and_rank,
)

VRAM_LIMIT_BYTES = int(3.5 * 1024**3)

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requiere GPU CUDA")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def stylistic_validator() -> AITextValidator:
    return AITextValidator(use_statistical=False)


@pytest.fixture(scope="session")
def full_validator() -> AITextValidator:
    return AITextValidator()


@pytest.fixture(scope="session")
def ai_report(full_validator: AITextValidator) -> ValidationReport:
    return full_validator.validate(AI_TEXT)


@pytest.fixture(scope="session")
def human_report(full_validator: AITextValidator) -> ValidationReport:
    return full_validator.validate(HUMAN_TEXT)


# ---------------------------------------------------------------------------
# Textos de referencia
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", [AI_TEXT, HUMAN_TEXT], ids=["ia", "humano"])
def test_reference_texts_have_expected_length(text: str) -> None:
    assert 200 <= len(text.split()) <= 300


# ---------------------------------------------------------------------------
# Estilística (CPU)
# ---------------------------------------------------------------------------


def test_burstiness(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.stylistic.analyze(AI_TEXT)
    human = stylistic_validator.stylistic.analyze(HUMAN_TEXT)
    assert ai.sentence_length_cv < 0.35 < human.sentence_length_cv
    assert human.sentence_length_cv > 3 * ai.sentence_length_cv


def test_syntactic_diversity(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.stylistic.analyze(AI_TEXT)
    human = stylistic_validator.stylistic.analyze(HUMAN_TEXT)
    assert ai.simple_sentence_ratio > 0.70
    assert human.simple_sentence_ratio < 0.70
    assert ai.simple_sentence_count + ai.complex_sentence_count == ai.sentence_count


def test_template_construction(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.stylistic.analyze(AI_TEXT)
    human = stylistic_validator.stylistic.analyze(HUMAN_TEXT)
    assert ai.max_template_run >= 2 and ai.template_runs
    assert not human.template_runs
    assert all(len(t.split()) <= 3 for t in ai.pos_templates)


def test_predictable_transitions(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.stylistic.analyze(AI_TEXT)
    human = stylistic_validator.stylistic.analyze(HUMAN_TEXT)
    assert ai.transition_count >= 10
    assert {"además", "asimismo", "en conclusión", "por consiguiente"} <= set(ai.transitions)
    assert ai.transition_density > 1.0
    assert human.transition_count == 0


def test_transition_only_counts_sentence_start(stylistic_validator: AITextValidator) -> None:
    m = stylistic_validator.stylistic.analyze(
        "Además, esto cuenta. Esto no cuenta además. —Asimismo, esto también cuenta."
    )
    assert m.transitions == {"además": 1, "asimismo": 1}


def test_expressive_nuance(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.stylistic.analyze(AI_TEXT)
    human = stylistic_validator.stylistic.analyze(HUMAN_TEXT)
    assert ai.word_count > 250 and ai.expressive_count == 0
    assert human.expressive_density > 2.0
    for mark in ("?", "!", "—", "(", ")", ";"):
        assert human.expressive_counts[mark] > 0


def test_stylistic_only_report(stylistic_validator: AITextValidator) -> None:
    ai = stylistic_validator.validate(AI_TEXT)
    human = stylistic_validator.validate(HUMAN_TEXT)
    assert ai.statistical is None and ai.peak_vram_bytes is None
    assert ai.alert_codes == {
        "low_burstiness",
        "low_syntactic_diversity",
        "template_construction",
        "predictable_transitions",
        "no_expressive_nuance",
    }
    assert ai.risk_level is RiskLevel.ALTO
    assert human.risk_level is RiskLevel.BAJO and not human.alerts
    assert len(ai.suggestions) == len(ai.alerts)


def test_short_text_is_flagged_unreliable(stylistic_validator: AITextValidator) -> None:
    r = stylistic_validator.validate("Hola. Esto es breve.")
    assert not r.reliable and "Poco fiable" in r.verdict


# ---------------------------------------------------------------------------
# Núcleo vectorizado (CPU, no requiere el modelo)
# ---------------------------------------------------------------------------


def test_token_nll_and_rank_matches_reference() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(50, 2000, generator=g)
    targets = torch.randint(0, 2000, (50,), generator=g)
    nll, rank = token_nll_and_rank(logits, targets)

    ref_nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    order = logits.argsort(dim=-1, descending=True)
    ref_rank = (order == targets.unsqueeze(-1)).float().argmax(dim=-1)
    torch.testing.assert_close(nll, ref_nll)
    assert torch.equal(rank, ref_rank)


@pytest.mark.parametrize("n", [3, 300, 512, 513, 900, 2000])
def test_sliding_windows_score_every_token_once(n: int) -> None:
    analyzer = StatisticalAnalyzer.__new__(StatisticalAnalyzer)
    analyzer.max_length, analyzer.stride = 512, 128
    scored: list[int] = []
    for begin, end, first in analyzer._windows(n):
        assert end - begin <= 512
        assert first == 1 or first - begin == 128  # contexto solapado = stride
        scored += range(first, end)
    assert scored == list(range(1, n))


# ---------------------------------------------------------------------------
# Estadística (GPU)
# ---------------------------------------------------------------------------


@gpu
def test_perplexity_separates_texts(ai_report: ValidationReport, human_report: ValidationReport) -> None:
    ai, human = ai_report.statistical, human_report.statistical
    assert ai is not None and human is not None
    assert ai.perplexity < human.perplexity / 2
    assert "low_perplexity" in ai_report.alert_codes
    assert "low_perplexity" not in human_report.alert_codes


@gpu
def test_gltr_separates_texts(ai_report: ValidationReport, human_report: ValidationReport) -> None:
    ai, human = ai_report.statistical, human_report.statistical
    assert ai is not None and human is not None
    for m in (ai, human):
        assert m.top10_ratio <= m.top100_ratio <= m.top1000_ratio <= 1.0
        assert m.top1000_ratio + m.beyond_1000_ratio == pytest.approx(1.0, abs=1e-3)
    assert ai.top10_ratio > human.top10_ratio
    # Con textos cortos y llanos casi ningún token cae fuera del Top-1000: no discrimina.
    assert ai.beyond_1000_ratio <= human.beyond_1000_ratio
    assert ai.mean_log_rank < human.mean_log_rank


@gpu
def test_full_reports(ai_report: ValidationReport, human_report: ValidationReport) -> None:
    assert ai_report.risk_level is RiskLevel.ALTO
    assert human_report.risk_level is RiskLevel.BAJO
    assert ai_report.risk_score > human_report.risk_score + 0.5
    assert {a.category for a in ai_report.alerts} == {"estilística", "estadística"}


@gpu
def test_vram_peak_below_limit(ai_report: ValidationReport, human_report: ValidationReport) -> None:
    for r in (ai_report, human_report):
        assert r.peak_vram_bytes is not None
        assert 0 < r.peak_vram_bytes < VRAM_LIMIT_BYTES


@gpu
def test_long_text_uses_sliding_window(full_validator: AITextValidator) -> None:
    long_text = "\n\n".join([HUMAN_TEXT, AI_TEXT, HUMAN_TEXT, AI_TEXT])
    report = full_validator.validate(long_text)
    st = report.statistical
    assert st is not None
    assert st.token_count > 1024 and st.window_count >= 3
    assert st.scored_tokens == st.token_count - 1
    assert report.peak_vram_bytes is not None and report.peak_vram_bytes < VRAM_LIMIT_BYTES


@gpu
def test_model_is_reused(full_validator: AITextValidator) -> None:
    other = AITextValidator(model_id=full_validator.model_id)
    assert other.statistical.model is full_validator.statistical.model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_json_stylistic_only(tmp_path: Path) -> None:
    f = tmp_path / "ia.txt"
    f.write_text(AI_TEXT, encoding="utf-8")
    out = subprocess.run(
        ["validate-text", "--file", str(f), "--json", "--stylistic-only"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(out.stdout)
    report = ValidationReport.model_validate(data)
    assert report.risk_level is RiskLevel.ALTO
    assert report.statistical is None


# ---------------------------------------------------------------------------
# Detección por párrafos
# ---------------------------------------------------------------------------

from ai_text_validator.paragraph_detector import ParagraphDetector, split_paragraphs  # noqa: E402

_H = HUMAN_TEXT.split("\n\n")
_A = AI_TEXT.split("\n\n")
MIXED_TEXT = "\n\n".join([_H[0], _A[0], _H[1], _A[1], _H[2], _A[2]])
MIXED_LABELS = [False, True, False, True, False, True]  # True = IA


def test_split_paragraphs_offsets() -> None:
    text = "  Uno, dos.\n\n\n  Tres.  \n \nCuatro\n"
    spans = split_paragraphs(text)
    assert [text[s:e] for s, e in spans] == ["Uno, dos.", "Tres.", "Cuatro"]
    single = "Línea uno.\nLínea dos."
    assert [single[s:e] for s, e in split_paragraphs(single)] == ["Línea uno.", "Línea dos."]


def test_paragraphs_stylistic_only(stylistic_validator: AITextValidator) -> None:
    report = ParagraphDetector(stylistic_validator).detect(MIXED_TEXT)
    probs = [p.ai_probability for p in report.paragraphs]
    assert report.model_id is None and report.peak_vram_gb is None
    assert min(p for p, ai in zip(probs, MIXED_LABELS) if ai) > max(
        p for p, ai in zip(probs, MIXED_LABELS) if not ai
    )
    for p in report.paragraphs:
        assert MIXED_TEXT[p.start_char : p.end_char] == p.text


def test_long_single_paragraph_is_chunked(stylistic_validator: AITextValidator) -> None:
    text = AI_TEXT.replace("\n\n", " ") + " " + HUMAN_TEXT.replace("\n\n", " ")
    report = ParagraphDetector(stylistic_validator).detect(text, include_text=False)
    assert report.segmentation == "paragraph+sentences"
    assert report.paragraph_count >= 3
    first, last = report.paragraphs[0], report.paragraphs[-1]
    assert first.ai_probability > 0.6 > 0.3 > last.ai_probability
    assert all(p.text is None for p in report.paragraphs)


@gpu
def test_paragraphs_separate_mixed_document(full_validator: AITextValidator) -> None:
    report = ParagraphDetector(full_validator).detect(MIXED_TEXT, top_n=3)
    by_label = {
        lab: [p for p, ai in zip(report.paragraphs, MIXED_LABELS) if ai is lab]
        for lab in (True, False)
    }
    assert all(p.risk_level is RiskLevel.ALTO for p in by_label[True])
    assert all(p.risk_level is RiskLevel.BAJO for p in by_label[False])
    assert sorted(report.most_suspicious) == [i for i, ai in enumerate(MIXED_LABELS) if ai]
    assert sorted(p.rank for p in report.paragraphs) == list(range(1, 7))
    assert all(p.token_count and p.reasons and p.suggestions for p in by_label[True])
    assert report.peak_vram_gb is not None and report.peak_vram_gb < 3.5


@gpu
def test_segment_tokens_cover_document(full_validator: AITextValidator) -> None:
    metrics, stats = full_validator.statistical.analyze_segments(_H + _A)
    assert sum(s.tokens for s in stats) == metrics.scored_tokens


# ---------------------------------------------------------------------------
# Servidor MCP (stdio)
# ---------------------------------------------------------------------------


def test_mcp_server_stdio() -> None:
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run() -> None:
        with anyio.fail_after(120):
            await session_checks()

    async def session_checks() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "ai_text_validator.mcp_server", "--stylistic-only"],
        )
        async with stdio_client(params) as streams, ClientSession(*streams[:2]) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert {"detect_ai_paragraphs", "validate_text", "server_status"} <= names

            result = await session.call_tool("detect_ai_paragraphs", {"text": MIXED_TEXT})
            assert not result.is_error
            data = result.structured_content
            assert data is not None
            assert data["paragraph_count"] == 6
            assert {i for i in data["most_suspicious"]} <= {1, 3, 5}
            for p in data["paragraphs"]:
                assert 0.0 <= p["ai_probability"] <= 1.0

            bad = await session.call_tool("detect_ai_paragraphs", {})
            assert bad.is_error

    anyio.run(run)
