"""CLI `validate-text`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .models import RiskLevel, ValidationReport
from .statistical_analyzer import DEFAULT_MODEL_ID

_LEVEL_ICON = {RiskLevel.BAJO: "🟢", RiskLevel.MEDIO: "🟡", RiskLevel.ALTO: "🔴"}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="validate-text",
        description="Audita señales de texto generado por IA en español.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--file", "-f", type=Path, help="Archivo de texto (UTF-8). '-' = stdin.")
    src.add_argument("--text", "-t", help="Texto a analizar.")
    p.add_argument("--model", "-m", default=DEFAULT_MODEL_ID, help="ID del modelo en Hugging Face.")
    p.add_argument("--json", action="store_true", help="Salida JSON estructurada.")
    p.add_argument(
        "--stylistic-only", action="store_true", help="Omite el análisis estadístico en GPU."
    )
    p.add_argument("--max-length", type=int, default=512, help="Tokens por ventana (512).")
    p.add_argument("--stride", type=int, default=128, help="Solape entre ventanas (128).")
    return p


def _read_input(args: argparse.Namespace) -> str:
    if args.text is not None:
        return str(args.text)
    if args.file is not None and str(args.file) != "-":
        return Path(args.file).read_text(encoding="utf-8")
    if sys.stdin.isatty() and args.file is None:
        raise SystemExit("Indica --text, --file o envía el texto por stdin.")
    return sys.stdin.read()


def format_report(r: ValidationReport) -> str:
    s = r.stylistic
    lines = [
        f"{_LEVEL_ICON[r.risk_level]} Riesgo {r.risk_level.value.upper()} "
        f"({r.risk_score:.0%}) — {r.verdict}",
        "",
        f"Palabras: {s.word_count} · Oraciones: {s.sentence_count} · Párrafos: {s.paragraph_count}",
        "",
        "── Estilística (CPU) ──",
        f"  Burstiness      μ={s.sentence_length_mean:.1f}  σ={s.sentence_length_std:.1f}  "
        f"CV={s.sentence_length_cv:.2f}",
        f"  Sintaxis        simples {s.simple_sentence_ratio:.0%} "
        f"({s.simple_sentence_count}/{s.sentence_count})",
        f"  Plantillas      racha máx. {s.max_template_run} · {len(s.template_runs)} secuencia(s)",
        f"  Transiciones    {s.transition_count} ({s.transition_density:.2f}/100 pal.) "
        f"{s.transitions or ''}",
        f"  Matiz           {s.expressive_count} signos ({s.expressive_density:.2f}/100 pal.)",
    ]
    if (st := r.statistical) is not None:
        lines += [
            "",
            f"── Estadística (GPU · {st.model_id}) ──",
            f"  Tokens          {st.token_count} en {st.window_count} ventana(s) "
            f"de {st.window_size} (stride {st.stride})",
            f"  Perplejidad     {st.perplexity:.2f}  ventanas={st.window_perplexities}",
            f"  PPL segmentos   CV={st.segment_ppl_cv:.2f} ({len(st.segment_perplexities)} × "
            f"{st.segment_size} tokens)",
            f"  GLTR            Top-10 {st.top10_ratio:.1%} · Top-100 {st.top100_ratio:.1%} · "
            f"Top-1000 {st.top1000_ratio:.1%} · >1000 {st.beyond_1000_ratio:.1%}",
            f"  VRAM pico       {r.peak_vram_gb:.3f} GB",
        ]
    lines += ["", f"── Alertas ({len(r.alerts)}) ──"]
    lines += [f"  [{a.severity.value}] {a.code}: {a.message}" for a in r.alerts] or ["  (ninguna)"]
    if r.suggestions:
        lines += ["", "── Sugerencias de reescritura ──"]
        lines += [f"  • {sug}" for sug in r.suggestions]
    lines += ["", f"Tiempo: {r.elapsed_seconds:.2f} s"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    text = _read_input(args)

    from .validator import AITextValidator  # import diferido: arranque rápido de --help

    validator = AITextValidator(
        model_id=args.model,
        use_statistical=not args.stylistic_only,
        max_length=args.max_length,
        stride=args.stride,
    )
    try:
        report = validator.validate(text)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(report.model_dump_json(indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
