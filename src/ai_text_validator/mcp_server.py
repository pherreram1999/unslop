"""Servidor MCP (stdio por defecto) para detectar fragmentos con señales de IA.

Ejecutar:  uv run ai-text-mcp            (stdio)
           uv run ai-text-mcp --transport streamable-http --port 8765
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

# stdout es el canal JSON-RPC en stdio: nada de barras de progreso ni avisos ahí.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp_types import ToolAnnotations  # noqa: E402
from pydantic import Field  # noqa: E402

from .models import ParagraphDetectionReport, ValidationReport  # noqa: E402
from .paragraph_detector import ParagraphDetector  # noqa: E402
from .statistical_analyzer import DEFAULT_MODEL_ID  # noqa: E402
from .validator import AITextValidator  # noqa: E402

logger = logging.getLogger("ai_text_validator.mcp")

INSTRUCTIONS = """\
Auditor de señales de texto generado por IA en español.

- `detect_ai_paragraphs`: divide el texto en párrafos y devuelve, para cada uno, una
  probabilidad heurística de IA (0-1), su nivel de riesgo, los motivos y sugerencias de
  reescritura. `most_suspicious` lista los índices de los párrafos más sospechosos.
- `validate_text`: informe global del documento con todas las métricas y alertas.
- `server_status`: estado del modelo y de la GPU.

Las puntuaciones no son probabilidades calibradas ni prueban autoría. La primera llamada
puede tardar ~40 s si el modelo aún se está cargando en la GPU.
"""


class _State:
    """Instancias compartidas entre llamadas (el modelo se carga una sola vez)."""

    def __init__(self, model_id: str, use_statistical: bool = True) -> None:
        self.model_id = model_id
        self.use_statistical = use_statistical
        self._lock = threading.Lock()
        self._validator: AITextValidator | None = None
        self._detector: ParagraphDetector | None = None
        self.load_error: str | None = None

    def _build(self) -> None:
        # No hace falta redirigir stdout: mientras sirve, el transporte stdio del SDK
        # apunta el fd 1 a stderr y usa su propio descriptor para JSON-RPC.
        validator = AITextValidator(model_id=self.model_id, use_statistical=self.use_statistical)
        if validator.use_statistical:
            try:
                _ = validator.statistical  # fuerza la carga del modelo en GPU
            except Exception as exc:  # sin GPU, sin red, etc. → solo estilística
                self.load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Análisis estadístico desactivado: %s", self.load_error)
                validator.use_statistical = False
        self._validator = validator
        self._detector = ParagraphDetector(validator)

    @property
    def detector(self) -> ParagraphDetector:
        with self._lock:
            if self._detector is None:
                self._build()
            assert self._detector is not None
            return self._detector

    @property
    def loaded(self) -> bool:
        return self._detector is not None

    def preload_in_background(self) -> None:
        threading.Thread(target=lambda: self.detector, name="model-preload", daemon=True).start()


def _read_input(text: str | None, file_path: str | None) -> str:
    if bool(text) == bool(file_path):
        raise ValueError("Indica exactamente uno de `text` o `file_path`.")
    if file_path:
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ValueError(f"No existe el archivo: {path}")
        return path.read_text(encoding="utf-8")
    assert text is not None
    return text


def build_server(
    model_id: str = DEFAULT_MODEL_ID, preload: bool = True, stylistic_only: bool = False
) -> MCPServer[Any]:
    state = _State(model_id, use_statistical=not stylistic_only)

    @contextlib.asynccontextmanager
    async def lifespan(_server: MCPServer[Any]) -> AsyncIterator[None]:
        # Se ejecuta con el transporte ya activo (stdout protegido), no antes.
        if preload and not state.loaded:
            state.preload_in_background()
        yield None

    server: MCPServer[Any] = MCPServer(
        name="ai-text-validator",
        title="Detector de texto IA (español)",
        instructions=INSTRUCTIONS,
        version="0.1.0",
        lifespan=lifespan,
    )
    read_only = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

    @server.tool(
        title="Detectar párrafos con señales de IA",
        annotations=read_only,
    )
    def detect_ai_paragraphs(
        text: Annotated[str | None, Field(description="Texto a analizar.")] = None,
        file_path: Annotated[
            str | None, Field(description="Ruta local a un archivo UTF-8 (alternativa a `text`).")
        ] = None,
        include_text: Annotated[
            bool, Field(description="Incluir el texto de cada párrafo en la respuesta.")
        ] = True,
        top_n: Annotated[
            int, Field(ge=1, le=50, description="Máximo de índices en `most_suspicious`.")
        ] = 3,
        stylistic_only: Annotated[
            bool, Field(description="Omitir el modelo de lenguaje (más rápido, menos preciso).")
        ] = False,
    ) -> ParagraphDetectionReport:
        """Devuelve los párrafos del texto con su probabilidad heurística de IA (0-1).

        Cada párrafo incluye offsets de carácter, nivel de riesgo, motivos, sugerencias
        de reescritura y el desglose de señales. Los párrafos de más de 220 palabras se
        trocean por oraciones.
        """
        content = _read_input(text, file_path)
        return state.detector.detect(
            content,
            include_text=include_text,
            top_n=top_n,
            use_statistical=False if stylistic_only else None,
        )

    @server.tool(title="Informe global de señales de IA", annotations=read_only)
    def validate_text(
        text: Annotated[str | None, Field(description="Texto a analizar.")] = None,
        file_path: Annotated[
            str | None, Field(description="Ruta local a un archivo UTF-8 (alternativa a `text`).")
        ] = None,
    ) -> ValidationReport:
        """Informe del documento completo: métricas estilísticas y estadísticas,
        alertas disparadas, nivel de riesgo y sugerencias."""
        content = _read_input(text, file_path)
        detector = state.detector
        with detector._lock:
            return detector.validator.validate(content)

    @server.tool(title="Estado del servidor", annotations=read_only)
    def server_status() -> dict[str, Any]:
        """Estado del modelo de lenguaje y de la GPU."""
        import torch

        info: dict[str, Any] = {
            "model_id": state.model_id,
            "model_loaded": state.loaded,
            "statistical_enabled": state.loaded and state.detector.validator.use_statistical,
            "load_error": state.load_error,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info |= {
                "gpu": torch.cuda.get_device_name(0),
                "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                "vram_free_gb": round(free / 1024**3, 3),
                "vram_total_gb": round(total / 1024**3, 3),
            }
        return info

    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ai-text-mcp", description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL_ID, help="ID del modelo en Hugging Face.")
    p.add_argument(
        "--transport", choices=["stdio", "streamable-http"], default="stdio", help="(stdio)"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--no-preload", action="store_true", help="Cargar el modelo en la primera llamada."
    )
    p.add_argument(
        "--stylistic-only", action="store_true", help="No cargar el modelo de lenguaje (sin GPU)."
    )
    args = p.parse_args(argv)

    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    server = build_server(
        args.model, preload=not args.no_preload, stylistic_only=args.stylistic_only
    )
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
