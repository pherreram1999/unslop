"""Análisis estadístico en GPU: perplejidad y rangos GLTR con Ministral 3 3B (4-bit NF4)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from threading import Lock
from typing import Any

import torch
from torch import Tensor

from .models import StatisticalMetrics

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "mistralai/Ministral-3-3B-Base-2512"
DEFAULT_MAX_LENGTH = 512
DEFAULT_STRIDE = 128
DEFAULT_SEGMENT_SIZE = 64


@dataclass(frozen=True)
class SegmentStats:
    """Agregados del modelo de lenguaje para un segmento (párrafo)."""

    tokens: int
    perplexity: float
    top10_ratio: float
    top100_ratio: float
    top1000_ratio: float
    mean_log_rank: float


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    model: Any  # PreTrainedModel
    tokenizer: Any  # PreTrainedTokenizerBase
    load_peak_vram_bytes: int


_MODEL_CACHE: dict[str, LoadedModel] = {}
_CACHE_LOCK = Lock()


def _bnb_config() -> Any:
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def _model_classes(model_type: str) -> list[Any]:
    """Clases candidatas, de la más específica a la más genérica."""
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        Mistral3ForConditionalGeneration,
    )

    classes: list[Any] = []
    if model_type == "mistral3":
        classes.append(Mistral3ForConditionalGeneration)
    classes += [AutoModelForImageTextToText, AutoModelForCausalLM]
    return classes


def load_model(model_id: str = DEFAULT_MODEL_ID) -> LoadedModel:
    """Carga el modelo una única vez por proceso (caché por `model_id`)."""
    with _CACHE_LOCK:
        if model_id in _MODEL_CACHE:
            return _MODEL_CACHE[model_id]
        if not torch.cuda.is_available():
            raise RuntimeError("Se requiere una GPU CUDA para el análisis estadístico.")

        from transformers import AutoConfig, AutoTokenizer

        config = AutoConfig.from_pretrained(model_id)
        kwargs: dict[str, Any] = {
            "device_map": "cuda",
            "attn_implementation": "sdpa",
            "dtype": torch.bfloat16,
        }
        # Checkpoints ya cuantizados (p. ej. unsloth/*-bnb-4bit) traen su propia config.
        if getattr(config, "quantization_config", None) is None:
            kwargs["quantization_config"] = _bnb_config()

        torch.cuda.reset_peak_memory_stats()
        model = None
        errors: list[str] = []
        for cls in _model_classes(getattr(config, "model_type", "")):
            try:
                model = cls.from_pretrained(model_id, **kwargs)
                logger.info("Modelo %s cargado con %s", model_id, cls.__name__)
                break
            except (ValueError, KeyError, TypeError) as exc:  # clase no compatible
                errors.append(f"{cls.__name__}: {exc}")
        if model is None:
            raise RuntimeError(f"No se pudo cargar {model_id}:\n" + "\n".join(errors))
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        loaded = LoadedModel(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            load_peak_vram_bytes=torch.cuda.max_memory_allocated(),
        )
        _MODEL_CACHE[model_id] = loaded
        return loaded


def token_nll_and_rank(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """NLL y rango (0 = token más probable) de cada token objetivo, sin bucles.

    Args:
        logits: ``[T, V]`` en float32.
        targets: ``[T]`` ids de los tokens observados.

    Returns:
        ``(nll [T], rank [T])``. El rango es el nº de tokens del vocabulario con
        logit estrictamente mayor que el del token observado.
    """
    target_logits = logits.gather(-1, targets.unsqueeze(-1))  # [T, 1]
    nll = torch.logsumexp(logits, dim=-1) - target_logits.squeeze(-1)
    rank = (logits > target_logits).sum(dim=-1)
    return nll, rank


class StatisticalAnalyzer:
    """Perplejidad global/por ventana y GLTR con ventana deslizante."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_length: int = DEFAULT_MAX_LENGTH,
        stride: int = DEFAULT_STRIDE,
        segment_size: int = DEFAULT_SEGMENT_SIZE,
    ) -> None:
        if not 0 <= stride < max_length:
            raise ValueError("Se requiere 0 <= stride < max_length.")
        self.model_id = model_id
        self.max_length = max_length
        self.stride = stride  # tokens de contexto solapado (no puntuados) por ventana
        self.segment_size = segment_size
        self._loaded = load_model(model_id)

    @property
    def model(self) -> Any:
        return self._loaded.model

    @property
    def tokenizer(self) -> Any:
        return self._loaded.tokenizer

    @property
    def load_peak_vram_bytes(self) -> int:
        return self._loaded.load_peak_vram_bytes

    def _ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _bos(self) -> list[int]:
        bos = getattr(self.tokenizer, "bos_token_id", None)
        return [bos] if bos is not None else []

    def _encode(self, text: str) -> Tensor:
        ids = self._bos() + self._ids(text)
        return torch.tensor(ids, dtype=torch.long, device=self.model.device)

    def _encode_segments(self, segments: list[str], gaps: list[str]) -> tuple[Tensor, Tensor]:
        """Concatena los segmentos (cada uno precedido de su separador original).

        El separador se tokeniza junto al segmento para no alterar la tokenización.

        Returns:
            ``(ids [N], segment_of_token [N])``; el BOS lleva índice -1.
        """
        ids: list[int] = self._bos()
        owner: list[int] = [-1] * len(ids)
        for i, (gap, seg) in enumerate(zip(gaps, segments, strict=True)):
            seg_ids = self._ids(gap + seg)
            ids += seg_ids
            owner += [i] * len(seg_ids)
        device = self.model.device
        return (
            torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(owner, dtype=torch.long, device=device),
        )

    def _windows(self, n: int) -> list[tuple[int, int, int]]:
        """(inicio, fin, primer objetivo puntuado) de cada ventana; cada token se puntúa una vez."""
        step = self.max_length - self.stride
        windows: list[tuple[int, int, int]] = []
        prev_end = 1  # el token 0 (BOS) no se predice
        begin = 0
        while True:
            end = min(begin + self.max_length, n)
            windows.append((begin, end, prev_end))
            if end == n:
                return windows
            prev_end = end
            begin += step

    @torch.inference_mode()
    def _score_ids(self, ids: Tensor) -> tuple[Tensor, Tensor, list[float]]:
        """NLL y rango de cada token ``ids[1:]`` con ventana deslizante.

        Returns:
            ``(nll [N-1], rank [N-1], ppl_por_ventana)``.
        """
        n = int(ids.numel())
        if n < 3:
            raise ValueError("Texto demasiado corto para el análisis estadístico.")
        nll_parts: list[Tensor] = []
        rank_parts: list[Tensor] = []
        window_ppl: list[float] = []
        for begin, end, first_target in self._windows(n):
            chunk = ids[begin:end].unsqueeze(0)
            # Solo entradas de texto: sin pixel_values no se activa el encoder de visión.
            out = self.model(
                input_ids=chunk, attention_mask=torch.ones_like(chunk), use_cache=False
            )
            offset = first_target - begin - 1  # posición local cuyo logit predice first_target
            logits = out.logits[0, offset:-1].float()
            targets = chunk[0, offset + 1 :]
            nll, rank = token_nll_and_rank(logits, targets)
            del out, logits
            nll_parts.append(nll)
            rank_parts.append(rank)
            window_ppl.append(nll.mean().exp().item())
        return torch.cat(nll_parts), torch.cat(rank_parts), window_ppl

    @torch.inference_mode()
    def analyze(self, text: str) -> StatisticalMetrics:
        torch.cuda.reset_peak_memory_stats()
        ids = self._encode(text)
        nll_all, rank_all, window_ppl = self._score_ids(ids)
        return self._metrics(ids, nll_all, rank_all, window_ppl)

    @torch.inference_mode()
    def analyze_segments(
        self, segments: list[str], gaps: list[str] | None = None
    ) -> tuple[StatisticalMetrics, list[SegmentStats]]:
        """Una única pasada sobre el documento; agrega NLL/rangos por segmento.

        Cada segmento se puntúa con el contexto de los anteriores, como en el texto
        original. La agregación usa ``scatter_add_`` (sin bucles sobre tokens).
        """
        torch.cuda.reset_peak_memory_stats()
        if gaps is None:
            gaps = [""] + ["\n\n"] * (len(segments) - 1)
        ids, owner = self._encode_segments(segments, gaps)
        nll_all, rank_all, window_ppl = self._score_ids(ids)
        global_metrics = self._metrics(ids, nll_all, rank_all, window_ppl)

        k = len(segments)
        seg = owner[1:]  # dueño de cada token objetivo
        valid = seg >= 0
        idx = seg.clamp(min=0)
        w = valid.float()
        feats = torch.stack(
            [
                w,
                nll_all * w,
                (rank_all < 10).float() * w,
                (rank_all < 100).float() * w,
                (rank_all < 1000).float() * w,
                torch.log1p(rank_all.float()) * w,
            ]
        )  # [6, T]
        sums = torch.zeros(6, k, device=feats.device).scatter_add_(
            1, idx.unsqueeze(0).expand(6, -1), feats
        )
        counts = sums[0].clamp(min=1.0)
        means = sums[1:] / counts  # [5, k]
        table = torch.cat([sums[:1], means]).T.tolist()  # k × [n, nll, t10, t100, t1000, logr]

        stats = [
            SegmentStats(
                tokens=int(n_tok),
                perplexity=math.exp(nll) if n_tok else float("nan"),
                top10_ratio=t10,
                top100_ratio=t100,
                top1000_ratio=t1000,
                mean_log_rank=logr,
            )
            for n_tok, nll, t10, t100, t1000, logr in table
        ]
        return global_metrics, stats

    def _metrics(
        self, ids: Tensor, nll_all: Tensor, rank_all: Tensor, window_ppl: list[float]
    ) -> StatisticalMetrics:
        n = int(ids.numel())
        scored = int(nll_all.numel())

        # Perplejidad por segmentos fijos (vectorizado) para medir su varianza local.
        seg = min(self.segment_size, scored)
        n_seg = scored // seg
        seg_ppl = nll_all[: n_seg * seg].view(n_seg, seg).mean(dim=1).exp()
        seg_mean = seg_ppl.mean()
        seg_std = seg_ppl.std(unbiased=False)

        rank_f = rank_all.float()
        stats = torch.stack(
            [
                nll_all.mean(),
                (rank_all < 10).float().mean(),
                (rank_all < 100).float().mean(),
                (rank_all < 1000).float().mean(),
                torch.log1p(rank_f).mean(),
                seg_mean,
                seg_std,
            ]
        ).tolist()
        mean_nll, top10, top100, top1000, mean_log_rank, s_mean, s_std = stats

        return StatisticalMetrics(
            model_id=self.model_id,
            token_count=n,
            scored_tokens=scored,
            window_size=self.max_length,
            stride=self.stride,
            window_count=len(window_ppl),
            perplexity=round(math.exp(mean_nll), 4),
            mean_nll=round(mean_nll, 4),
            window_perplexities=[round(p, 4) for p in window_ppl],
            segment_size=seg,
            segment_perplexities=[round(p, 4) for p in seg_ppl.tolist()],
            segment_ppl_mean=round(s_mean, 4),
            segment_ppl_std=round(s_std, 4),
            segment_ppl_cv=round(s_std / s_mean, 4) if s_mean else 0.0,
            top10_ratio=round(top10, 4),
            top100_ratio=round(top100, 4),
            top1000_ratio=round(top1000, 4),
            beyond_1000_ratio=round(1.0 - top1000, 4),
            mean_log_rank=round(mean_log_rank, 4),
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
        )
