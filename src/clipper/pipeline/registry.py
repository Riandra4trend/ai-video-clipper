"""Stage registry. Stages are imported lazily so optional heavy deps load only when needed.

DAG (scope):
  ingest(source) -> vad, transcribe, scenes
  diarize(source)   <- ingest, vad
  visual(source)    <- ingest, scenes, vad
  audio(source)     <- ingest, vad, transcribe
  structure(source) <- transcribe, diarize, vad, scenes, audio, visual      [Layer 1]
  semantic(source)  <- structure                                            [Layer 2]
  candidates(job)   <- structure, semantic, scenes, audio, visual            [prefilter]
  discovery(job)    <- candidates + evidence                                [AI discovery]
  verify(job)       <- discovery, candidates + evidence                     [deep verification]
  rank(job)         <- verify, candidates, structure
  edl(job)          <- rank, verify, candidates, structure, transcribe, scenes
  framing(job)      <- edl, visual, scenes, ingest
  render(job)       <- framing, edl, ingest, transcribe, visual, scenes     [+ QA/repair]
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping

from clipper.pipeline.stage import Stage

STAGE_PATHS: dict[str, str] = {
    "ingest": "clipper.media.ingest:IngestStage",
    "vad": "clipper.asr.vad:VadStage",
    "transcribe": "clipper.asr.transcribe:TranscribeStage",
    "diarize": "clipper.asr.diarize:DiarizeStage",
    "scenes": "clipper.vision.scenes:ScenesStage",
    "visual": "clipper.vision.visual:VisualStage",
    "audio": "clipper.audio.analysis:AudioStage",
    "structure": "clipper.context.structure:StructureStage",
    "semantic": "clipper.context.semantic:SemanticStage",
    "candidates": "clipper.editorial.candidates:CandidatesStage",
    "discovery": "clipper.editorial.discovery:DiscoveryStage",
    "verify": "clipper.editorial.verify:VerifyStage",
    "rank": "clipper.editorial.ranking:RankStage",
    "edl": "clipper.editorial.edl:EdlStage",
    "framing": "clipper.render.framing:FramingStage",
    "render": "clipper.render.stage:RenderStage",
}

EVIDENCE_STAGES = ["ingest", "vad", "transcribe", "diarize", "scenes", "visual", "audio"]
CONTEXT_STAGES = ["structure", "semantic"]
EDITORIAL_STAGES = ["candidates", "discovery", "verify", "rank", "edl"]
RENDER_STAGES = ["framing", "render"]
ALL_STAGES = EVIDENCE_STAGES + CONTEXT_STAGES + EDITORIAL_STAGES + RENDER_STAGES


class LazyStages(Mapping[str, Stage]):
    def __init__(self, paths: Mapping[str, str] | None = None) -> None:
        self._paths = dict(paths or STAGE_PATHS)
        self._loaded: dict[str, Stage] = {}

    def __getitem__(self, name: str) -> Stage:
        if name not in self._loaded:
            target = self._paths[name]
            module_name, _, cls_name = target.partition(":")
            cls = getattr(importlib.import_module(module_name), cls_name)
            stage = cls()
            if stage.name != name:
                raise RuntimeError(f"{target} declares name {stage.name!r}, expected {name!r}")
            self._loaded[name] = stage
        return self._loaded[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)
