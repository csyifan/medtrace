from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .sample import Sample


def load_benchmark(
    bench: str,
    all_cfg: Dict[str, Dict[str, Any]],
    limit: Optional[int] = None,
    ids: Optional[Sequence[str]] = None,
) -> List[Sample]:
    paths = all_cfg["paths"]["data"]
    bcfg = all_cfg["benchmarks"].get(bench, {})
    if bench == "m3cot":
        from .m3cot import load_m3cot

        return load_m3cot(
            paths["m3cot_root"],
            xlsx_name=paths.get("m3cot_xlsx", "M3CoTBench.xlsx"),
            type_xlsx_name=paths.get("m3cot_type_xlsx", "type.xlsx"),
            max_image_edge=bcfg.get("max_image_edge"),
            limit=limit,
            ids=ids,
        )
    if bench == "medframeqa":
        from .medframeqa import load_medframeqa

        return load_medframeqa(
            paths["medframeqa_root"],
            max_image_edge=bcfg.get("max_image_edge"),
            limit=limit,
            ids=ids,
        )
    raise ValueError(f"unknown benchmark {bench!r} (expected m3cot or medframeqa)")


__all__ = ["Sample", "load_benchmark"]
