"""Choosing training checkpoints (HF branches) and freeing disk after measuring them."""

from __future__ import annotations

import math
import re

STEP_RE = re.compile(r"step(\d+)")


def parse_step(revision: str) -> int | None:
    m = STEP_RE.search(revision)
    return int(m.group(1)) if m else None


def logspaced_revisions(revisions: list[str], n: int, include: str | None = None) -> list[str]:
    """Pick about n revisions with log-spaced training steps (always the first and last, plus step 0 if present).

    `include` keeps only revisions containing that substring (e.g. "stage1" for OLMo-2).
    """
    steps = {}
    for r in revisions:
        s = parse_step(r)
        if s is not None and (include is None or include in r):
            steps.setdefault(s, r)
    if not steps:
        raise ValueError("no revisions with a step number")
    ordered = sorted(steps)
    pos = [s for s in ordered if s > 0]
    chosen = {ordered[0], ordered[-1]}
    if pos and n > 2:
        lo, hi = math.log(pos[0]), math.log(pos[-1])
        for i in range(n - 1):
            target = math.exp(lo + (hi - lo) * i / max(1, n - 2))
            chosen.add(min(pos, key=lambda s: abs(math.log(s) - math.log(target))))
    return [steps[s] for s in sorted(chosen)]


def list_branches(repo_id: str) -> list[str]:
    from huggingface_hub import list_repo_refs

    return [b.name for b in list_repo_refs(repo_id).branches]


def resolve_revisions(repo_id: str, spec) -> list[str | None]:
    """spec: None/'main' -> [None]; a list -> as given; {'logspaced': n, 'include': str} -> chosen branches."""
    if spec in (None, "main"):
        return [None]
    if isinstance(spec, list):
        return spec
    return logspaced_revisions(list_branches(repo_id), spec["logspaced"], spec.get("include"))


def purge_revision(repo_id: str, revision: str | None) -> None:
    """Delete one downloaded revision from the local HF cache (checkpoints for 12B models are ~24 GB each)."""
    from huggingface_hub import scan_cache_dir

    cache = scan_cache_dir()
    hashes = [
        rev.commit_hash
        for repo in cache.repos
        if repo.repo_id == repo_id
        for rev in repo.revisions
        if revision is None or revision in rev.refs
    ]
    if hashes:
        cache.delete_revisions(*hashes).execute()


# ---------- choosing trustworthy weight files per revision ----------

WEIGHT_FORMATS = ("st_shards", "st_single", "bin_shards", "bin_single")  # preference order


def weight_file_sets(files: set[str]) -> dict[str, list[str]]:
    """Group a revision's files into the weight formats present (each a list of file names)."""
    sets = {
        "st_single": ["model.safetensors"] if "model.safetensors" in files else [],
        "st_shards": sorted(f for f in files if f.startswith("model-") and f.endswith(".safetensors")),
        "bin_single": ["pytorch_model.bin"] if "pytorch_model.bin" in files else [],
        "bin_shards": sorted(f for f in files if f.startswith("pytorch_model-") and f.endswith(".bin")),
    }
    return {k: v for k, v in sets.items() if v}


def choose_weight_files(hashes: dict[str, dict[str, str]], early_step: int = 1000) -> dict[str, str | None]:
    """Pick, per revision, a weight format whose content is unique to that revision.

    hashes: {revision: {format: content hash}}. Some Hub branches carry stale copies of another checkpoint's
    weights (e.g. Pythia-2.8B: the same model.safetensors and pytorch_model.bin on 14 branches), which transformers
    would load silently. A format's hash is *suspect* if it also appears at another revision, unless all the
    revisions sharing it are early (< early_step) checkpoints: with warmup, the first steps can round to identical
    fp16 weights. Returns {revision: chosen format, or None if every format is suspect (skip that revision)}.
    """
    where: dict[str, list[str]] = {}
    for rev, fmts in hashes.items():
        for h in set(fmts.values()):
            where.setdefault(h, []).append(rev)

    def suspect(h: str) -> bool:
        revs = where[h]
        return len(revs) > 1 and not all((parse_step(r) or 0) < early_step for r in revs)

    return {
        rev: next((f for f in WEIGHT_FORMATS if f in fmts and not suspect(fmts[f])), None)
        for rev, fmts in hashes.items()
    }


def _with_retry(fn, *args, tries: int = 6, wait: float = 95.0, **kw):
    """Call a Hub API function, waiting out HTTP 429 rate limits (anonymous: 500 requests per 5 minutes)."""
    import time

    from huggingface_hub.errors import HfHubHTTPError

    for attempt in range(tries):
        try:
            return fn(*args, **kw)
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) != 429 or attempt == tries - 1:
                raise
            print(f"Hub rate limit; retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)


def audit_weights(repo_id: str, revisions: list[str]) -> tuple[dict[str, list[str] | None], dict]:
    """For each revision, the weight files to load (None = no trustworthy weights). Uses Hub metadata only."""
    from huggingface_hub import HfApi

    api = HfApi()
    sets, hashes = {}, {}
    for rev in revisions:
        sets[rev] = weight_file_sets(set(_with_retry(api.list_repo_files, repo_id, revision=rev)))
        hashes[rev] = {}
        for fmt, files in sets[rev].items():
            infos = sorted(
                _with_retry(api.get_paths_info, repo_id, files, revision=rev), key=lambda i: i.path
            )
            hashes[rev][fmt] = "+".join(i.lfs.sha256 if i.lfs else (i.blob_id or "") for i in infos)
    choice = choose_weight_files(hashes)
    return {rev: (sets[rev][fmt] if fmt else None) for rev, fmt in choice.items()}, hashes
