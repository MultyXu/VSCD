"""vscd_pipeline_adapter.py — Bridge between our pipeline's batch format and VSCDSystem.

This module is the single glue layer between:
  - **Our data pipeline** (`VSCDCD` / `build_loaders`) which delivers batches with
    keys ``images (B,N,3,H,W)``, ``change_target (B,N,H,W)``, ``change_valid_mask (B,N,H,W)``.
  - **VSCDSystem** which expects separate ``ref_frames (B,Tr,3,H,W)`` and
    ``qry_frames (B,Tq,3,H,W)`` tensors, SAM-normalized, with ``ref_valid``/``qry_valid``.

All callers (train script, eval wrapper, overfit notebook) import from here so the
conversion logic lives in exactly one place.

Usage
-----
::

    from cd_baselines.VSCD.vscd_pipeline_adapter import (
        build_vscd_system,
        our_batch_to_vscd_inputs,
        vscd_logits_to_change_maps,
        VSCDEvalWrapper,
    )

``sam_root`` / ``sam_ckpt`` have no default here — every caller supplies them
through its config (the repo ships SAM as a submodule at
``third_party/segment-anything``). :func:`build_vscd_system` puts ``cfg.sam_root``
on ``sys.path`` before importing VSCD, and raises a clear error if it is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path bootstrap — add VSCD src so it is importable. SAM is added later, from
# ``cfg.sam_root`` (see ``_ensure_sam_importable`` / ``build_vscd_system``);
# there is deliberately no default/guessed SAM path in this module.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent

_VSCD_SRC = _HERE / "src"
if str(_VSCD_SRC) not in sys.path:
    sys.path.insert(0, str(_VSCD_SRC))

# SAM mean/std used by the original VSCD dataset loader.
_SAM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_SAM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

# ---------------------------------------------------------------------------
# Default config factory
# ---------------------------------------------------------------------------

def make_vscd_cfg(**overrides) -> SimpleNamespace:
    """Build a TrainConfig-compatible namespace for VSCDSystem.

    Our pipeline uses `num_frames_fixed=8` (8 ref + 8 qry = N=16).
    The original VSCD default is 32; we change it here.

    All keys match the fields of `vscd.train.TrainConfig`. ``sam_root`` and
    ``sam_ckpt`` have no usable default — pass them in via ``overrides`` (every
    VSCD config sets them); :func:`build_vscd_system` raises if they are missing.
    """
    defaults = dict(
        # SAM — no default; must be supplied by the caller's config. sam_root
        # points at a segment-anything checkout (the repo ships one as a
        # submodule at third_party/segment-anything); sam_ckpt at the ViT-B .pth.
        sam_root=None,
        sam_ckpt=None,
        # Architecture
        model_type="vit_b",
        # img_size drives both the SAM backbone's pos_embed interpolation
        # (BackboneConfig.image_size) and VSCDSystem's derived patch_hw
        # (patch_hw = img_size // 16, SAM's patch_size is fixed at 16 for
        # every variant) -- no separate patch_hw override needed/read.
        img_size=1024,
        num_frames_fixed=8,
        backbone_chunk=2,
        use_at=True,
        no_at=False,
        mixer_layers=1,
        mixer_heads=8,
        # Frame selection / alignment
        max_msp_len=5,
        diag_delta=2,
        min_msp_len=2,
        logit_tau=-1e9,
        softmax_temp=0.5,
        # Patch matching
        local_k=5,
        topk_ref_per_t=4,
        max_ref_cands_per_t=6,
        no_unfold=False,
        use_unfold=True,    # inverse of no_unfold; VSCDSystem reads this directly
        cp=1.0,
        c=1.0,
        no_cf=False,
        no_csp=False,
        use_cf=True,
        use_csp=True,
        # Training
        lr=1e-4,
        weight_decay=0.05,
        grad_clip=1.0,
        amp=True,
        val_thr=0.5,
        # Memory / gradient checkpointing
        grad_checkpointing=False,
        grad_checkpointing_feat=False,
        # Data (not used by VSCDSystem itself, but kept for consistency)
        data_root="./Data/VSCD",
        split_train="train",
        split_val="test",
        batch_size=1,
        num_workers=0,
        # Output
        out_dir="./runs/vscd_baseline",
        epochs=80,
        resume="",
    )
    defaults.update(overrides)
    # Derive flags that VSCDSystem reads directly.
    defaults["use_at"]  = not defaults.get("no_at", False)
    defaults["use_cf"]  = not defaults.get("no_cf", False)
    defaults["use_csp"] = not defaults.get("no_csp", False)
    defaults["use_unfold"] = not defaults.get("no_unfold", False)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# Build VSCDSystem
# ---------------------------------------------------------------------------

def _ensure_sam_importable(sam_root: Optional[str]) -> None:
    """Put a segment-anything checkout on ``sys.path`` so ``import segment_anything`` works.

    No default is guessed: the repo ships SAM as a submodule at
    ``third_party/segment-anything`` and every VSCD config sets ``sam_root``
    (and ``sam_ckpt``) explicitly, so a missing value is a config error.
    """
    if not sam_root:
        raise ValueError(
            "VSCD needs `sam_root` set to a segment-anything checkout — the repo "
            "ships one as a submodule at third_party/segment-anything. Add "
            "`sam_root` and `sam_ckpt` to the VSCD model config block."
        )
    if sam_root not in sys.path:
        sys.path.insert(0, sam_root)


def build_vscd_system(
    cfg: SimpleNamespace,
    device: torch.device,
    ckpt: Optional[str] = None,
) -> nn.Module:
    """Instantiate VSCDSystem and optionally load a checkpoint.

    Args:
        cfg:    namespace from :func:`make_vscd_cfg`. Must carry ``sam_root``
                and ``sam_ckpt`` (no defaults — supplied via config).
        device: target device.
        ckpt:   path to a VSCD-format checkpoint dict or a bare state_dict.
                If None, the model is freshly initialised (SAM backbone loaded
                from ``cfg.sam_ckpt``).

    Returns:
        VSCDSystem on *device*.
    """
    _ensure_sam_importable(getattr(cfg, "sam_root", None))
    if not getattr(cfg, "sam_ckpt", None):
        raise ValueError(
            "VSCD needs `sam_ckpt` set to the SAM ViT-B checkpoint (.pth). Add "
            "`sam_ckpt` to the VSCD model config block."
        )
    from vscd.train import VSCDSystem, load_ckpt

    model = VSCDSystem(cfg).to(device)

    if ckpt is not None:
        ckpt_path = str(ckpt)
        load_ckpt(ckpt_path, model)

    return model


# ---------------------------------------------------------------------------
# Batch-format adapter: our pipeline → VSCDSystem inputs
# ---------------------------------------------------------------------------

def our_batch_to_vscd_inputs(
    batch: Dict[str, torch.Tensor],
    query_order: str = "auto",
    img_size: int = 1024,
) -> Dict[str, torch.Tensor]:
    """Convert a batch from our pipeline into the format expected by VSCDSystem.

    Our pipeline delivers ``images (B,N,3,H,W)`` in [0,1] with N=2*T where the
    first T slots are the reference session and the last T slots are the query
    session (when ``random_order_swap=False``, i.e. eval).  During training with
    ``random_order_swap=True`` the sessions can be in either order; ``query_order="auto"``
    discovers the query slots by checking which slots have valid change masks.

    Parameters
    ----------
    batch:
        Dict with keys ``images``, ``change_target``, ``change_valid_mask``.
    query_order:
        ``"auto"`` — per-sample: query slots are those where
        ``change_valid_mask[b,n].any()``.  Falls back to ``"last"`` if no valid
        slot is found (e.g. all-invalid debug batch).  Only meaningful when
        exactly one of the two sessions carries valid masks (e.g. VSCD, whose
        reference session is all-invalid) — on datasets where *both* sessions
        are labeled (e.g. HSSD_CD), every slot is "valid" and this mode
        degenerates (``Tr=0``); use ``"first"``/``"last"`` explicitly instead.
        ``"last"`` — deterministic: last N//2 slots are query; first N//2 are ref.
        Use ``"last"`` at eval time when ``random_order_swap=False``.
        ``"first"`` — deterministic: first N//2 slots are query; last N//2 are
        ref.  The mirror image of ``"last"``, used to supervise/predict the
        other session on datasets where both sessions carry real labels.
    img_size:
        Expected spatial size.  Frames must already be exactly
        ``img_size × img_size`` — a mismatch raises immediately rather than
        being silently resized.  If this fires, check the dataset config:
        ``image_resolution=img_size`` and ``force_aspect_ratio=1`` must be set
        (with ``aspect_ratio_range`` unset/``None`` on VSCD's
        ``train_data``/``val_data`` block) so ``BaseCDDataset._finalize``
        actually produces square frames.

    Returns
    -------
    Dict with:
        ref_frames   (B, Tr, 3, img_size, img_size) — SAM-normalized.
        qry_frames   (B, Tq, 3, img_size, img_size) — SAM-normalized.
        qry_masks    (B, Tq, 1, img_size, img_size) — float32 binary.
        ref_valid    (B, Tr) bool — all True.
        qry_valid    (B, Tq) bool — all True.
        qry_idx      List[List[int]] — per-sample slot indices of the query frames.
    """
    images      = batch["images"]           # (B, N, 3, H, W)  float32 [0,1]
    change_target = batch["change_target"]  # (B, N, H, W)
    valid_mask  = batch["change_valid_mask"]  # (B, N, H, W) bool
    B, N, C, H, W = images.shape
    T = N // 2

    assert H == img_size and W == img_size, (
        f"our_batch_to_vscd_inputs expected square {img_size}x{img_size} input, "
        f"got {H}x{W}. Check the dataset config: image_resolution={img_size} and "
        f"force_aspect_ratio=1 (with aspect_ratio_range unset/None for VSCD's "
        f"train_data/val_data block) must be set so BaseCDDataset._finalize "
        f"produces square frames."
    )

    # --- SAM normalize: images are in [0, 1], convert to ImageNet stats ---
    mean = _SAM_MEAN.to(images.device, images.dtype)
    std  = _SAM_STD.to(images.device, images.dtype)
    images_norm = (images - mean) / std  # (B, N, 3, H, W)

    # --- Determine query/ref split per sample ---
    qry_idx: List[List[int]] = []
    ref_idx: List[List[int]] = []
    for b in range(B):
        if query_order == "auto":
            q = [n for n in range(N) if valid_mask[b, n].any()]
            if not q:
                q = list(range(T, N))   # fallback: last T
            r = [n for n in range(N) if n not in set(q)]
        elif query_order == "first":
            q = list(range(T))
            r = list(range(T, N))
        else:  # "last"
            q = list(range(T, N))
            r = list(range(T))
        qry_idx.append(q)
        ref_idx.append(r)

    # All samples must have the same T for stacking (guaranteed by DynamicBatchSampler).
    Tr = len(ref_idx[0])
    Tq = len(qry_idx[0])

    ref_frames = torch.stack(
        [images_norm[b, ref_idx[b]] for b in range(B)], dim=0
    )  # (B, Tr, 3, H, W)
    qry_frames = torch.stack(
        [images_norm[b, qry_idx[b]] for b in range(B)], dim=0
    )  # (B, Tq, 3, H, W)
    qry_masks = torch.stack(
        [change_target[b, qry_idx[b]] for b in range(B)], dim=0
    ).unsqueeze(2)  # (B, Tq, 1, H, W)

    ref_valid = torch.ones(B, Tr, dtype=torch.bool, device=images.device)
    qry_valid = torch.ones(B, Tq, dtype=torch.bool, device=images.device)

    return {
        "ref_frames": ref_frames,
        "qry_frames": qry_frames,
        "qry_masks":  qry_masks,
        "ref_valid":  ref_valid,
        "qry_valid":  qry_valid,
        "qry_idx":    qry_idx,
    }


# ---------------------------------------------------------------------------
# Convert VSCDSystem outputs → our pipeline's change map format
# ---------------------------------------------------------------------------

def vscd_logits_to_change_maps(
    outputs: Dict[str, torch.Tensor],
    N: int,
    qry_idx: List[List[int]],
    target_hw: Optional[Tuple[int, int]] = None,
    return_logits: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Convert ``outputs["Mfuse_logits"] (B, Tq, 1, H_pred, W_pred)`` to
    ``change_logits`` and ``change_prob`` in ``(B, N, H, W)`` format.

    Query slots are scattered to their original positions; reference slots
    predict ``prob ≈ 0`` (equivalent to a large-negative logit).

    Parameters
    ----------
    outputs:    VSCDSystem forward dict.
    N:          Total frame count (ref + qry).
    qry_idx:    Per-sample query slot indices, from :func:`our_batch_to_vscd_inputs`.
    target_hw:  Optional ``(H, W)`` to resize predictions to (e.g. ``(512, 512)``
                for metric computation).  If None, keeps the model's output resolution.
    return_logits:
        If False, skip materializing the full ``(B, N, H, W)`` logits tensor
        (only ``change_prob`` is built) — saves one full-resolution float
        tensor per call. ``val_epoch`` only consumes ``change_prob``, so eval
        callers should pass ``False``.

    Returns
    -------
    change_logits   (B, N, H, W) float32, or ``None`` if ``return_logits=False``
    change_prob     (B, N, H, W) float32 — sigmoid of change_logits
    """
    Mfuse = outputs["Mfuse_logits"]  # (B, Tq, 1, H_pred, W_pred)
    B, Tq, _, H_pred, W_pred = Mfuse.shape

    if target_hw is not None:
        H_out, W_out = target_hw
        Mfuse_4d = Mfuse.view(B * Tq, 1, H_pred, W_pred)
        Mfuse_4d = F.interpolate(Mfuse_4d, size=(H_out, W_out),
                                 mode="bilinear", align_corners=False)
        Mfuse = Mfuse_4d.view(B, Tq, 1, H_out, W_out)
    else:
        H_out, W_out = H_pred, W_pred

    if return_logits:
        NEG_INF = torch.finfo(Mfuse.dtype).min
        logits = Mfuse.new_full((B, N, H_out, W_out), NEG_INF)
        for b in range(B):
            for t, n in enumerate(qry_idx[b]):
                logits[b, n] = Mfuse[b, t, 0]
        prob = torch.sigmoid(logits)
        return logits, prob

    # Build change_prob directly without allocating a full logits tensor.
    prob = Mfuse.new_zeros((B, N, H_out, W_out))
    Mfuse_prob = torch.sigmoid(Mfuse)
    for b in range(B):
        for t, n in enumerate(qry_idx[b]):
            prob[b, n] = Mfuse_prob[b, t, 0]
    return None, prob


# ---------------------------------------------------------------------------
# Eval wrapper: model(images) → {change_prob, change_logits}
# ---------------------------------------------------------------------------

class VSCDEvalWrapper(nn.Module):
    """Wraps VSCDSystem for use in our eval pipeline.

    - Registered in MODEL_REGISTRY under ``"vscd"``.
    - forward(images) assumes ``query_order="last"`` (eval with swap off), i.e.
      only the last N//2 slots (the query session) get a real prediction; the
      first N//2 (reference) slots predict prob≈0. This matches VSCD's native,
      query-only contract and is the correct/fair mode for datasets like VSCD
      where only the query session carries GT.
    - ``two_way=True`` additionally runs the model with ``query_order="first"``
      and merges the two passes so *both* sessions get a real prediction —
      needed for datasets that label both sessions (e.g. HSSD_CD), so VSCD is
      scored on equal footing with models (like VGGTOmegaCD) that predict every
      frame. Each pass only fills its own query slots, so the union covers all
      N slots with no overlap; when ``two_way=False`` behavior is unchanged.
    - Returns ``change_prob (B,N,H,W)`` and ``change_logits (B,N,H,W)`` at the
      model's native output resolution (1024×1024 for SAM ViT-B).
    - Metric-resolution downsampling (e.g. 1024→512) is applied centrally by
      ``val_epoch`` via its ``eval_resolution`` parameter.
    """

    def __init__(
        self,
        vscd_system: nn.Module,
        num_frames_fixed: int = 8,
        img_size: int = 1024,
        two_way: bool = False,
    ):
        super().__init__()
        self.vscd = vscd_system
        self.num_frames_fixed = num_frames_fixed
        self.img_size = img_size
        self.two_way = two_way

    def _run_direction(
        self, images: torch.Tensor, query_order: str
    ) -> torch.Tensor:
        """Run one direction, returning ``change_prob (B, N, H, W)`` with only
        that direction's query slots filled (all other slots are prob≈0)."""
        B, N, C, H, W = images.shape
        T = N // 2
        dummy_target = images.new_zeros(B, N, H, W)
        dummy_valid  = images.new_zeros(B, N, H, W, dtype=torch.bool)
        if query_order == "first":
            dummy_valid[:, :T] = True
        else:  # "last"
            dummy_valid[:, T:] = True

        batch = {
            "images":             images,
            "change_target":      dummy_target,
            "change_valid_mask":  dummy_valid,
        }
        vscd_in = our_batch_to_vscd_inputs(batch, query_order=query_order,
                                           img_size=self.img_size)

        outputs = self.vscd(
            vscd_in["ref_frames"],
            vscd_in["qry_frames"],
            ref_valid=vscd_in["ref_valid"],
            qry_valid=vscd_in["qry_valid"],
        )

        # val_epoch only consumes change_prob; skip materializing the full
        # (B,N,1024,1024) change_logits tensor to save eval-time VRAM.
        _, change_prob = vscd_logits_to_change_maps(
            outputs, N, vscd_in["qry_idx"],
            target_hw=None,  # keep native 1024; metric resize happens in val_epoch
            return_logits=False,
        )
        return change_prob

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, C, H, W = images.shape
        T = N // 2

        change_prob = self._run_direction(images, query_order="last")
        if self.two_way:
            # Union the two passes: each only fills its own query slots (the
            # other half is prob≈0 in that pass), so a plain sum is exact.
            change_prob_first = self._run_direction(images, query_order="first")
            change_prob = change_prob.clone()
            change_prob[:, :T] = change_prob_first[:, :T]

        return {"change_prob": change_prob}
