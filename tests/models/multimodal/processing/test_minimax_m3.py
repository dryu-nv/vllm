# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MiniMax-M3 VL preprocessing (sglang-aligned size spec).

These exercise the vendored processor directly (no checkpoint / GPU needed) and
pin the `compute_aligned_size` / `resolve_max_long_side_pixel` contract
against the sglang reference algorithm
(`python/sglang/srt/multimodal/processors/minimax_m3_vl.py`).

The processor-level tests at the end build a checkpoint-free model directory so
they can go through the full multimodal processor, including the processor
cache.
"""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from transformers import MiniMaxM3VLConfig, TokenizersBackend
from transformers.video_utils import VideoMetadata

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
from vllm.transformers_utils.processors.minimax_m3 import (
    MIN_SHORT_SIDE_PIXEL,
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLVideoProcessor,
    MiniMaxVLProcessor,
    compute_aligned_size,
    resolve_max_long_side_pixel,
)

FACTOR = 28  # patch_size * merge_size
PATCH_SIZE = 14
MERGE2 = 2**2  # merge_size ** 2

# detail -> max_long_side_pixel, per the size spec.
IMAGE_DETAIL_CAPS = {"low": 672, "auto": 2016, "high": 3584}
VIDEO_DETAIL_CAPS = {"low": 504, "auto": 672, "high": 2188}


def _merged_tokens(grid_thw) -> int:
    return int(grid_thw.prod()) // MERGE2


# --------------------------------------------------------------------------- #
# compute_aligned_size: floor layers / ceil-align / long-side cap
# --------------------------------------------------------------------------- #
def test_compute_aligned_size_enlarges_short_side():
    # (200, 40) hits both floors: area 8000 < 168**2 scales to (376, 76); the
    # short-side floor then scales by 168/76, where ceil(76 * 168/76) = 169
    # (float overshoot) aligns up to 196, and 832 aligns up to 840.
    h, w = compute_aligned_size(200, 40, FACTOR, max_long_side_pixel=1008)
    assert (h, w) == (840, 196)
    assert h % FACTOR == 0 and w % FACTOR == 0


def test_compute_aligned_size_shrinks_over_cap_isotropically():
    # Long side 2048 ceil-aligns to 2072 > cap -> integer aspect-ratio
    # scale-back to (1008, 504), already factor-aligned.
    h, w = compute_aligned_size(2048, 1024, FACTOR, max_long_side_pixel=1008)
    assert (h, w) == (1008, 504)


def test_compute_aligned_size_rejects_extreme_aspect_ratio():
    with pytest.raises(ValueError, match="aspect ratio"):
        compute_aligned_size(20001, 100, FACTOR, max_long_side_pixel=1008)


# --------------------------------------------------------------------------- #
# resolve_max_long_side_pixel: detail tiers and explicit override
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("detail", "expected"),
    [("low", 672), ("auto", 2016), ("high", 3584), (None, 2016)],
)
def test_resolve_max_long_side_pixel_image(detail, expected):
    assert resolve_max_long_side_pixel(detail, None, modality="image") == expected


@pytest.mark.parametrize(
    ("detail", "expected"),
    [("low", 504), ("auto", 672), ("high", 2188), (None, 672)],
)
def test_resolve_max_long_side_pixel_video(detail, expected):
    assert resolve_max_long_side_pixel(detail, None, modality="video") == expected


@pytest.mark.parametrize("modality", ["image", "video"])
def test_resolve_max_long_side_pixel_explicit_overrides_detail(modality):
    assert resolve_max_long_side_pixel("high", 1024, modality=modality) == 1024
    assert resolve_max_long_side_pixel(None, 1024, modality=modality) == 1024


def test_processor_default_caps():
    assert MIN_SHORT_SIDE_PIXEL == 168
    assert MiniMaxM3VLImageProcessor().max_long_side_pixel == 2016
    assert MiniMaxM3VLVideoProcessor().max_long_side_pixel == 672


# --------------------------------------------------------------------------- #
# Image processor end to end: grid/patch-counter consistency and token counts
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def square_image() -> torch.Tensor:
    # 4096x4096 so detail="high" actually reaches the 3584 cap (a 2048x2048
    # image only ceil-aligns to 2072 and never upscales).
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 255, (3, 4096, 4096), dtype=torch.uint8, generator=g)


@pytest.mark.parametrize("detail", ["low", "auto", "high"])
def test_image_preprocess_grid_matches_patch_counter(detail, square_image):
    proc = MiniMaxM3VLImageProcessor()
    cap = IMAGE_DETAIL_CAPS[detail]

    out = proc.preprocess([square_image], detail=detail, return_tensors="pt")
    grid_thw = out["image_grid_thw"][0]

    patches = proc.get_number_of_image_patches(
        4096, 4096, images_kwargs={"max_long_side_pixel": cap}
    )
    assert int(grid_thw.prod()) == patches

    # Cross-check against compute_aligned_size: the square long side lands
    # exactly on the cap, giving (cap / patch_size) ** 2 patches.
    assert compute_aligned_size(4096, 4096, FACTOR, max_long_side_pixel=cap) == (
        cap,
        cap,
    )
    assert patches == (cap // PATCH_SIZE) ** 2


def test_image_tokens_increase_with_detail(square_image):
    proc = MiniMaxM3VLImageProcessor()
    counts = [
        _merged_tokens(
            proc.preprocess([square_image], detail=detail, return_tensors="pt")[
                "image_grid_thw"
            ][0]
        )
        for detail in ("low", "auto", "high")
    ]
    # (cap / patch_size) ** 2 / merge_size**2 for caps 672 / 2016 / 3584.
    assert counts == [576, 5184, 16384]
    assert counts[0] < counts[1] < counts[2]


def test_image_preprocess_explicit_cap_overrides_detail(square_image):
    proc = MiniMaxM3VLImageProcessor()
    out = proc.preprocess(
        [square_image],
        detail="high",
        max_long_side_pixel=672,
        return_tensors="pt",
    )
    # The explicit cap wins over detail="high" -> same grid as detail="low".
    assert _merged_tokens(out["image_grid_thw"][0]) == 576


# --------------------------------------------------------------------------- #
# Video processor: volumetric (frames * h * w) cap raises unconditionally
# --------------------------------------------------------------------------- #
def test_video_volume_cap_raises_by_default():
    proc = MiniMaxM3VLVideoProcessor()
    # Default cap 672: 700 frames * 672 * 672 = 316,108,800 > 301,056,000.
    # The volumetric cap raises even without any detail/max_long_side_pixel
    # override.
    video = torch.randint(0, 255, (700, 3, 672, 672), dtype=torch.uint8)
    with pytest.raises(ValueError, match="max_total_pixels"):
        proc.preprocess(videos=[video], return_tensors="pt")


# --------------------------------------------------------------------------- #
# Full processor: timestamps and the processor cache
# --------------------------------------------------------------------------- #
def _metadata(fps, frames_indices):
    return {
        "fps": fps,
        "frames_indices": frames_indices,
        "total_num_frames": 12,
    }


@pytest.fixture(scope="module")
def tokenizer():
    special_tokens = [
        "<unk>",
        "]<]image[>[",
        "]<]video[>[",
        "]<]start of image[>[",
        "]<]end of image[>[",
    ]
    backend = Tokenizer(BPE(unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = ByteLevelDecoder()
    backend.train_from_iterator(
        ["]<]video[>[Describe this video.", "A short clip."],
        BpeTrainer(
            vocab_size=512,
            special_tokens=special_tokens,
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=special_tokens[1:],
    )


@pytest.fixture(scope="module")
def hf_processor(tokenizer):
    return MiniMaxVLProcessor(
        image_processor=MiniMaxM3VLImageProcessor(),
        tokenizer=tokenizer,
        video_processor=MiniMaxM3VLVideoProcessor(),
    )


@pytest.fixture(scope="module")
def mm_processor(tmp_path_factory, tokenizer, hf_processor):
    tmp_path = tmp_path_factory.mktemp("minimax_m3_processor")
    hf_processor.save_pretrained(tmp_path)
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config={"vocab_size": len(tokenizer), "hidden_size": 8},
        vision_config={"hidden_size": 8},
    ).save_pretrained(tmp_path)

    return MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(
            str(tmp_path),
            max_model_len=4096,
            limit_mm_per_prompt={"image": 1, "video": 1},
        )
    )


def _process(mm_processor, metadata, cache=None):
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    return mm_processor(
        "]<]video[>[",
        mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        cache=cache,
    )


@pytest.mark.parametrize("fps", [0.0, 2.0])
def test_video_cache_miss_preserves_metadata(
    mm_processor, hf_processor, tokenizer, fps
):
    metadata = _metadata(fps, [0, 3, 6, 9])
    reference = _process(mm_processor, metadata)
    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)
    cached = _process(mm_processor, metadata, cache)
    assert cached["prompt_token_ids"] == reference["prompt_token_ids"]

    expected_timestamps = fps > 0
    text = tokenizer.decode(reference["prompt_token_ids"])
    assert ("seconds" in text) is expected_timestamps

    out = hf_processor(
        text="]<]video[>[",
        videos=[np.zeros((4, 28, 28, 3), dtype=np.uint8)],
        video_metadata=[VideoMetadata(**metadata)],
        return_tensors="pt",
    )
    text = tokenizer.decode(out["input_ids"][0])
    assert ("seconds" in text) is expected_timestamps


@pytest.mark.parametrize("modality", ["image", "video"])
def test_explicit_resize(mm_processor, modality):
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    item = frames[0] if modality == "image" else frames

    def process(**kwargs):
        return mm_processor(
            f"]<]{modality}[>[",
            mm_items=mm_processor.info.parse_mm_data({modality: [item]}),
            hf_processor_mm_kwargs=kwargs,
        )

    assert process(do_resize=True)["prompt_token_ids"] == process()["prompt_token_ids"]
    with pytest.raises(ValueError, match="do_resize=True"):
        process(do_resize=False)


@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("image_resize", [False, True])
def test_image_override_preserves_video_resize(mm_processor, with_image, image_resize):
    frames = np.full((4, 28, 28, 3), 80, dtype=np.uint8)
    data = {"video": [frames]}
    prompt = "]<]video[>["
    if with_image:
        data["image"] = [frames[0]]
        prompt = "]<]image[>[" + prompt

    def process(opts, cache=None):
        return mm_processor(
            prompt,
            mm_items=mm_processor.info.parse_mm_data(data),
            hf_processor_mm_kwargs=opts,
            cache=cache,
        )

    default = process({})
    override = {"images_kwargs": {"do_resize": image_resize}}
    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)
    first = process(override, cache)
    second = process({}, cache)
    assert first["mm_hashes"]["video"] == second["mm_hashes"]["video"]
    assert second["prompt_token_ids"] == default["prompt_token_ids"]
    assert first["mm_placeholders"]["video"][0].get_num_embeds() == 72
    if with_image:
        assert first["mm_placeholders"]["image"][0].get_num_embeds() == (
            36 if image_resize else 1
        )
        assert second["mm_placeholders"]["image"][0].get_num_embeds() == 36


@pytest.mark.parametrize("scope", ["images_kwargs", "videos_kwargs"])
def test_shared_cap_survives_partial_hit(mm_processor, scope):
    frames = np.full((4, 196, 196, 3), 80, dtype=np.uint8)
    info = mm_processor.info
    kw = {"max_long_side_pixel": 168, scope: {"max_long_side_pixel": 196}}
    data = {"image": [frames[0]], "video": [frames]}

    def process(selected, cache=None):
        prompt = "".join(f"]<]{modality}[>[" for modality in selected)
        return mm_processor(
            prompt,
            mm_items=info.parse_mm_data(selected),
            hf_processor_mm_kwargs=kw,
            cache=cache,
        )

    cache = MultiModalProcessorOnlyCache(info.ctx.model_config)
    cold = process(data)
    process({"video": data["video"]}, cache)
    assert cache.is_cached_item(cold["mm_hashes"]["video"][0])
    assert not cache.is_cached_item(cold["mm_hashes"]["image"][0])
    warm = process(data, cache)
    expected = (49, 72) if scope == "images_kwargs" else (36, 98)
    dims = dict(image_width=196, image_height=196, mm_kwargs=kw)
    predicted = (
        info.get_num_image_tokens(image_processor=info.get_image_processor(), **dims),
        info.get_num_video_tokens(
            image_processor=info.get_video_processor(), num_frames=4, **dims
        ),
    )

    def counts(out):
        return tuple(out["mm_placeholders"][m][0].get_num_embeds() for m in data)

    assert cold["mm_hashes"] == warm["mm_hashes"]
    assert counts(cold) == counts(warm) == expected == predicted


@pytest.mark.parametrize("scope", ["images_kwargs", "videos_kwargs"])
def test_scoped_resize_opt_out_token_count(mm_processor, scope):
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    info = mm_processor.info
    opts = {scope: {"do_resize": False}}
    data = {"image": [frames[0]], "video": [frames]}
    out = mm_processor(
        "]<]image[>[]<]video[>[",
        mm_items=info.parse_mm_data(data),
        hf_processor_mm_kwargs=opts,
    )
    dims = dict(image_width=28, image_height=28, mm_kwargs=opts)
    predicted = (
        info.get_num_image_tokens(image_processor=info.get_image_processor(), **dims),
        info.get_num_video_tokens(
            image_processor=info.get_video_processor(), num_frames=4, **dims
        ),
    )
    expected = (1, 72) if scope == "images_kwargs" else (36, 2)
    assert (
        tuple(out["mm_placeholders"][kind][0].get_num_embeds() for kind in data)
        == expected
    )
    assert predicted == expected


@pytest.mark.parametrize("resize,side", [(False, 28), (True, 168)])
def test_video_volume_limit_uses_effective_dimensions(resize, side):
    video = torch.zeros((4, 3, 28, 28), dtype=torch.uint8)
    pixels = 4 * side * side
    proc = MiniMaxM3VLVideoProcessor()
    proc.max_total_pixels = pixels
    out = proc.preprocess(videos=[video], do_resize=resize, return_tensors="pt")
    assert _merged_tokens(out["video_grid_thw"][0]) == 2 * (side // FACTOR) ** 2
    proc.max_total_pixels = pixels - 1
    with pytest.raises(ValueError, match="max_total_pixels"):
        proc.preprocess(videos=[video], do_resize=resize, return_tensors="pt")


@pytest.mark.parametrize("scope", ["images_kwargs", "videos_kwargs"])
def test_configured_resize_precedence(mm_processor, scope):
    config = ModelConfig(
        mm_processor.info.ctx.model_config.model,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs={scope: {"do_resize": False}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    data = {"image": [frames[0]], "video": [frames]}
    cache = MultiModalProcessorOnlyCache(config)

    def counts(opts):
        out = processor(
            "]<]image[>[]<]video[>[",
            mm_items=processor.info.parse_mm_data(data),
            hf_processor_mm_kwargs=opts,
            cache=cache,
        )
        return tuple(out["mm_placeholders"][m][0].get_num_embeds() for m in data)

    expected = (1, 72) if scope == "images_kwargs" else (36, 2)
    assert counts({}) == expected
    assert counts({"do_resize": True}) == (36, 72)
    assert counts({"do_resize": True, scope: {"do_resize": False}}) == expected
    assert counts({}) == expected


@pytest.mark.parametrize("modality,side", [("image", 3584), ("video", 2184)])
def test_unresized_grid_matches_profile_bounds(modality, side):
    def process(width):
        frame = torch.zeros((3, FACTOR, width), dtype=torch.uint8)
        if modality == "image":
            return MiniMaxM3VLImageProcessor().preprocess([frame], do_resize=False)
        return MiniMaxM3VLVideoProcessor().preprocess(
            videos=[frame.repeat(4, 1, 1, 1)], do_resize=False
        )

    assert process(side)[f"{modality}_grid_thw"][0][-1] == side // PATCH_SIZE
    for width in (FACTOR + 2, side + FACTOR):
        with pytest.raises(ValueError, match="do_resize=False"):
            process(width)
