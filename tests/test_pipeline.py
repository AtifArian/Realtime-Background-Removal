"""Checks that need no GPU, model weights or footage. Run: python -m pytest"""

import cv2
import numpy as np
import pytest

from run import resolve_video_target
from src.composite import check_unique_stems, resize_cover_crop, verify_output_video
from src.evaluate_benchmark import pair_by_stem


@pytest.fixture
def videos(tmp_path):
    for name in ("dance.mp4", "wedding_final.mp4", "My Clip.mp4"):
        (tmp_path / name).touch()
    return tmp_path


@pytest.mark.parametrize("query", ["dance.mp4", "dance", "DANCE.MP4"])
def test_resolves_name_stem_and_case(videos, query):
    assert resolve_video_target(query, [videos]).name.lower() == "dance.mp4"


def test_resolves_name_with_spaces(videos):
    assert resolve_video_target("my clip", [videos]).name.lower() == "my clip.mp4"


@pytest.mark.parametrize("query", ["interview.mp4", "meeting.mp4", "dence.mp4", "dance.mov"])
def test_never_substitutes_a_similar_video(videos, query):
    assert resolve_video_target(query, [videos]) is None


def test_missing_explicit_path_is_not_matched_by_name(videos):
    assert resolve_video_target("some/other/folder/dance.mp4", [videos]) is None


@pytest.mark.parametrize("src_w, src_h", [(1920, 1080), (300, 900), (641, 359)])
def test_cover_crop_fills_target_exactly(src_w, src_h):
    image = np.zeros((src_h, src_w, 3), np.uint8)
    assert resize_cover_crop(image, 640, 360).shape == (360, 640, 3)


def write_video(path, frames, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()


def test_verify_accepts_short_plain_video(tmp_path):
    write_video(tmp_path / "ok.mp4", 5)
    assert verify_output_video(tmp_path / "ok.mp4", 5, 64, 48)[1] == 5


def test_verify_rejects_missing_frames(tmp_path):
    write_video(tmp_path / "short.mp4", 5)
    with pytest.raises(ValueError, match="frame"):
        verify_output_video(tmp_path / "short.mp4", 9, 64, 48)


def test_backgrounds_sharing_an_output_name_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="office"):
        check_unique_stems([tmp_path / "office.png", tmp_path / "office.jpg"])


def test_png_predictions_pair_with_jpg_ground_truth(tmp_path):
    pred, true = tmp_path / "pred", tmp_path / "true"
    pred.mkdir(), true.mkdir()
    for i in range(2):
        (pred / f"{i:04d}.png").touch()
        (true / f"{i:04d}.jpg").touch()
    pairs = pair_by_stem(pred, true)
    assert [(p.name, t.name) for p, t in pairs] == [("0000.png", "0000.jpg"), ("0001.png", "0001.jpg")]


def test_incomplete_predictions_are_rejected(tmp_path):
    pred, true = tmp_path / "pred", tmp_path / "true"
    pred.mkdir(), true.mkdir()
    (pred / "0000.png").touch()
    (true / "0000.jpg").touch()
    (true / "0001.jpg").touch()
    with pytest.raises(FileNotFoundError, match="0001"):
        pair_by_stem(pred, true)
