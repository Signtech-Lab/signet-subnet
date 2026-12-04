"""Features: video decoding, landmark geometry, crops, files, extractors, pickles.

Validators extract the features of every clip themselves and miners extract
their training data with the same code, so these are the inputs every model
is scored on. The geometry is tested on synthetic landmarks, decoding on
synthetic video, and the full extractor (MediaPipe and DINOv2) only when its
pinned files are present: set SIGNET_TEST_EXTRACTORS to a directory written by
`signet validator extractors`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from signet.features import crops  # noqa: E402
from signet.model.config import STREAM_DIMS, STREAMS  # noqa: E402


def body(nose=(0.5, 0.3), left_shoulder=(0.6, 0.5), right_shoulder=(0.4, 0.5),
         left_wrist=(0.7, 0.8), right_wrist=(0.3, 0.8)) -> np.ndarray:
    pose = np.full((33, 2), 0.5)
    pose[crops.NOSE] = nose
    pose[crops.LEFT_EYE] = (nose[0] + 0.02, nose[1] - 0.02)
    pose[crops.LEFT_SHOULDER], pose[crops.RIGHT_SHOULDER] = left_shoulder, right_shoulder
    pose[13], pose[14] = (0.65, 0.65), (0.35, 0.65)
    pose[crops.LEFT_WRIST], pose[crops.RIGHT_WRIST] = left_wrist, right_wrist
    return pose


def hand_at(x: float, y: float) -> np.ndarray:
    points = np.zeros((21, 2))
    points[:] = (x, y - 0.05)
    points[0] = (x, y)                                   # the wrist
    points[1:, 0] += np.linspace(-0.02, 0.02, 20)
    return points


# ------------------------------------------------------------------ geometry


class TestPose:
    def test_values_are_in_head_units_around_the_nose(self):
        values = crops.normalise_pose(body())
        assert values.shape == (14,)
        # head unit 0.1: the nose sits at the centre horizontally, 0.1 of the
        # 7-unit height below the top (half a unit above the eye).
        assert values[0] == pytest.approx(0.0)
        assert values[1] == pytest.approx(0.07 / 0.7 - 0.5)

    def test_moving_or_scaling_the_signer_changes_nothing(self):
        pose = body()
        moved = pose * 0.5 + np.array([0.2, 0.1])
        assert np.allclose(crops.normalise_pose(pose), crops.normalise_pose(moved))

    def test_coinciding_shoulders_give_no_pose(self):
        assert crops.normalise_pose(body(left_shoulder=(0.5, 0.5), right_shoulder=(0.5, 0.5))) is None


class TestHands:
    def test_each_hand_goes_to_the_nearest_wrist(self):
        left, right = hand_at(0.7, 0.8), hand_at(0.3, 0.8)
        got_left, got_right = crops.match_hands(body(), [right, left])
        assert got_left is left and got_right is right

    def test_a_hand_far_from_both_wrists_is_ignored(self):
        assert crops.match_hands(body(), [hand_at(0.5, 0.1)]) == (None, None)

    def test_one_hand_never_serves_both_sides(self):
        pose = body(left_wrist=(0.52, 0.8), right_wrist=(0.48, 0.8))
        only = hand_at(0.53, 0.8)                         # nearer the left wrist
        assert crops.match_hands(pose, [only]) == (only, None)

    def test_no_hands(self):
        assert crops.match_hands(body(), []) == (None, None)


class TestFaceAndBoxes:
    def test_the_face_nearest_the_nose_is_used(self):
        near, far = np.full((478, 2), 0.5), np.full((478, 2), 0.9)
        near[crops.FACE_NOSE_TIP], far[crops.FACE_NOSE_TIP] = (0.5, 0.31), (0.9, 0.9)
        assert crops.match_face(body(), [far, near]) is near
        assert crops.match_face(body(), []) is None

    def test_boxes_are_square_scaled_and_inside_the_frame(self):
        points = np.array([[0.40, 0.40], [0.50, 0.50]])
        x, y, w, h = crops.square_box(points, 640, 480, 1.5)
        assert w == h
        assert x >= 0 and x + w <= 640 and y >= 0 and y + h <= 480
        assert w > 64 * 1.4                                # 1.5 x the 65-pixel extent

    def test_a_box_at_the_edge_is_moved_inside(self):
        points = np.array([[0.97, 0.97], [0.999, 0.999]])
        x, y, w, h = crops.square_box(points, 200, 200, 1.5)
        assert x + w <= 200 and y + h <= 200

    def test_a_degenerate_box_is_none(self):
        assert crops.square_box(np.array([[0.5, 0.5]]), 640, 480, 1.0) is None

    def test_crops_are_224_square_rgb(self):
        pytest.importorskip("cv2")
        frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        out = crops.crop(frame, (100, 50, 120, 120))
        assert out.shape == (224, 224, 3) and out.dtype == np.uint8
        assert crops.black().sum() == 0


# -------------------------------------------------------------------- video


def write_video(path: Path, *, fps: int, frames: int, size=(64, 48)) -> Path:
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
        for i in range(frames):
            image = np.full((size[1], size[0], 3), (i * 7) % 255, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


class TestVideo:
    def test_30_fps_keeps_every_second_frame(self, tmp_path):
        from signet.features.video import frames

        kept = list(frames(write_video(tmp_path / "a.mp4", fps=30, frames=30), fps=15))
        assert len(kept) == 15
        assert kept[0].shape == (48, 64, 3) and kept[0].dtype == np.uint8

    def test_24_fps_keeps_the_first_frame_at_or_after_each_target(self, tmp_path):
        from signet.features.video import frames

        assert len(list(frames(write_video(tmp_path / "b.mp4", fps=24, frames=48), fps=15))) == 30

    def test_slower_video_keeps_every_frame(self, tmp_path):
        from signet.features.video import frames

        assert len(list(frames(write_video(tmp_path / "c.mp4", fps=10, frames=20), fps=15))) == 20

    def test_long_clips_are_cut(self, tmp_path):
        from signet.features.video import frames

        assert len(list(frames(write_video(tmp_path / "d.mp4", fps=15, frames=40), fps=15,
                               max_frames=25))) == 25

    def test_a_file_that_is_not_video_is_refused(self, tmp_path):
        pytest.importorskip("av")
        from signet.features.video import VideoError, frames

        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"not a video at all" * 100)
        with pytest.raises(VideoError):
            list(frames(bad))


# -------------------------------------------------------------------- files


def streams(frames: int = 4, value: float = 0.25) -> dict[str, np.ndarray]:
    return {s: np.full((frames, STREAM_DIMS[s]), value, dtype=np.float16) for s in STREAMS}


class TestFeatureFiles:
    @pytest.fixture(autouse=True)
    def _needs_safetensors(self):
        pytest.importorskip("safetensors")

    def test_round_trip_and_stable_bytes(self, tmp_path):
        from signet.features import extract

        a = extract.save(tmp_path / "a.safetensors", streams(), source_sha256="ab" * 32)
        b = extract.save(tmp_path / "b.safetensors", streams(), source_sha256="ab" * 32)
        assert a.read_bytes() == b.read_bytes()
        loaded = extract.load(a)
        assert extract.stream_hash(loaded) == extract.stream_hash(streams())

    @pytest.mark.parametrize("change", [
        lambda s: s.pop("face"),
        lambda s: s.__setitem__("face", s["face"][:3]),
        lambda s: s.__setitem__("face", s["face"].astype(np.float32)),
        lambda s: s.__setitem__("body_posture", np.full((4, 14), np.inf, dtype=np.float16)),
        lambda s: [s.__setitem__(k, v[:0]) for k, v in list(s.items())],
    ])
    def test_malformed_features_are_refused(self, change):
        from signet.features.extract import check_features

        bad = streams()
        change(bad)
        with pytest.raises(ValueError):
            check_features(bad)

    def test_a_clip_is_extracted_once_per_source(self, tmp_path):
        from signet.features import extract

        class Counting:
            calls = 0

            def extract(self, video):
                Counting.calls += 1
                return streams(value=Counting.calls)

        video = tmp_path / "clip.mp4"
        video.write_bytes(b"one")
        out = tmp_path / "f" / "clip.safetensors"
        extract.extract_many(Counting(), [(video, out)])
        extract.extract_many(Counting(), [(video, out)])
        assert Counting.calls == 1
        video.write_bytes(b"two")                         # a different clip under the same name
        extract.extract_many(Counting(), [(video, out)])
        assert Counting.calls == 2
        assert float(extract.load(out)["face"][0, 0]) == 2.0


class TestAssets:
    def _directory(self, tmp_path):
        from signet.features import assets

        pins = {}
        for source in assets.SOURCES:
            (tmp_path / source.name).write_bytes(source.name.encode())
            pins[source.name] = assets.file_sha256(tmp_path / source.name)
        return pins

    def test_the_pinned_files_pass(self, tmp_path):
        from signet.features import assets

        assets.check(tmp_path, self._directory(tmp_path))

    def test_a_changed_file_is_refused(self, tmp_path):
        from signet.features import assets

        pins = self._directory(tmp_path)
        (tmp_path / assets.DINO_FACE).write_bytes(b"something else")
        with pytest.raises(assets.AssetError, match="not the pinned"):
            assets.check(tmp_path, pins)

    def test_a_missing_file_is_refused(self, tmp_path):
        from signet.features import assets

        pins = self._directory(tmp_path)
        (tmp_path / assets.POSE_MODEL).unlink()
        with pytest.raises(assets.AssetError, match="missing"):
            assets.check(tmp_path, pins)

    def test_pins_must_cover_every_file(self, tmp_path):
        from signet.features import assets

        pins = self._directory(tmp_path)
        pins.pop(assets.HAND_MODEL)
        with pytest.raises(assets.AssetError, match="every"):
            assets.check(tmp_path, pins)

    def test_the_shipped_pins_cover_every_file(self):
        from signet.common import constants as C
        from signet.features import assets

        assert set(C.FEATURE_FILES_SHA256) == {s.name for s in assets.SOURCES}

    def test_setup_downloads_inside_the_destination(self, tmp_path, monkeypatch):
        # The scratch files live in the destination, so moving them into place
        # never crosses a filesystem (a container's /tmp is often its own mount).
        import hashlib

        from signet.features import assets

        body = b"landmarker"
        monkeypatch.setattr(assets, "SOURCES", (
            assets.Source(assets.POSE_MODEL, "https://example.invalid/pose.task",
                          hashlib.sha256(body).hexdigest(), len(body)),))
        seen = []

        def download(url, dest, *, max_bytes):
            seen.append(Path(dest).parent.parent)
            Path(dest).write_bytes(body)

        dest = tmp_path / "extractors"
        written = assets.setup(dest, download=download)
        assert seen == [dest]
        assert (dest / assets.POSE_MODEL).read_bytes() == body
        assert written == {assets.POSE_MODEL: hashlib.sha256(body).hexdigest()}
        assert [p.name for p in dest.iterdir()] == [assets.POSE_MODEL]

    def test_setup_refuses_a_download_that_is_not_pinned(self, tmp_path, monkeypatch):
        from signet.features import assets

        monkeypatch.setattr(assets, "SOURCES", (
            assets.Source(assets.POSE_MODEL, "https://example.invalid/pose.task", "0" * 64, 10),))

        def download(url, dest, *, max_bytes):
            Path(dest).write_bytes(b"tampered")

        with pytest.raises(assets.AssetError, match="not the file"):
            assets.setup(tmp_path, download=download)
        assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------- torch parts


class TestDinov2:
    def test_a_batch_of_crops_becomes_class_tokens(self):
        torch = pytest.importorskip("torch")
        from signet.features import dinov2

        torch.manual_seed(0)
        model = dinov2.Dinov2Small().eval()
        with torch.inference_mode():
            out = model(torch.randn(2, 3, 224, 224))
        assert out.shape == (2, 384) and torch.isfinite(out).all()

    def test_the_backbone_is_taken_from_the_teacher(self):
        torch = pytest.importorskip("torch")
        from signet.features import dinov2

        state = dinov2.Dinov2Small().state_dict()
        tree = {"teacher": {"backbone": dict(state), "head": {"w": torch.zeros(1)}},
                "student": {"backbone": {"cls_token": torch.ones(1)}}}
        found = dinov2.from_teacher_checkpoint(tree)
        assert set(found) == set(state)
        del tree["teacher"]["backbone"]["norm.weight"]
        with pytest.raises(ValueError, match="lacks"):
            dinov2.from_teacher_checkpoint(tree)


class _Planted:
    """Unpickling this runs a shell command, unless the loader stops it."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


class TestRestrictedUnpickler:
    def test_tensors_load_and_code_does_not_run(self, tmp_path):
        torch = pytest.importorskip("torch")
        from signet.common import torch_checkpoint

        marker = tmp_path / "ran"
        path = tmp_path / "ckpt.pt"
        torch.save({"model": {"w": torch.arange(4.0)}, "args": _Planted(marker)}, path)
        tree = torch_checkpoint.load(path)
        assert not marker.exists()
        assert isinstance(tree["args"], torch_checkpoint.Stub)
        assert torch.equal(torch_checkpoint.tensors(tree)["model.w"], torch.arange(4.0))


@pytest.mark.slow
class TestTheRealExtractor:
    """MediaPipe and DINOv2 on a synthetic clip with nobody in it."""

    def test_shapes_and_repeatability(self, tmp_path):
        directory = os.environ.get("SIGNET_TEST_EXTRACTORS")
        if not directory:
            pytest.skip("set SIGNET_TEST_EXTRACTORS to an extractors directory")
        pytest.importorskip("mediapipe")
        from signet.features.extract import Extractor, check_features, stream_hash

        video = write_video(tmp_path / "empty.mp4", fps=30, frames=12, size=(320, 240))
        with Extractor(Path(directory), device="cpu") as extractor:
            first = extractor.extract(video)
            second = extractor.extract(video)
        assert check_features(first) == 6
        assert stream_hash(first) == stream_hash(second)
        assert not first["body_posture"].any()             # nobody found: zero pose
