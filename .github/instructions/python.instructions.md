---
applyTo: "picpick/**/*.py,tests/**/*.py"
---
- Type-hint all public functions; prefer `Protocol` interfaces from `docs/SPEC_V2.md` section 8.
- Heavy imports (`torch`, `open_clip`, `insightface`, `mediapipe`, `cv2` in non-core paths) are imported lazily inside functions so the core and tests import without them.
- Code that needs a GPU model sits behind an interface with a fake implementation for tests.
- Use `pytest`; fixtures generate synthetic images with Pillow into `tmp_path`. No test may depend on network, GPU, or real photos.
- Never use bare `except:`; catch specific exceptions and record per-file failures instead of aborting a batch.
