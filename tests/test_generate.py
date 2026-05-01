from pathlib import Path
from pgcaw.generate import generate_to_wav


def test_generation_writes_wav(tmp_path: Path):
    out = tmp_path / "gen.wav"
    generate_to_wav(str(out), length=1024)
    assert out.exists()
    assert out.stat().st_size > 44
