from pgcaw.train import run_smoke_train


def test_smoke_training_on_synthetic_audio():
    trainer = run_smoke_train(steps=1, length=1024)
    assert trainer is not None
