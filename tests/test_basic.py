from src.data_generator import generate

def test():
    df = generate(n_tx=50)
    assert len(df)==50