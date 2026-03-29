import pytest
from sentiment_engine.data import load_data

def test_data_ingestion():
    """Verify that the online dataset ingestion is functional."""
    df = load_data()
    assert df is not None
    assert not df.empty
    assert 'text' in df.columns