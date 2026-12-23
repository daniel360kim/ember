import pytest
from estimation.boosts import Boosts, fly, sensor_errors


@pytest.fixture(scope="session")
def boosts() -> Boosts:
    """400 boosts with every sensor error drawn from its usual range."""
    return fly(sensor_errors(400, 3), seed=4)
