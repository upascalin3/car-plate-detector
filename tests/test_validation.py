import re

from car_plate.temporal import TemporalConfig, TemporalPlateConfirmer, majority_vote
from car_plate.validation import ValidationConfig, extract_valid_plate


def test_extract_valid_plate_default_pattern():
    assert extract_valid_plate("RAA123B") == "RAA123B"
    assert extract_valid_plate("xx RAA123B yy") == "RAA123B"
    assert extract_valid_plate("RAA-123B") == "RAA123B"
    assert extract_valid_plate("nope") is None


def test_extract_valid_plate_custom_pattern():
    cfg = ValidationConfig(pattern=re.compile(r"[A-Z]{2}[0-9]{2}"))
    assert extract_valid_plate("ab12", cfg) == "AB12"


def test_majority_vote():
    assert majority_vote([]) is None
    assert majority_vote(["A"]) == "A"
    assert majority_vote(["A", "B", "A"]) == "A"


def test_temporal_confirmer_cooldown_and_dedup(tmp_path):
    t = {"now": 1000.0}

    def now():
        return t["now"]

    csv_path = str(tmp_path / "plates.csv")
    confirmer = TemporalPlateConfirmer(
        TemporalConfig(buffer_size=3, cooldown_seconds=10, csv_path=csv_path),
        now=now,
        format_ts=lambda _: "TS",
    )

    confirmed, saved = confirmer.update("RAA123B")
    assert confirmed == "RAA123B"
    assert saved is True

    t["now"] += 1
    confirmed, saved = confirmer.update("RAA123B")
    assert confirmed == "RAA123B"
    assert saved is False

    t["now"] += 11
    confirmed, saved = confirmer.update("RAA123B")
    assert confirmed == "RAA123B"
    assert saved is False  # same plate, even after cooldown

    t["now"] += 11
    confirmed, saved = confirmer.update("RAB123B")
    assert confirmed in {"RAA123B", "RAB123B"}
    # push majority to new plate
    confirmer.update("RAB123B")
    t["now"] += 11
    confirmed, saved = confirmer.update("RAB123B")
    assert confirmed == "RAB123B"
    assert saved is True

