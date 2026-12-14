from datetime import date

FRIDAY = 4  # date.weekday(): Monday == 0 ... Sunday == 6


def is_first_friday(day: date) -> bool:
    """Return True if `day` is the first Friday of its month."""
    return day.weekday() == FRIDAY and day.day <= 7
