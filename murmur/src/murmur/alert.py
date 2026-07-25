"""Sound notification for recording limit reached."""

import sys


def play_alert():
    """Play a short beep to signal recording limit."""
    if sys.platform == "win32":
        import winsound
        winsound.Beep(800, 200)
