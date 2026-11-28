"""Route the stock public instructions using only words visible to the student."""

import re


def routing(instruction):
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    if {"nut", "hole"} <= words and words & {"bolt", "bolts"}:
        return "fixture"
    if "tray" in words:
        if "washer" in words:
            return "washer_to_tray"
        if "bolt" in words:
            return "bolt_to_tray"
    return "unknown"
