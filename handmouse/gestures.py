"""Geometric gesture candidates with no temporal or output state."""

from typing import Mapping

from handmouse.events import Button
from handmouse.features import HandFeatures


def bindings(layer: str) -> dict[int, Button]:
    if layer == "normal":
        return {8: Button.L, 12: Button.R}
    if layer == "extended":
        return {8: Button.M, 12: Button.X1, 16: Button.X2}
    raise ValueError(f"unknown mouse layer: {layer}")


def is_v(hand: HandFeatures, geometry: Mapping[str, float]) -> bool:
    return (
        hand.extended == (True, True, False, False)
        and hand.v_gap >= geometry["v_gap_scales"]
        and min(hand.thumb_distances[8], hand.thumb_distances[12]) >= geometry["pinch_open"]
    )


def is_open_palm(hand: HandFeatures, geometry: Mapping[str, float]) -> bool:
    return (
        all(hand.extended) and hand.thumb_extended
        and hand.palm_spread >= geometry["palm_gap_scales"]
        and min(hand.thumb_distances.values()) >= geometry["pinch_open"]
    )


def mode_candidates(hand: HandFeatures, geometry: Mapping[str, float]) -> tuple[bool, bool]:
    if hand.mode_label is None:
        return is_v(hand, geometry), is_open_palm(hand, geometry)
    open_distance = geometry["pinch_open"]
    return (
        hand.mode_label == "v" and min(hand.thumb_distances[8], hand.thumb_distances[12]) >= open_distance,
        hand.mode_label == "palm" and min(hand.thumb_distances.values()) >= open_distance,
    )
