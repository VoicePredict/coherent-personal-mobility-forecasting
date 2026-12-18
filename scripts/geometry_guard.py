"""Audit grid reachability separately from the rendered route endpoint."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def beam_reached_destination(
    model: Any,
    grid_model: Any,
    *,
    start_cell: str,
    destination_cell: str,
    max_steps: int,
    beam_width: int,
) -> tuple[bool, float]:
    """Repeat the frozen beam before its synthetic endpoint append."""
    beam: list[tuple[list[str], float]] = [([start_cell], 1.0)]
    completed: list[tuple[list[str], float]] = []
    for _ in range(max(1, int(max_steps))):
        expanded: list[tuple[list[str], float]] = []
        for path, score in beam:
            current = path[-1]
            if current == destination_cell:
                completed.append((path, score))
                expanded.append((path, score))
                continue
            transitions = model.transition_probabilities(grid_model, current)
            for dst, probability, _ in transitions[: max(1, int(beam_width))]:
                loop_penalty = 0.65 if dst in path else 1.0
                expanded.append((path + [dst], score * probability * loop_penalty))
        if not expanded:
            break
        expanded.sort(key=lambda item: item[1], reverse=True)
        beam = expanded[: max(1, int(beam_width))]
        completed.extend(item for item in beam if item[0][-1] == destination_cell)

    pool = completed if completed else beam
    if not pool:
        end_cell = start_cell
    else:

        def final_score(item: tuple[list[str], float]) -> float:
            path, score = item
            end_x, end_y = model.grid_cell_center_xy(grid_model, path[-1])
            dst_x, dst_y = model.grid_cell_center_xy(grid_model, destination_cell)
            distance_penalty = math.exp(
                -model.euclid(end_x, end_y, dst_x, dst_y) / max(1.0, grid_model.cell_size_m)
            )
            destination_bonus = 1.0 if path[-1] == destination_cell else 0.5
            return score * (0.5 + 0.5 * distance_penalty) * destination_bonus

        end_cell = max(pool, key=final_score)[0][-1]
    reached = end_cell == destination_cell
    end_x, end_y = model.grid_cell_center_xy(grid_model, end_cell)
    dst_x, dst_y = model.grid_cell_center_xy(grid_model, destination_cell)
    connector_m = 0.0 if reached else model.euclid(end_x, end_y, dst_x, dst_y)
    return bool(reached), float(connector_m)


def candidate_geometry(
    model: Any,
    candidate: Any,
    test_trip: Any,
    prefix_idx: int,
    grid_model: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    current_x = float(test_trip.x[prefix_idx])
    current_y = float(test_trip.y[prefix_idx])
    if candidate.family == "grid_transition":
        start_cell = model.grid_cell_id(grid_model, current_x, current_y)
        destination_cell = model.grid_cell_id(
            grid_model,
            float(candidate.dest_x),
            float(candidate.dest_y),
        )
        reached, connector_m = beam_reached_destination(
            model,
            grid_model,
            start_cell=start_cell,
            destination_cell=destination_cell,
            max_steps=int(config["experiment"].get("grid_route_max_steps", 30)),
            beam_width=int(config["experiment"].get("grid_route_beam_width", 8)),
        )
        route_start_x = (
            float(candidate.route_x[0])
            if candidate.route_x is not None and len(candidate.route_x)
            else current_x
        )
        route_start_y = (
            float(candidate.route_y[0])
            if candidate.route_y is not None and len(candidate.route_y)
            else current_y
        )
        return {
            "route_start_gap_m": float(
                model.euclid(current_x, current_y, route_start_x, route_start_y)
            ),
            "grid_reached_destination": int(reached),
            "synthetic_connector_m": connector_m,
            "geometry_source": "grid_beam",
        }
    if candidate.route_trip is not None and candidate.route_index is not None:
        route_index = int(candidate.route_index)
        gap = model.euclid(
            current_x,
            current_y,
            float(candidate.route_trip.x[route_index]),
            float(candidate.route_trip.y[route_index]),
        )
        return {
            "route_start_gap_m": float(gap),
            "grid_reached_destination": np.nan,
            "synthetic_connector_m": 0.0,
            "geometry_source": "historical_suffix",
        }
    return {
        "route_start_gap_m": float("nan"),
        "grid_reached_destination": np.nan,
        "synthetic_connector_m": float("nan"),
        "geometry_source": "missing",
    }
