"""Piecewise-linear interpolation for raster display of archived scalar fields."""

import numpy as np


def interpolate_field(x, y, values, x_query, y_query):
    """Interpolate scalar samples with bilinear weights on the fluid stencil."""
    values = np.ma.asarray(values, dtype=float).filled(np.nan)

    def bracket(coord, query):
        query = np.clip(query, coord[0], coord[-1])
        left = np.clip(np.searchsorted(coord, query) - 1, 0, len(coord) - 2)
        fraction = (query - coord[left]) / (coord[left+1] - coord[left])
        return left, fraction

    i, fx = bracket(x, x_query)
    j, fy = bracket(y, y_query)
    shape = np.broadcast_shapes(i.shape, j.shape)
    weighted = np.zeros(shape)
    weights = np.zeros(shape)
    for dx, wx in enumerate((1-fx, fx)):
        for dy, wy in enumerate((1-fy, fy)):
            value = values[j+dy, i+dx]
            finite = np.isfinite(value)
            weight = wx * wy * finite
            weighted += weight * np.where(finite, value, 0)
            weights += weight
    return np.divide(weighted, weights, out=np.full(shape, np.nan), where=weights > 0)


def field_image(ax, x, y, values, *, annulus=None, **style):
    """Rasterise interpolated scalars, leaving geometry, contours and axes separate."""
    def sample_grid(coord):
        low = coord[0] - 0.5 * (coord[1]-coord[0])
        high = coord[-1] + 0.5 * (coord[-1]-coord[-2])
        edges = np.linspace(low, high, len(coord)*6+1)
        return (edges[:-1]+edges[1:])/2, low, high

    x, y = np.asarray(x), np.asarray(y)
    if x.ndim == 2:
        np.testing.assert_allclose(x, np.broadcast_to(x[0, :], x.shape))
        x = x[0, :]
    if y.ndim == 2:
        np.testing.assert_allclose(y, np.broadcast_to(y[:, :1], y.shape))
        y = y[:, 0]
    xc, left, right = sample_grid(x)
    yc, bottom, top = sample_grid(y)
    X, Y = xc[None, :], yc[:, None]
    raster = interpolate_field(x, y, values, X, Y)
    if annulus is not None:
        angle_edges, radius_edges, near_wall = annulus
        angle = (angle_edges[:-1]+angle_edges[1:])/2
        radius = (radius_edges[:-1]+radius_edges[1:])/2
        wrapped_angles = np.r_[angle[-1]-2*np.pi, angle, angle[0]+2*np.pi]
        wrapped_values = np.column_stack((near_wall[:, -1], near_wall, near_wall[:, 0]))
        R = np.hypot(X, Y)
        region = (R >= radius_edges[0]) & (R <= radius_edges[-1])
        theta = np.broadcast_to(np.arctan2(Y, X) % (2*np.pi), R.shape)
        local = interpolate_field(wrapped_angles, radius, wrapped_values, theta[region], R[region])
        # Join the body-fitted and Cartesian displays across one Cartesian sample.
        weight = np.clip((radius_edges[-1]-R[region])/(x[1]-x[0]), 0, 1)
        background = raster[region]
        raster[region] = np.where(np.isfinite(background), (1-weight)*background+weight*local, local)

    return ax.imshow(raster, extent=(left, right, bottom, top), origin="lower",
                     interpolation="bilinear", interpolation_stage="data", **style)
