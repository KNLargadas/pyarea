"""reproject_area2geos: the chunked reprojection gives the same grid as the one-piece reprojection."""
import numpy as np
import pytest

from pyarea.navigation.area_navigation import reproject_area2geos
from tests.test_gvar_nav import load, make_nav


class FakeImage:
    """What reproject_area2geos needs from a file: .navigation and .data, here a GOES-13 band 4 window of blocks."""

    def __init__(self, rec):
        self.navigation = make_nav(rec)
        line, elem = np.mgrid[0:rec["image_lines"], 0:rec["image_elements"]]
        self.data = ((line // 40 + elem // 40) % 250 + 1).astype(np.float32)[None]

    def close(self):  # reproject_area2geos closes what it is given
        pass


@pytest.mark.parametrize("use_proj_navigation", [True, False], ids=["proj4", "hrit"])
def test_chunked_reprojection_matches_the_one_piece_reprojection(use_proj_navigation):
    image = FakeImage(load("goes13_gvar_nav.json"))
    kwargs = {"out_resolution": 8000, "use_proj_navigation": use_proj_navigation}
    whole = reproject_area2geos(image, **kwargs)
    chunked = reproject_area2geos(image, reproject_in_chunks=True, **kwargs)
    assert (whole != 0).any()
    np.testing.assert_array_equal(chunked, whole)
