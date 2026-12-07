"""Matplotlib settings shared by the figure-producing scripts."""

import matplotlib

KOREAN_FONTS = ["Apple SD Gothic Neo", "NanumGothic", "Nanum Gothic", "Malgun Gothic"]


def use_korean_font():
    """Slide figures carry Korean labels; fall back silently if no font is installed."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in KOREAN_FONTS:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            # The Korean faces have no superscript-minus glyph, so let matplotlib
            # fall back to the ASCII hyphen instead of drawing a missing box.
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True

    print("No Korean font found; figure labels with Korean text may not render.")
    return False
