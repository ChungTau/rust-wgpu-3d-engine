"""Resolve the facade where legacy names can be patched."""

from __future__ import annotations


def facade():
    # Resolve the enclosing deploy_ios module at call time. The implementation modules
    # load before the facade has published the old names, and callers patch those names.
    if __package__ == "_deployment":
        import deploy_ios
    else:
        from .. import deploy_ios
    return deploy_ios
