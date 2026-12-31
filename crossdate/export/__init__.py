"""Write an unrolling as one tifxyz folder per winding: the layout that villa's spiral fit gives its own surfaces, and that VC3D and
the fit's object store read as it is.

    python -m crossdate.export SOURCE OUT --windings 64-129                    # see crossdate/export/__main__.py
"""
from .carry import carry
from .sources import fit_windings, iter_windings, load_fit, mesh_windings
from .tifxyz import FITTED, Layout, merge, touching, write_winding

__all__ = ["FITTED", "Layout", "carry", "fit_windings", "iter_windings", "load_fit", "merge", "mesh_windings", "touching", "write_winding"]
