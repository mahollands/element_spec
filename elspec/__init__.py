"""
elspec: quick LTE line identification for (white dwarf) spectra.

Modules:
    constants  Physical constants, paths and fixed settings
    params     Definitions and defaults of the adjustable parameters
    spectrum   Minimal spectrum class (incl. loading the observed spectra),
               convolution, wavelength utilities
    linelist   Atomic line data, and selecting/weighting lines for an ion
    model      Line opacity, model spectra, and per-ion model caching
    jobs       Model calculations as jobs, for running in the background
    lineid     Which lines are visible, where to mark them, line descriptions
    session    The session: global parameters, saved ions, current ion, and
               the session file
    app        Command line and start-up (entry point: elspec.app.main)
    gui        The Qt interface
"""
