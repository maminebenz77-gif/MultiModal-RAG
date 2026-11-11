"""Synthetic aero-engine fuel and turbine-oil corpus for the agent comparison.

Everything here is fictional: the "Varden TF-90" engine family, the
VAE-FS-201 / VAE-LS-305 specifications, every supplier and every batch.
Values are realistic in shape (jet fuel and 5 cSt turbine-oil property
ranges) but invented, so a model can't answer from memory.

spec.py holds every designed value and every question; build.py writes the
files from it, so the questions' ground truth and the documents come from
one source and cannot disagree.
"""
