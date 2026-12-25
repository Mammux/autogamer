"""Legacy authoring schema and migration utilities.

This package is intentionally isolated from the runtime engine, search,
evaluation and player paths.  It provides one-way import of old ruleset JSON
files and migration of old run databases into the program-native schema.
"""

from .importer import program_from_ruleset

__all__ = ["program_from_ruleset"]
