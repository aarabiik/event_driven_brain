# -*- coding: utf-8 -*-
"""
Generates the 1200+ concept dictionary and updates src/env/concept_lang.rs
"""
import re
import json

# We want 1200+ unique semantic units across the 6 categories.
# Let's define them systematically with rich Russian stems.
